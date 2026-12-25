"""KV cache blocks: allocation, reference counting, and automatic prefix caching.

Every *full* block is identified by a hash of its tokens chained to the hash
of the block before it, so a hash names an entire prefix, not just 16 tokens.
When a request finishes its blocks are not wiped: they go back to the free
queue still holding their keys and values, and stay findable by hash until
the memory is actually needed.  A later request whose prompt starts with the
same tokens -- a system prompt, a few-shot preamble, the earlier turns of a
chat, or its own tokens after being preempted -- picks them up instead of
recomputing them.

The free queue is an LRU: blocks are evicted from the front, released blocks
join at the back, and a request releases its blocks tail first, so the end
of a sequence is evicted before the prefix that other requests may share.
Released blocks that hold no cached prefix go to the front: reusing them
costs nothing.
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol


class _Sequence(Protocol):
    request_id: str
    num_computed_tokens: int

    @property
    def all_token_ids(self) -> Sequence[int]: ...

    @property
    def num_tokens(self) -> int: ...


def hash_block(parent: bytes, tokens: Sequence[int]) -> bytes:
    """128-bit BLAKE2b of the parent block's hash and this block's token ids."""
    h = hashlib.blake2b(parent, digest_size=16)
    h.update(struct.pack(f"<{len(tokens)}q", *tokens))
    return h.digest()


class Block:
    __slots__ = ("block_hash", "block_id", "ref_count")

    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.ref_count = 0
        self.block_hash: bytes | None = None

    def __repr__(self) -> str:
        cached = self.block_hash.hex()[:8] if self.block_hash else "-"
        return f"Block({self.block_id}, refs={self.ref_count}, hash={cached})"


@dataclass
class PrefixCacheStats:
    queries: int = 0  # prompt tokens looked up
    hits: int = 0  # of which found in the cache
    evictions: int = 0  # cached blocks overwritten

    @property
    def hit_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0


class BlockPool:
    def __init__(self, num_blocks: int) -> None:
        if num_blocks < 1:
            raise ValueError("need at least one KV cache block")
        self.blocks = [Block(i) for i in range(num_blocks)]
        # Unreferenced blocks in eviction order.  Some still hold a cached prefix.
        self.free: OrderedDict[int, Block] = OrderedDict((b.block_id, b) for b in self.blocks)
        self.cached: dict[bytes, Block] = {}
        self.stats = PrefixCacheStats()
        self._evicted: list[int] = []

    @property
    def num_free(self) -> int:
        return len(self.free)

    def allocate(self, n: int) -> list[Block]:
        if n > len(self.free):
            raise RuntimeError(f"out of KV cache blocks: want {n}, have {len(self.free)}")
        out = []
        for _ in range(n):
            _, block = self.free.popitem(last=False)
            if block.block_hash is not None:  # evict the cached prefix it held
                if self.cached.get(block.block_hash) is block:
                    del self.cached[block.block_hash]
                block.block_hash = None
                self.stats.evictions += 1
                self._evicted.append(block.block_id)
            block.ref_count = 1
            out.append(block)
        return out

    def take_evicted(self) -> list[int]:
        """The cached blocks that were overwritten since this was last called."""
        evicted, self._evicted = self._evicted, []
        return evicted

    def touch(self, blocks: Iterable[Block]) -> None:
        """Take a reference to cached blocks (a prefix-cache hit)."""
        for block in blocks:
            if block.ref_count == 0:
                del self.free[block.block_id]
            block.ref_count += 1

    def release(self, blocks: Iterable[Block]) -> None:
        """Drop a reference; blocks are queued for eviction in the order given."""
        for block in blocks:
            block.ref_count -= 1
            if block.ref_count < 0:
                raise AssertionError(f"double free of {block}")
            if block.ref_count == 0:
                self.free[block.block_id] = block
                if block.block_hash is None:  # nothing worth keeping: reuse it first
                    self.free.move_to_end(block.block_id, last=False)

    def register(self, block: Block, block_hash: bytes) -> None:
        """Make a full block findable by its prefix hash."""
        if block.block_hash is not None or block_hash in self.cached:
            return  # already registered, or an identical block got there first
        block.block_hash = block_hash
        self.cached[block_hash] = block

    def forget_prefixes(self) -> None:
        """Make every cached block unfindable (blocks in use stay with their requests)."""
        for block in self.cached.values():
            block.block_hash = None
        self.cached.clear()


class KVCacheManager:
    """Owns the block tables of all running requests."""

    def __init__(self, num_blocks: int, block_size: int, enable_caching: bool = True) -> None:
        self.pool = BlockPool(num_blocks)
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_caching = enable_caching
        self._blocks: dict[str, list[Block]] = {}
        self._hashes: dict[str, list[bytes]] = {}
        self._num_registered: dict[str, int] = {}

    @property
    def stats(self) -> PrefixCacheStats:
        return self.pool.stats

    @property
    def usage(self) -> float:
        """Fraction of blocks referenced by running requests."""
        return 1.0 - self.pool.num_free / self.num_blocks

    def block_table(self, request_id: str) -> list[int]:
        return [b.block_id for b in self._blocks.get(request_id, ())]

    def _block_hashes(self, req: _Sequence) -> list[bytes]:
        """Hashes of every full block of the request's known tokens, computed incrementally."""
        hashes = self._hashes.setdefault(req.request_id, [])
        tokens, size = req.all_token_ids, self.block_size
        while (len(hashes) + 1) * size <= len(tokens):
            i = len(hashes)
            hashes.append(
                hash_block(hashes[-1] if hashes else b"", tokens[i * size : (i + 1) * size])
            )
        return hashes

    def get_computed_blocks(self, req: _Sequence) -> tuple[list[Block], int]:
        """The longest cached prefix of a new request: ``(blocks, num_tokens)``.

        At least one token is always left to compute, because the logits of the
        last prompt token are needed to sample the first output token.
        """
        if not self.enable_caching:
            return [], 0
        hits: list[Block] = []
        limit = (req.num_tokens - 1) // self.block_size
        for block_hash in self._block_hashes(req)[:limit]:
            block = self.pool.cached.get(block_hash)
            if block is None:
                break
            hits.append(block)
        return hits, len(hits) * self.block_size

    def record_admission(self, num_tokens: int, num_hit: int) -> None:
        if self.enable_caching:
            self.stats.queries += num_tokens
            self.stats.hits += num_hit

    def allocate_slots(
        self, req: _Sequence, num_new_tokens: int, computed: Sequence[Block] = ()
    ) -> bool:
        """Grow the block table to hold ``num_new_tokens`` more tokens; False if out of memory.

        ``computed`` are prefix-cache hits for a request being admitted; they
        count as already-computed tokens.  On failure nothing changes.
        """
        blocks = self._blocks.get(req.request_id, [])
        total = req.num_computed_tokens + len(computed) * self.block_size + num_new_tokens
        needed = max(0, -(-total // self.block_size) - len(blocks) - len(computed))
        # Hits that nobody references sit in the free queue: taking them uses capacity too.
        reclaimed = sum(1 for b in computed if b.ref_count == 0)
        if needed + reclaimed > self.pool.num_free:
            return False
        self.pool.touch(computed)
        blocks.extend(computed)
        blocks.extend(self.pool.allocate(needed))
        self._blocks[req.request_id] = blocks
        return True

    def cache_blocks(self, req: _Sequence, num_valid_tokens: int) -> None:
        """Register the full blocks among the first ``num_valid_tokens`` cache rows.

        The scheduler already registers the blocks a step is about to compute.
        That is early enough to share them within the same step, because every
        layer writes all new keys and values before it reads any, and it is
        safe as long as a failed step calls ``forget_prefixes``.
        """
        if not self.enable_caching:
            return
        blocks = self._blocks.get(req.request_id, [])
        hashes = self._block_hashes(req)
        done = self._num_registered.get(req.request_id, 0)
        full = min(num_valid_tokens // self.block_size, len(hashes), len(blocks))
        for i in range(done, full):
            self.pool.register(blocks[i], hashes[i])
        self._num_registered[req.request_id] = max(done, full)

    def forget_prefixes(self) -> None:
        self.pool.forget_prefixes()

    def free(self, req: _Sequence, *, keep_hashes: bool = False) -> None:
        """Release a request's blocks, tail first.  Preempted requests keep their hashes."""
        blocks = self._blocks.pop(req.request_id, [])
        self.pool.release(reversed(blocks))
        self._num_registered.pop(req.request_id, None)
        if not keep_hashes:
            self._hashes.pop(req.request_id, None)
