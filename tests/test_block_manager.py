from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from nanoserve.block_manager import BlockPool, KVCacheManager, hash_block


@dataclass
class Seq:
    request_id: str
    all_token_ids: list[int]
    num_computed_tokens: int = 0
    extra: list[int] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return len(self.all_token_ids)


def admit(kv: KVCacheManager, seq: Seq) -> int:
    hits, n = kv.get_computed_blocks(seq)
    assert kv.allocate_slots(seq, seq.num_tokens - n, hits)
    kv.record_admission(seq.num_tokens, n)
    seq.num_computed_tokens = seq.num_tokens
    kv.cache_blocks(seq, seq.num_tokens)
    return n


def test_hash_names_the_whole_prefix():
    a = hash_block(b"", [1, 2, 3, 4])
    assert hash_block(b"", [1, 2, 3, 4]) == a
    assert hash_block(a, [5, 6, 7, 8]) != hash_block(b"", [5, 6, 7, 8])
    assert hash_block(b"", [1, 2, 3, 5]) != a


def test_refcounts_and_double_free():
    pool = BlockPool(4)
    blocks = pool.allocate(3)
    assert pool.num_free == 1
    pool.touch(blocks[:1])
    pool.release(blocks)
    assert pool.num_free == 3 and blocks[0].ref_count == 1
    pool.release(blocks[:1])
    assert pool.num_free == 4
    with pytest.raises(AssertionError, match="double free"):
        pool.release(blocks[:1])
    with pytest.raises(RuntimeError, match="out of KV cache blocks"):
        pool.allocate(5)


def test_prefix_hit_reuses_blocks_and_leaves_one_token():
    kv = KVCacheManager(num_blocks=16, block_size=4)
    first = Seq("a", list(range(10, 22)))  # 12 tokens: 3 full blocks
    assert admit(kv, first) == 0
    kv.free(first)
    # Same 12 tokens: two blocks are reused, the last is recomputed for its logits.
    again = Seq("b", list(range(10, 22)))
    assert admit(kv, again) == 8
    # Shares the first block only.
    other = Seq("c", [*range(10, 14), 99, 98, 97, 96, 95])
    assert admit(kv, other) == 4
    assert kv.block_table("b")[0] == kv.block_table("c")[0]
    assert kv.stats.hits == 12 and kv.stats.queries == 12 + 12 + 9


def test_allocation_failure_has_no_side_effects():
    kv = KVCacheManager(num_blocks=4, block_size=4)
    big = Seq("a", list(range(12)))
    admit(kv, big)
    kv.free(big)  # three cached blocks, all evictable
    rival = Seq("b", list(range(12)) + list(range(100, 108)))  # needs 5 blocks
    hits, n = kv.get_computed_blocks(rival)
    assert n == 12
    free_before = kv.pool.num_free
    assert not kv.allocate_slots(rival, rival.num_tokens - n, hits)
    assert kv.pool.num_free == free_before
    assert all(b.ref_count == 0 for b in hits)
    assert kv.block_table("b") == []


def test_evicts_least_recently_used_tail_first():
    kv = KVCacheManager(num_blocks=6, block_size=2)
    a = Seq("a", [1, 2, 3, 4, 5, 6])
    admit(kv, a)
    table = kv.block_table("a")
    kv.free(a)
    # Released tail-first: the last block of "a" is the first to be evicted.
    taken = kv.pool.allocate(4)
    assert [b.block_id for b in taken][:3] == [3, 4, 5]  # never-used blocks go first
    assert taken[3].block_id == table[2]
    assert kv.stats.evictions == 1
    # The prefix [1, 2, 3, 4] survives and is still found.
    hits, n = kv.get_computed_blocks(Seq("b", [1, 2, 3, 4, 9]))
    assert n == 4 and [b.block_id for b in hits] == table[:2]


def test_blocks_without_a_cached_prefix_are_reused_first():
    kv = KVCacheManager(num_blocks=6, block_size=4)
    a = Seq("a", list(range(13)))  # three full blocks and one with a single token
    admit(kv, a)
    partial = kv.block_table("a")[3]
    kv.free(a)
    b = Seq("b", [50, 51])  # never fills a block
    assert kv.allocate_slots(b, 2)
    assert kv.block_table("b") == [partial]
    kv.free(b)
    assert kv.pool.allocate(3)[0].block_id == partial
    assert kv.stats.evictions == 0  # partial, then the two that were never used
    assert kv.get_computed_blocks(Seq("c", list(range(13))))[1] == 12


def test_forgotten_prefixes_are_not_found_again():
    kv = KVCacheManager(num_blocks=8, block_size=4)
    a, b = Seq("a", list(range(9))), Seq("b", list(range(9)))
    admit(kv, a)
    kv.forget_prefixes()
    assert kv.get_computed_blocks(b) == ([], 0)
    kv.free(a)
    admit(kv, b)
    assert kv.get_computed_blocks(Seq("c", list(range(9))))[1] == 8  # and caching goes on


def test_unreferenced_hits_count_against_capacity():
    kv = KVCacheManager(num_blocks=3, block_size=2)
    a = Seq("a", [1, 2, 3, 4])
    admit(kv, a)
    kv.free(a)
    b = Seq("b", [1, 2, 3, 4, 5, 6, 7])  # 4 blocks of 2 tokens: one more than exists
    hits, n = kv.get_computed_blocks(b)
    assert n == 4
    assert not kv.allocate_slots(b, b.num_tokens - n, hits)


def test_only_valid_full_blocks_are_registered():
    kv = KVCacheManager(num_blocks=8, block_size=4)
    s = Seq("a", list(range(10)))
    assert kv.allocate_slots(s, 10)
    kv.cache_blocks(s, 6)  # only the first block is full *and* computed
    assert len(kv.pool.cached) == 1
    kv.cache_blocks(s, 10)
    assert len(kv.pool.cached) == 2


def test_disabled_caching_never_hits():
    kv = KVCacheManager(num_blocks=8, block_size=4, enable_caching=False)
    a = Seq("a", list(range(9)))
    admit(kv, a)
    kv.free(a)
    assert kv.get_computed_blocks(Seq("b", list(range(9)))) == ([], 0)
