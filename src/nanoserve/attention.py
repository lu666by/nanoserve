"""Paged attention in plain PyTorch.

The KV cache of a layer is a pool of fixed-size *blocks*,
``[num_blocks, block_size, kv_heads, head_dim]``.  A sequence owns a list of
blocks -- its block table -- and the token at position ``p`` lives in row
``p % block_size`` of block ``block_table[p // block_size]``.  Blocks of one
sequence need not be adjacent, so memory is handed out a block at a time,
never fragments, and a block full of a shared prompt prefix can appear in many
block tables at once (the idea behind vLLM's PagedAttention).

An engine step runs one flat batch of tokens drawn from many sequences.
Attention is computed per sequence:

* a sequence with several new tokens (a prefill chunk, or speculative
  verification) gathers its blocks and attends with a causal mask that is
  offset by the number of tokens already in the cache;
* sequences with exactly one new token (plain decoding) are batched into a
  single call over a padded ``[batch, max_blocks * block_size]`` key range.

Grouped-query attention never copies keys per query head: the query heads that
share a KV head are folded into the query-length dimension instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class Segment:
    """The new tokens ``[start, start + length)`` of the flat batch, one sequence."""

    start: int
    length: int
    context_len: int  # tokens in the cache once this step's tokens are written
    block_ids: Tensor  # [ceil(context_len / block_size)]
    mask: Tensor  # [length, context_len], causal with offset
    _grouped: dict[int, Tensor] = field(default_factory=dict, repr=False)

    def grouped_mask(self, group: int) -> Tensor:
        mask = self._grouped.get(group)
        if mask is None:
            mask = self._grouped[group] = self.mask.repeat(group, 1)
        return mask


@dataclass
class AttentionMetadata:
    """Everything attention needs to know about one flat batch; shared by all layers."""

    slot_mapping: Tensor  # [num_tokens]: the cache row each new token's K/V is written to
    segments: list[Segment] = field(default_factory=list)
    decode_index: Tensor | None = None  # [B]: rows of the batch that are single-token decodes
    decode_block_tables: Tensor | None = None  # [B, max_blocks], padded with block 0
    decode_mask: Tensor | None = None  # [B, 1, 1, max_blocks * block_size]


@dataclass
class BatchEntry:
    """One sequence's share of a forward pass."""

    token_ids: Sequence[int]  # the new tokens
    start_pos: int  # position of the first new token == tokens already cached
    block_table: Sequence[int]


def build_batch(
    entries: Sequence[BatchEntry], block_size: int, device: torch.device | str
) -> tuple[Tensor, Tensor, AttentionMetadata]:
    """Flatten ``entries`` into ``(input_ids, positions, metadata)``."""
    input_ids: list[int] = []
    positions: list[int] = []
    slots: list[int] = []
    segments: list[Segment] = []
    decodes: list[tuple[int, int, Sequence[int]]] = []  # (row, context_len, block table)
    for entry in entries:
        start = len(input_ids)
        new = len(entry.token_ids)
        ctx = entry.start_pos + new
        table = entry.block_table
        if len(table) * block_size < ctx:
            raise ValueError(f"block table too short: {len(table)} blocks for {ctx} tokens")
        input_ids.extend(entry.token_ids)
        for pos in range(entry.start_pos, ctx):
            positions.append(pos)
            slots.append(table[pos // block_size] * block_size + pos % block_size)
        num_blocks = -(-ctx // block_size)
        if new == 1:
            decodes.append((start, ctx, table[:num_blocks]))
        else:
            q_pos = torch.arange(entry.start_pos, ctx)
            mask = torch.arange(ctx)[None, :] <= q_pos[:, None]
            segments.append(
                Segment(
                    start=start,
                    length=new,
                    context_len=ctx,
                    block_ids=torch.tensor(table[:num_blocks], dtype=torch.long, device=device),
                    mask=mask.to(device),
                )
            )
    meta = AttentionMetadata(torch.tensor(slots, dtype=torch.long, device=device), segments)
    if decodes:
        width = max(len(table) for _, _, table in decodes)
        tables = torch.zeros((len(decodes), width), dtype=torch.long)
        lens = torch.empty(len(decodes), dtype=torch.long)
        for row, (_, ctx, table) in enumerate(decodes):
            tables[row, : len(table)] = torch.tensor(table, dtype=torch.long)
            lens[row] = ctx
        mask = torch.arange(width * block_size)[None, :] < lens[:, None]
        meta.decode_index = torch.tensor([row for row, _, _ in decodes], device=device)
        meta.decode_block_tables = tables.to(device)
        meta.decode_mask = mask[:, None, None, :].to(device)
    return (
        torch.tensor(input_ids, dtype=torch.long, device=device),
        torch.tensor(positions, dtype=torch.long, device=device),
        meta,
    )


def write_kv(k_cache: Tensor, v_cache: Tensor, k: Tensor, v: Tensor, slots: Tensor) -> None:
    """Scatter this step's keys and values into their cache rows."""
    kvh, dim = k_cache.shape[-2:]
    k_cache.view(-1, kvh, dim).index_copy_(0, slots, k.to(k_cache.dtype))
    v_cache.view(-1, kvh, dim).index_copy_(0, slots, v.to(v_cache.dtype))


def paged_attention(
    q: Tensor, k_cache: Tensor, v_cache: Tensor, meta: AttentionMetadata, scale: float
) -> Tensor:
    """``q``: [num_tokens, heads, dim]; caches: [num_blocks, block_size, kv_heads, dim]."""
    _, num_heads, dim = q.shape
    block_size, num_kv = k_cache.shape[1], k_cache.shape[2]
    group = num_heads // num_kv
    out = torch.empty_like(q)

    for seg in meta.segments:
        n, ctx = seg.length, seg.context_len
        # [n, kvh * group, d] -> [kvh, group * n, d]: the queries of one KV group, stacked
        qs = q[seg.start : seg.start + n].view(n, num_kv, group, dim)
        qs = qs.permute(1, 2, 0, 3).reshape(num_kv, group * n, dim)
        k = k_cache.index_select(0, seg.block_ids).view(-1, num_kv, dim)[:ctx].transpose(0, 1)
        v = v_cache.index_select(0, seg.block_ids).view(-1, num_kv, dim)[:ctx].transpose(0, 1)
        o = F.scaled_dot_product_attention(
            qs.to(k.dtype), k, v, attn_mask=seg.grouped_mask(group), scale=scale
        )
        o = o.view(num_kv, group, n, dim).permute(2, 0, 1, 3).reshape(n, num_heads, dim)
        out[seg.start : seg.start + n] = o.to(q.dtype)

    if meta.decode_index is not None:
        assert meta.decode_block_tables is not None and meta.decode_mask is not None
        batch, width = meta.decode_block_tables.shape
        qd = q.index_select(0, meta.decode_index).view(batch, num_kv, group, dim)
        flat = meta.decode_block_tables.reshape(-1)
        span = width * block_size
        k = k_cache.index_select(0, flat).view(batch, span, num_kv, dim).transpose(1, 2)
        v = v_cache.index_select(0, flat).view(batch, span, num_kv, dim).transpose(1, 2)
        o = F.scaled_dot_product_attention(
            qd.to(k.dtype), k, v, attn_mask=meta.decode_mask, scale=scale
        )
        out.index_copy_(0, meta.decode_index, o.reshape(batch, num_heads, dim).to(q.dtype))
    return out
