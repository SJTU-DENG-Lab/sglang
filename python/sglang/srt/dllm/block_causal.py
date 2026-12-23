"""Block-causal attention geometry shared by dLLM prefill and block buffers.

A query is partitioned into blocks of ``block_size``.  Every token in a real
query block ``j`` attends to the entire cached prefix and to every token in
query blocks ``0..j`` (full attention inside a block, block-causal across
blocks).  DUMMY query blocks only attend to themselves so softmax stays finite;
their outputs are ignored and must never be written to KV.  DUMMY keys are
invisible to real queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class QueryBlock:
    index: int
    start: int
    end: int
    is_dummy: bool


def query_blocks(
    query_len: int,
    block_size: int,
    *,
    dummy_blocks: Iterable[int] = (),
) -> tuple[QueryBlock, ...]:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if query_len < 0:
        raise ValueError(f"query_len must be non-negative, got {query_len}")
    dummy = {int(i) for i in dummy_blocks}
    blocks = []
    for index, start in enumerate(range(0, query_len, block_size)):
        blocks.append(
            QueryBlock(
                index=index,
                start=start,
                end=min(start + block_size, query_len),
                is_dummy=index in dummy,
            )
        )
    if dummy and any(i < 0 or i >= len(blocks) for i in dummy):
        raise ValueError(f"dummy_blocks out of range for {len(blocks)} query blocks")
    return tuple(blocks)


def block_causal_mask(
    block_size: int,
    prefix_len: int,
    query_len: int,
    *,
    dummy_blocks: Iterable[int] = (),
) -> list[list[bool]]:
    """Return a ``[query_len][prefix_len + query_len]`` attention mask."""
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be non-negative, got {prefix_len}")
    blocks = query_blocks(query_len, block_size, dummy_blocks=dummy_blocks)
    block_of_token = [0] * query_len
    for block in blocks:
        for token in range(block.start, block.end):
            block_of_token[token] = block.index
    dummy = {block.index for block in blocks if block.is_dummy}

    mask: list[list[bool]] = []
    for q in range(query_len):
        q_block = block_of_token[q]
        row = [False] * (prefix_len + query_len)
        if q_block in dummy:
            row[prefix_len + q] = True
            mask.append(row)
            continue
        for key in range(prefix_len):
            row[key] = True
        for k in range(query_len):
            k_block = block_of_token[k]
            if k_block <= q_block and k_block not in dummy:
                row[prefix_len + k] = True
        mask.append(row)
    return mask


def flatten_custom_mask(
    masks: Sequence[Sequence[Sequence[bool]]],
) -> list[bool]:
    """Flatten per-request masks in row-major order for FlashInfer custom_mask."""
    return [bool(value) for matrix in masks for row in matrix for value in row]


def block_causal_custom_mask(
    block_size: int,
    prefix_len: int,
    query_len: int,
    *,
    dummy_blocks: Iterable[int] = (),
) -> list[bool]:
    return flatten_custom_mask(
        [
            block_causal_mask(
                block_size,
                prefix_len,
                query_len,
                dummy_blocks=dummy_blocks,
            )
        ]
    )


def batch_block_causal_custom_mask(
    block_size: int,
    prefix_lens: Sequence[int],
    query_lens: Sequence[int],
    *,
    dummy_blocks_per_req: Sequence[Iterable[int]] | None = None,
) -> list[bool]:
    """Build the flattened FlashInfer custom_mask for a batch of requests."""
    if len(prefix_lens) != len(query_lens):
        raise ValueError("prefix_lens and query_lens must have equal length")
    if dummy_blocks_per_req is None:
        dummy_blocks_per_req = [() for _ in prefix_lens]
    if len(dummy_blocks_per_req) != len(prefix_lens):
        raise ValueError("dummy_blocks_per_req must match the batch size")
    masks = [
        block_causal_mask(
            block_size,
            int(prefix_len),
            int(query_len),
            dummy_blocks=dummy,
        )
        for prefix_len, query_len, dummy in zip(
            prefix_lens, query_lens, dummy_blocks_per_req
        )
    ]
    return flatten_custom_mask(masks)


def block_causal_mask_torch(
    block_size: int,
    prefix_len: int,
    query_len: int,
    *,
    dummy_blocks: Iterable[int] = (),
    device=None,
):
    import torch

    mask = block_causal_mask(
        block_size,
        prefix_len,
        query_len,
        dummy_blocks=dummy_blocks,
    )
    tensor = torch.tensor(mask, dtype=torch.bool, device=device)
    return tensor


__all__ = [
    "QueryBlock",
    "batch_block_causal_custom_mask",
    "block_causal_custom_mask",
    "block_causal_mask",
    "block_causal_mask_torch",
    "flatten_custom_mask",
    "query_blocks",
]
