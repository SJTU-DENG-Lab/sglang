"""Torch-free JointThreshold reference for Block Buffer slots.

This mirrors the per-row path of ``JointThreshold._step_per_row`` so the
buffer state machine and block-local decoder can be tested without a GPU.
The production GPU wrapper should call the existing vectorized PyTorch step;
this module is the semantic oracle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from .block_buffer import BlockStatus, DllmBlockBuffer


@dataclass(frozen=True)
class SlotJointThresholdState:
    prompt_mask: tuple[bool, ...]
    finished: bool = False
    post_edit_steps: int = 0


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("logits must be non-empty")
    peak = max(logits)
    exps = [math.exp(float(v) - float(peak)) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


def joint_threshold_step_slot(
    input_ids: Sequence[int],
    logits: Sequence[Sequence[float]],
    state: SlotJointThresholdState,
    *,
    mask_id: int,
    block_size: int,
    threshold: float = 0.5,
    edit_threshold: float = 0.0,
    max_post_edit_steps: int = 16,
    penalty_lambda: float = 0.0,
) -> tuple[list[int], SlotJointThresholdState, bool]:
    if len(input_ids) != block_size or len(logits) != block_size:
        raise ValueError("block_size mismatch")
    if len(state.prompt_mask) != block_size:
        raise ValueError("prompt_mask length mismatch")
    curr = [int(tok) for tok in input_ids]
    if state.finished:
        return curr, state, True

    rows = [[float(value) for value in row] for row in logits]
    if penalty_lambda > 0:
        for pos in range(1, block_size):
            prev = curr[pos - 1]
            if not 0 <= prev < len(rows[pos]):
                raise ValueError(f"previous token {prev} outside vocabulary")
            rows[pos][prev] -= float(penalty_lambda)

    argmax_ids = []
    probs_at_argmax = []
    for row in rows:
        best = max(range(len(row)), key=lambda i: row[i])
        argmax_ids.append(best)
        probs_at_argmax.append(_softmax(row)[best])

    mask_index = [
        curr[i] == mask_id and not state.prompt_mask[i] for i in range(block_size)
    ]
    has_mask = any(mask_index)
    post_edit_steps = state.post_edit_steps
    finished = False
    budget_exhausted = False

    if has_mask:
        confidence = [
            probs_at_argmax[i] if mask_index[i] else -math.inf
            for i in range(block_size)
        ]
        mask_transfer = [confidence[i] > threshold for i in range(block_size)]
        if not any(mask_transfer):
            best = max(range(block_size), key=lambda i: confidence[i])
            mask_transfer[best] = True
    else:
        mask_transfer = [False] * block_size
        post_edit_steps += 1
        if post_edit_steps > max_post_edit_steps:
            finished = True
            budget_exhausted = True

    if not budget_exhausted:
        edit_mask = [
            not mask_index[i] and not state.prompt_mask[i] for i in range(block_size)
        ]
        edit_transfer = [
            probs_at_argmax[i] > edit_threshold
            and curr[i] != argmax_ids[i]
            and edit_mask[i]
            for i in range(block_size)
        ]
        transfer = [
            mask_transfer[i] or edit_transfer[i] for i in range(block_size)
        ]
        if any(transfer):
            for i in range(block_size):
                if transfer[i]:
                    curr[i] = argmax_ids[i]
        else:
            finished = True

    new_state = replace(
        state,
        finished=finished,
        post_edit_steps=post_edit_steps,
    )
    return curr, new_state, finished


def apply_joint_threshold_to_buffer(
    buffer: DllmBlockBuffer,
    input_ids_by_slot: Sequence[Sequence[int]],
    logits_by_slot: Sequence[Sequence[Sequence[float]]],
    states: Sequence[SlotJointThresholdState],
    *,
    mask_id: int,
    threshold: float = 0.5,
    edit_threshold: float = 0.0,
    max_post_edit_steps: int = 16,
    penalty_lambda: float = 0.0,
) -> tuple[list[list[int]], list[SlotJointThresholdState], list[bool]]:
    """Advance ACTIVE slots only; DUMMY/TO_CACHE slots are left untouched."""
    if not (
        len(input_ids_by_slot) == len(logits_by_slot) == len(states) == buffer.buffer_size
    ):
        raise ValueError("slot sequence length mismatch with buffer")

    updated_ids: list[list[int]] = [list(ids) for ids in input_ids_by_slot]
    updated_states: list[SlotJointThresholdState] = list(states)
    done_by_slot: list[bool] = [False] * buffer.buffer_size

    for slot, block in enumerate(buffer.blocks):
        if block.status != BlockStatus.ACTIVE:
            done_by_slot[slot] = block.is_to_cache
            continue
        ids, state, done = joint_threshold_step_slot(
            updated_ids[slot],
            logits_by_slot[slot],
            updated_states[slot],
            mask_id=mask_id,
            block_size=buffer.block_size,
            threshold=threshold,
            edit_threshold=edit_threshold,
            max_post_edit_steps=max_post_edit_steps,
            penalty_lambda=penalty_lambda,
        )
        updated_ids[slot] = ids
        updated_states[slot] = state
        if done and not block.commit_ready:
            remaining = sum(
                1
                for i, tok in enumerate(ids)
                if tok == mask_id and not state.prompt_mask[i]
            )
            progress = 1.0 - remaining / buffer.block_size
            block.progress = max(block.progress, progress)
        done_by_slot[slot] = done
        block.commit_ready = block.commit_ready or done
        if done:
            block.progress = 1.0

    return updated_ids, updated_states, done_by_slot


__all__ = [
    "SlotJointThresholdState",
    "apply_joint_threshold_to_buffer",
    "joint_threshold_step_slot",
]
