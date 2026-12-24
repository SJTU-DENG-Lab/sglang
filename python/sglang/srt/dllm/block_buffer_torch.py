"""Torch adapter for advancing JointThreshold over Block Buffer slots."""

from __future__ import annotations

import torch


def block_buffer_joint_threshold_step_torch(
    input_ids: torch.Tensor,
    full_logits: torch.Tensor,
    prompt_masks: torch.Tensor,
    finished: torch.Tensor,
    post_edit_steps: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    mask_id: int,
    block_size: int,
    threshold: float = 0.5,
    edit_threshold: float = 0.0,
    max_post_edit_steps: int = 16,
    penalty_lambda: float = 0.0,
    temperatures: list[float] | None = None,
    top_ps: list[float] | None = None,
    top_ks: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one JointThreshold step on flattened buffer slots.

    ``input_ids`` is ``[slots * block_size]`` and ``full_logits`` is
    ``[slots * block_size, vocab]``. Only slots with ``active_mask`` set are
    edited; inactive (DUMMY / TO_CACHE) slots keep their tokens and state.
    """
    from sglang.srt.dllm.algorithm.joint_threshold import (
        joint_threshold_update_step_vectorized,
    )

    active_mask = active_mask.to(torch.bool)
    finished_in = finished.to(torch.bool)
    effective_finished = finished_in | ~active_mask
    joint_threshold_update_step_vectorized(
        input_ids_1d=input_ids,
        full_logits_2d=full_logits,
        prompt_masks=prompt_masks,
        finished=effective_finished,
        post_edit_steps=post_edit_steps,
        mask_id=mask_id,
        blk=block_size,
        threshold=threshold,
        edit_threshold=edit_threshold,
        max_post_edit_steps=max_post_edit_steps,
        penalty_lambda=penalty_lambda,
        temperatures=temperatures,
        top_ps=top_ps,
        top_ks=top_ks,
    )
    finished_out = torch.where(active_mask, effective_finished, finished_in)
    return input_ids, finished_out, post_edit_steps


__all__ = ["block_buffer_joint_threshold_step_torch"]
