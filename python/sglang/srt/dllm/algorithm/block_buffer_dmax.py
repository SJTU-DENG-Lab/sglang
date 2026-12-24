"""Block Buffer DMax algorithm (vectorized GPU OPUT + self-correction).

Matches Diffulex's ``LLaDA2DMaxSampler`` (``_build_dmax_block_outputs``):
- Unconditional in-place self-correction on all editable non-mask positions
- Contiguous left-to-right prefix unmasking over masked positions with
  ``accept_threshold`` (always unmasking the first remaining mask position)
- Commit readiness when no masks remain AND either all editable tokens stayed
  unchanged (``same_as_previous``) or all positions satisfy
  ``top1_conf >= commit_conf_threshold`` (default 0.90)
"""

from __future__ import annotations

import torch

from sglang.srt.dllm.algorithm.block_buffer import (
    BlockBufferJointThreshold,
    apply_clover_penalties_to_slot_logits,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner


def block_buffer_dmax_step_torch(
    input_ids: torch.Tensor,
    full_logits: torch.Tensor,
    prompt_masks: torch.Tensor,
    finished: torch.Tensor,
    post_edit_steps: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    mask_id: int,
    block_size: int,
    accept_threshold: float = 0.5,
    commit_conf_threshold: float = 0.9,
    max_post_edit_steps: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one vectorized DMax step over flattened ``[slots * block_size]`` tokens.

    Returns ``(updated_input_ids, finished_out, post_edit_steps, top1_conf)``.
    Inactive (DUMMY / TO_CACHE) or already-finished slots are untouched.
    """
    active_mask = active_mask.to(torch.bool)
    finished_in = finished.to(torch.bool)
    active = active_mask & ~finished_in

    total_slots = input_ids.numel() // block_size
    vocab_size = full_logits.shape[-1]
    ids_2d = input_ids.view(total_slots, block_size)
    logits_3d = full_logits.view(total_slots, block_size, vocab_size)

    # Fast exact top-1 token & probability without materializing [N, V] fp32 softmax.
    top1_tokens = torch.argmax(logits_3d, dim=-1)
    logits_fp32 = logits_3d.float() if logits_3d.dtype != torch.float32 else logits_3d
    top1_logits = logits_fp32.gather(dim=-1, index=top1_tokens.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(logits_fp32, dim=-1)
    top1_conf = torch.exp(top1_logits - lse)

    editable = ~prompt_masks
    is_mask = (ids_2d == mask_id) & editable
    has_mask = is_mask.any(dim=1)

    # Track post-edit budget once a block has zero masks left (prevents oscillation loops).
    no_mask_active = active & ~has_mask
    post_edit_steps = post_edit_steps.clone()
    post_edit_steps.add_(no_mask_active.to(post_edit_steps.dtype))
    exceeded = post_edit_steps > max_post_edit_steps
    eligible = active & ~(no_mask_active & exceeded)

    # 1) Unconditional in-place self-correction on all editable non-mask positions.
    non_mask_editable = editable & ~is_mask
    t2t = non_mask_editable & eligible[:, None]

    # 2) Contiguous prefix unmasking on remaining [MASK] positions (exact Diffulex semantics):
    #    unmask leading mask positions while conf >= accept_threshold; if the very first
    #    mask has conf < accept_threshold, unmask ONLY that first mask and stop.
    mask_rank = torch.cumsum(is_mask.to(torch.int32), dim=1)
    pass_strict = (~is_mask) | (top1_conf >= accept_threshold)
    strict_prefix = torch.cumprod(pass_strict.to(torch.int32), dim=1).to(torch.bool)
    m2t = is_mask & (strict_prefix | (mask_rank == 1)) & eligible[:, None]

    transfer = m2t | t2t
    updated_2d = torch.where(transfer, top1_tokens, ids_2d)

    # 3) Commit readiness: no masks left AND (same_as_previous | all_confident >= 0.90)
    #    (or post-edit budget exhausted).
    no_masks_after = ~((updated_2d == mask_id) & editable).any(dim=1)
    same_as_previous = ((updated_2d == ids_2d) | ~editable).all(dim=1)
    all_confident = ((top1_conf >= commit_conf_threshold) | ~editable).all(dim=1)
    newly_done = (no_mask_active & exceeded) | (
        eligible & no_masks_after & (same_as_previous | all_confident)
    )
    finished_out = torch.where(active_mask, finished_in | newly_done, finished_in)

    input_ids.copy_(updated_2d.view(-1))
    return input_ids, finished_out, post_edit_steps, top1_conf


class BlockBufferDMax(BlockBufferJointThreshold):
    """DMax Block Buffer decoding (OPUT prefix unmasking + self-correction)."""

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.accept_threshold = float(
            config.algorithm_config.get(
                "accept_threshold",
                config.algorithm_config.get("threshold", 0.5),
            )
        )
        self.commit_conf_threshold = float(
            config.algorithm_config.get("commit_conf_threshold", 0.9)
        )
        self.enable_dmax_token_merge = bool(
            config.algorithm_config.get("enable_dmax_token_merge", False)
        )

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states=None,
        pp_proxy_tensors=None,
    ):
        if getattr(forward_batch, "dllm_is_pure_prefill", False):
            out = model_runner.forward(
                forward_batch, pp_proxy_tensors=pp_proxy_tensors
            )
            accept_lens = (
                [int(x) for x in forward_batch.extend_seq_lens_cpu]
                if self.fdfo and forward_batch.extend_seq_lens_cpu is not None
                else None
            )
            return out.logits_output, [], accept_lens, None, out.can_run_graph

        out = model_runner.forward(
            forward_batch, pp_proxy_tensors=pp_proxy_tensors
        )
        full_logits = out.logits_output.full_logits
        block_size = self.block_size
        input_ids = forward_batch.input_ids.clone()
        device = input_ids.device

        slot_counts = self._slot_counts(forward_batch)
        total_slots = sum(slot_counts)

        if forward_batch.dllm_prompt_mask is not None:
            prompt_masks = forward_batch.dllm_prompt_mask.view(total_slots, block_size)
        else:
            prompt_masks = input_ids.view(total_slots, block_size) != self.mask_id

        active_mask = self._build_active_mask(forward_batch, slot_counts, device)
        if isinstance(algo_states, dict):
            finished = algo_states["finished"].to(device=device, dtype=torch.bool)
            post_edit_steps = algo_states["post_edit_steps"].to(
                device=device, dtype=torch.int32
            )
        else:
            finished, post_edit_steps = self._pack_slot_states(
                algo_states, slot_counts, device
            )

        logits_2d = full_logits.view(total_slots * block_size, -1)
        has_any_penalty = (
            self.presence_penalty != 0.0
            or self.frequency_penalty != 0.0
            or self.repetition_penalty != 1.0
            or self.dllm_length_penalty != 0.0
            or self.dllm_think_end_bias != 0.0
        )
        if has_any_penalty and isinstance(algo_states, list):
            logits_2d = apply_clover_penalties_to_slot_logits(
                logits_2d.float(),
                input_ids_1d=input_ids.view(-1),
                slot_counts=slot_counts,
                algo_states=algo_states,
                block_size=block_size,
                mask_id=self.mask_id,
                default_presence_penalty=self.presence_penalty,
                default_frequency_penalty=self.frequency_penalty,
                default_repetition_penalty=self.repetition_penalty,
                default_length_penalty=self.dllm_length_penalty,
                default_length_penalty_start=self.dllm_length_penalty_start,
                default_length_penalty_window=self.dllm_length_penalty_window,
                default_think_end_bias=self.dllm_think_end_bias,
                default_think_end_start=self.dllm_think_end_start,
                default_think_end_window=self.dllm_think_end_window,
                default_think_end_token_id=self.dllm_think_end_token_id,
                default_stop_token_ids=self.stop_token_ids,
            )

        updated_ids, finished_out, post_edit_steps, _top1_conf = (
            block_buffer_dmax_step_torch(
                input_ids=input_ids.view(-1),
                full_logits=logits_2d,
                prompt_masks=prompt_masks,
                finished=finished,
                post_edit_steps=post_edit_steps,
                active_mask=active_mask,
                mask_id=self.mask_id,
                block_size=block_size,
                accept_threshold=self.accept_threshold,
                commit_conf_threshold=self.commit_conf_threshold,
                max_post_edit_steps=self.max_post_edit_steps,
            )
        )

        updated_cpu = updated_ids.cpu().tolist()
        finished_cpu = finished_out.cpu().tolist()
        next_token_ids: list[list[int]] = []
        new_states: list[dict] = []
        slot_offset = 0
        for num_slots in slot_counts:
            tok_start = slot_offset * block_size
            tok_end = (slot_offset + num_slots) * block_size
            next_token_ids.append(updated_cpu[tok_start:tok_end])
            sl = slice(slot_offset, slot_offset + num_slots)
            new_states.append(
                {
                    "finished": finished_out[sl],
                    "finished_cpu": finished_cpu[sl],
                    "post_edit_steps": post_edit_steps[sl],
                    "active_mask": active_mask[sl],
                }
            )
            slot_offset += num_slots

        accept_lens = [0] * len(slot_counts)
        return out.logits_output, next_token_ids, accept_lens, new_states, out.can_run_graph


Algorithm = BlockBufferDMax

__all__ = ["BlockBufferDMax", "block_buffer_dmax_step_torch"]
