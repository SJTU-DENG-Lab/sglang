"""Block Buffer JointThreshold algorithm entry point.

Supports both fixed-window Block Buffer execution (``buffer_size`` slots per
request) and variable per-request runnable block counts for block-chunk (PP)
scheduling.
"""

from __future__ import annotations

import torch

from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.block_buffer_torch import (
    block_buffer_joint_threshold_step_torch,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner


class BlockBufferJointThreshold(DllmAlgorithm):
    """JointThreshold over per-request Block Buffer slots."""

    requires_separate_context_encoding = False
    uses_per_req_state = True

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        if not config.block_buffer_enabled:
            raise ValueError(
                "BlockBufferJointThreshold requires --dllm-block-buffer-size > 0"
            )
        self.buffer_size = config.block_buffer_size
        self.threshold = config.algorithm_config.get("threshold", 0.5)
        self.edit_threshold = config.algorithm_config.get("edit_threshold", 0.0)
        self.max_post_edit_steps = config.algorithm_config.get(
            "max_post_edit_steps", 16
        )
        self.penalty_lambda = config.algorithm_config.get("penalty_lambda", 0.0)
        self.presence_penalty = float(
            config.algorithm_config.get("presence_penalty", 0.0)
        )
        self.repetition_penalty = float(
            config.algorithm_config.get("repetition_penalty", 1.0)
        )

    def max_steps(self, block_size: int) -> int:
        return block_size + self.max_post_edit_steps + 1

    def _slot_counts(self, forward_batch: ForwardBatch) -> list[int]:
        if forward_batch.extend_seq_lens_cpu is not None:
            return [
                int(q_len) // self.block_size
                for q_len in forward_batch.extend_seq_lens_cpu
            ]
        return [self.buffer_size] * forward_batch.batch_size

    def _build_active_mask(
        self,
        forward_batch: ForwardBatch,
        slot_counts: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        total_slots = sum(slot_counts)
        active_blocks = getattr(forward_batch, "dllm_active_blocks", None)
        if active_blocks is not None:
            active_mask = torch.zeros(total_slots, dtype=torch.bool, device=device)
            offset = 0
            for num_slots, active in zip(slot_counts, active_blocks):
                for slot in active:
                    idx = int(slot)
                    if 0 <= idx < num_slots:
                        active_mask[offset + idx] = True
                offset += num_slots
            return active_mask

        active_mask = torch.ones(total_slots, dtype=torch.bool, device=device)
        dummy_blocks = forward_batch.dllm_dummy_blocks or [()] * len(slot_counts)
        offset = 0
        for num_slots, dummy in zip(slot_counts, dummy_blocks):
            for slot in dummy:
                idx = int(slot)
                if 0 <= idx < num_slots:
                    active_mask[offset + idx] = False
            offset += num_slots
        return active_mask

    def _pack_slot_states(
        self,
        algo_states,
        slot_counts: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        finished_parts: list[torch.Tensor] = []
        steps_parts: list[torch.Tensor] = []
        for req_idx, num_slots in enumerate(slot_counts):
            carried = (
                algo_states[req_idx]
                if isinstance(algo_states, list)
                and req_idx < len(algo_states)
                and isinstance(algo_states[req_idx], dict)
                else None
            )
            if carried is not None:
                fin = carried["finished"].to(device=device, dtype=torch.bool)
                steps = carried["post_edit_steps"].to(device=device, dtype=torch.int32)
                if fin.numel() < num_slots:
                    pad = num_slots - fin.numel()
                    fin = torch.cat(
                        [fin, torch.zeros(pad, dtype=torch.bool, device=device)]
                    )
                    steps = torch.cat(
                        [steps, torch.zeros(pad, dtype=torch.int32, device=device)]
                    )
                else:
                    fin = fin[:num_slots]
                    steps = steps[:num_slots]
            else:
                fin = torch.zeros(num_slots, dtype=torch.bool, device=device)
                steps = torch.zeros(num_slots, dtype=torch.int32, device=device)
            finished_parts.append(fin)
            steps_parts.append(steps)
        return torch.cat(finished_parts, dim=0), torch.cat(steps_parts, dim=0)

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
        if (
            self.presence_penalty != 0.0 or self.repetition_penalty != 1.0
        ) and isinstance(algo_states, list):
            # Apply Clover-compatible presence/repetition penalty over committed
            # generated tokens only (fp32 rounding boundary matching HF).
            logits_fp32 = logits_2d.float()
            vocab_size = logits_fp32.shape[-1]
            slot_off = 0
            for req_idx, num_slots in enumerate(slot_counts):
                carried = (
                    algo_states[req_idx]
                    if req_idx < len(algo_states)
                    and isinstance(algo_states[req_idx], dict)
                    else None
                )
                committed_ids = (
                    carried.get("committed_token_ids")
                    if carried is not None
                    else None
                )
                if committed_ids:
                    t0 = slot_off * block_size
                    t1 = (slot_off + num_slots) * block_size
                    uniq = torch.tensor(
                        committed_ids, dtype=torch.long, device=device
                    )
                    uniq = uniq[(uniq >= 0) & (uniq < vocab_size)].unique()
                    if uniq.numel() > 0:
                        req_logits = logits_fp32[t0:t1]
                        if self.presence_penalty != 0.0:
                            req_logits[:, uniq] -= self.presence_penalty
                        if self.repetition_penalty != 1.0:
                            vals = req_logits[:, uniq]
                            req_logits[:, uniq] = torch.where(
                                vals > 0,
                                vals / self.repetition_penalty,
                                vals * self.repetition_penalty,
                            )
                slot_off += num_slots
            logits_2d = logits_fp32

        updated_ids, finished_out, post_edit_steps = (
            block_buffer_joint_threshold_step_torch(
                input_ids=input_ids.view(-1),
                full_logits=logits_2d,
                prompt_masks=prompt_masks,
                finished=finished,
                post_edit_steps=post_edit_steps,
                active_mask=active_mask,
                mask_id=self.mask_id,
                block_size=block_size,
                threshold=self.threshold,
                edit_threshold=self.edit_threshold,
                max_post_edit_steps=self.max_post_edit_steps,
                penalty_lambda=self.penalty_lambda,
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


Algorithm = BlockBufferJointThreshold

__all__ = ["BlockBufferJointThreshold"]
