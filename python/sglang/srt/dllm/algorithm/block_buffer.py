"""Block Buffer JointThreshold algorithm entry point.

The scheduler-facing wiring is incremental; this module defines the worker
side contract over a flattened ``[batch, buffer_size, block_size]`` canvas.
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
    """JointThreshold over a per-request fixed-size Block Buffer window."""

    requires_separate_context_encoding = False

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

    def max_steps(self, block_size: int) -> int:
        return block_size + self.max_post_edit_steps + 1

    def _init_buffer_state(
        self, forward_batch: ForwardBatch, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = forward_batch.input_ids.device
        slots = batch_size * self.buffer_size
        block_size = self.block_size
        if forward_batch.dllm_prompt_mask is not None:
            prompt_masks = forward_batch.dllm_prompt_mask.view(slots, block_size)
        else:
            prompt_masks = (
                forward_batch.input_ids.view(slots, block_size) != self.mask_id
            )
        finished = torch.zeros(slots, dtype=torch.bool, device=device)
        post_edit_steps = torch.zeros(slots, dtype=torch.int32, device=device)
        active_mask = torch.ones(slots, dtype=torch.bool, device=device)
        dummy_blocks = forward_batch.dllm_dummy_blocks or [()] * batch_size
        for req_idx, dummy in enumerate(dummy_blocks):
            for slot in dummy:
                active_mask[req_idx * self.buffer_size + int(slot)] = False
        return prompt_masks, finished, post_edit_steps, active_mask

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states=None,
    ):
        if getattr(forward_batch, "dllm_is_pure_prefill", False):
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            accept_lens = (
                [int(x) for x in forward_batch.extend_seq_lens_cpu]
                if self.fdfo and forward_batch.extend_seq_lens_cpu is not None
                else None
            )
            return out.logits_output, [], accept_lens, None, out.can_run_graph
        out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
        full_logits = out.logits_output.full_logits
        batch_size = forward_batch.batch_size
        slots = batch_size * self.buffer_size
        block_size = self.block_size
        input_ids = forward_batch.input_ids

        if isinstance(algo_states, list):
            if algo_states and all(isinstance(s, dict) for s in algo_states):
                prompt_masks = torch.cat(
                    [s["prompt_masks"] for s in algo_states], dim=0
                )
                finished = torch.cat([s["finished"] for s in algo_states], dim=0)
                post_edit_steps = torch.cat(
                    [s["post_edit_steps"] for s in algo_states], dim=0
                )
                active_mask = torch.cat(
                    [s["active_mask"] for s in algo_states], dim=0
                )
            else:
                prompt_masks, finished, post_edit_steps, active_mask = (
                    self._init_buffer_state(forward_batch, batch_size)
                )
        elif isinstance(algo_states, dict):
            prompt_masks = algo_states["prompt_masks"]
            finished = algo_states["finished"]
            post_edit_steps = algo_states["post_edit_steps"]
            active_mask = algo_states["active_mask"]
        else:
            prompt_masks, finished, post_edit_steps, active_mask = (
                self._init_buffer_state(forward_batch, batch_size)
            )

        block_buffer_joint_threshold_step_torch(
            input_ids=input_ids.view(-1),
            full_logits=full_logits.view(slots * block_size, -1),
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
        next_token_ids = input_ids.view(batch_size, self.buffer_size * block_size)
        new_states = [
            {
                "prompt_masks": prompt_masks[req_idx * self.buffer_size : (req_idx + 1) * self.buffer_size],
                "finished": finished[req_idx * self.buffer_size : (req_idx + 1) * self.buffer_size],
                "post_edit_steps": post_edit_steps[req_idx * self.buffer_size : (req_idx + 1) * self.buffer_size],
                "active_mask": active_mask[req_idx * self.buffer_size : (req_idx + 1) * self.buffer_size],
            }
            for req_idx in range(batch_size)
        ]
        return out.logits_output, next_token_ids, None, new_states, out.can_run_graph


Algorithm = BlockBufferJointThreshold

__all__ = ["BlockBufferJointThreshold"]
