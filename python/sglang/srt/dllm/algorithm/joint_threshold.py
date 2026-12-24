from typing import Any, List

import numpy as np
import torch
import torch.nn.functional as F

from sglang.srt.dllm.algorithm.base import (
    DeviceState,
    DeviceStepAlgorithm,
    while_masked,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.utils import is_npu

_is_npu = is_npu()


def _sample_with_confidence(
    logits: torch.Tensor,  # [B, blk, V]
    *,
    temperatures: list[float] | None = None,
    top_ps: list[float] | None = None,
    top_ks: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict tokens and compute T=1 confidence (Clover predict_with_confidence).

    When all rows are greedy (temperature <= 0), executes the fast bitwise-exact
    argmax path. For stochastic rows (temperature > 0), applies temperature,
    top_k, and top_p nucleus filtering before multinomial sampling while ALWAYS
    computing acceptance confidence from the unscaled T=1 post-penalty logits.
    """
    probs_t1 = F.softmax(logits.float() if logits.dtype != torch.float32 else logits, dim=-1)
    if not temperatures or all(t <= 0.0 for t in temperatures):
        x = torch.argmax(logits, dim=-1)
        p = torch.gather(probs_t1, dim=-1, index=x.unsqueeze(-1)).squeeze(-1)
        return x, p.to(logits.dtype) if logits.dtype == torch.float32 else p

    B, blk, V = logits.shape
    x = torch.argmax(logits, dim=-1)
    for row_idx in range(B):
        temp = float(temperatures[row_idx]) if row_idx < len(temperatures) else 0.0
        if temp <= 0.0:
            continue
        row_logits = logits[row_idx].float() / temp
        top_k = int(top_ks[row_idx]) if (top_ks and row_idx < len(top_ks)) else -1
        if 0 < top_k < V:
            cutoff = row_logits.topk(top_k, dim=-1).values[:, -1:]
            row_logits = row_logits.masked_fill(row_logits < cutoff, float("-inf"))
        top_p = float(top_ps[row_idx]) if (top_ps and row_idx < len(top_ps)) else 1.0
        if 0.0 < top_p < 1.0:
            sorted_logits, order = row_logits.sort(dim=-1, descending=True)
            sorted_probs = sorted_logits.softmax(dim=-1)
            remove = (sorted_probs.cumsum(dim=-1) - sorted_probs) > top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            row_logits = torch.empty_like(row_logits).scatter(-1, order, sorted_logits)
        x[row_idx] = torch.multinomial(row_logits.softmax(dim=-1), 1).squeeze(-1)
    p = torch.gather(probs_t1, dim=-1, index=x.unsqueeze(-1)).squeeze(-1)
    return x, p


def joint_threshold_update_step_vectorized(
    input_ids_1d: torch.Tensor,  # [B*blk]
    full_logits_2d: torch.Tensor,  # [B*blk, V]
    prompt_masks: torch.Tensor,  # [B, blk]
    finished: torch.Tensor,  # [B]
    post_edit_steps: torch.Tensor,  # [B]
    mask_id: int,
    blk: int,
    threshold: float,
    edit_threshold: float,
    max_post_edit_steps: int,
    penalty_lambda: float,
    temperatures: list[float] | None = None,
    top_ps: list[float] | None = None,
    top_ks: list[int] | None = None,
):
    """Batched single denoise step for joint-threshold decoding.

    Advances ``input_ids_1d`` / ``finished`` / ``post_edit_steps`` in place,
    processing every block at once (no per-row Python loop or ``.item()`` sync).
    Semantics mirror the per-row path in ``JointThreshold.step``.
    """
    B = input_ids_1d.shape[0] // blk
    V = full_logits_2d.shape[1]

    input_ids = input_ids_1d.view(B, blk)
    logits = full_logits_2d.view(B, blk, V)

    active = ~finished

    # ---------- penalty ----------
    if penalty_lambda > 0:
        prev_ids = input_ids[:, :-1]
        logits[:, 1:, :].scatter_(
            dim=2,
            index=prev_ids.unsqueeze(-1),
            src=torch.full_like(
                prev_ids.unsqueeze(-1), -penalty_lambda, dtype=logits.dtype
            ),
            reduce="add",
        )

    # ---------- argmax/sample + T=1 confidence ----------
    if temperatures and any(t > 0.0 for t in temperatures):
        x, p = _sample_with_confidence(
            logits, temperatures=temperatures, top_ps=top_ps, top_ks=top_ks
        )
    else:
        # Same ops as the per-row path (argmax over logits, then gather the softmax
        # probability), just batched: keeps decisions bitwise-aligned with it. On
        # NPU this also beats a log-domain max+logsumexp variant (fused softmax).
        x = torch.argmax(logits, dim=-1)
        p = torch.gather(
            F.softmax(logits, dim=-1), dim=-1, index=x.unsqueeze(-1)
        ).squeeze(-1)

    mask_pos = input_ids.eq(mask_id) & ~prompt_masks
    has_mask = mask_pos.any(dim=1)

    # ---------- post-edit ----------
    no_mask_active = active & (~has_mask)
    post_edit_steps.add_(no_mask_active.to(post_edit_steps.dtype))
    exceeded = post_edit_steps > max_post_edit_steps
    finished |= no_mask_active & exceeded

    # eligible rows (match original semantics)
    eligible = active & (~(no_mask_active & exceeded))

    # ---------- M2T ----------
    neg_inf = torch.full_like(p, float("-inf"))
    conf_m2t = torch.where(mask_pos, p, neg_inf)

    m2t = (conf_m2t > threshold) & (eligible & has_mask).view(B, 1)

    # force-one if needed
    hit_any = m2t.any(dim=1)
    need_force = (eligible & has_mask) & (~hit_any)

    # topk (not argmax): the per-row fallback picks its forced position with
    # torch.topk, and the two ops can break exact-confidence ties differently.
    best_idx = torch.topk(conf_m2t, k=1, dim=1).indices.squeeze(1)
    rows = torch.arange(B, device=input_ids.device)

    m2t[rows, best_idx] |= need_force

    # ---------- T2T ----------
    edit_mask = (~mask_pos) & (~prompt_masks)
    t2t = (p > edit_threshold) & (input_ids != x) & edit_mask
    t2t = t2t & eligible.view(B, 1)

    # ---------- combine ----------
    transfer = m2t | t2t
    any_transfer_row = transfer.any(dim=1)

    finished |= eligible & (~any_transfer_row)

    # apply update
    input_ids.copy_(torch.where(transfer, x, input_ids))


class JointThreshold(DeviceStepAlgorithm):
    """Joint-threshold denoising: mask-to-token (M2T) unmasking plus token-to-token
    (T2T) edits, finishing on no-change or an exhausted edit budget. The original
    prompt mask and edit budget follow each block across FDFO rounds.
    """

    can_lookahead = staticmethod(while_masked)

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.threshold = config.algorithm_config.get("threshold", 0.5)
        self.edit_threshold = config.algorithm_config.get("edit_threshold", 0)
        self.max_post_edit_steps = config.algorithm_config.get(
            "max_post_edit_steps", 16
        )
        self.penalty_lambda = config.algorithm_config.get("penalty_lambda", 0)
        # Non-overlap uses the configured implementation. Overlap always uses
        # the batched device step so no per-row Python decision synchronizes CUDA.
        self.vectorized_decoding = config.algorithm_config.get(
            "vectorized_decoding", _is_npu
        )

    def max_steps(self, block_size: int) -> int:
        return block_size + self.max_post_edit_steps + 1

    def init_device_state(self, forward_batch: ForwardBatch) -> DeviceState:
        # Freeze the original prompt mask. Recomputing it from denoised input
        # would incorrectly make generated positions immutable after a reorder.
        device = forward_batch.input_ids.device
        return {
            "prompt_masks": self._prompt_mask(forward_batch),
            "finished": torch.zeros(
                forward_batch.batch_size, dtype=torch.bool, device=device
            ),
            "post_edit_steps": torch.zeros(
                forward_batch.batch_size, dtype=torch.int32, device=device
            ),
        }

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        if self.vectorized_decoding:
            return super().init_step_state(forward_batch)
        batch_size = forward_batch.batch_size
        prompt_mask = self._prompt_mask(forward_batch)
        return [
            {
                "post_edit_steps": 0,
                "finished": False,
                "prompt_mask": prompt_mask[i],
            }
            for i in range(batch_size)
        ]

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        if self.vectorized_decoding:
            return super().step(forward_batch, full_logits, states)
        return self._step_per_row(
            forward_batch=forward_batch, full_logits=full_logits, states=states
        )

    def step_device(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        state: DeviceState,
    ) -> torch.Tensor:
        joint_threshold_update_step_vectorized(
            input_ids_1d=forward_batch.input_ids,
            full_logits_2d=full_logits,
            prompt_masks=state["prompt_masks"],
            finished=state["finished"],
            post_edit_steps=state["post_edit_steps"],
            mask_id=self.mask_id,
            blk=self.block_size,
            threshold=self.threshold,
            edit_threshold=self.edit_threshold,
            max_post_edit_steps=self.max_post_edit_steps,
            penalty_lambda=self.penalty_lambda,
        )
        return state["finished"]

    def _step_per_row(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        batch_size = forward_batch.batch_size
        done: List[bool] = []

        for i in range(batch_size):
            state = states[i]
            if state["finished"]:
                done.append(True)
                continue

            block_start = i * self.block_size
            block_end = block_start + self.block_size
            curr_input_ids = forward_batch.input_ids[block_start:block_end]
            curr_logits = full_logits[block_start:block_end]
            curr_prompt_mask = state["prompt_mask"]

            if self.penalty_lambda > 0:
                prev_ids = curr_input_ids[:-1]
                curr_logits[1:, :].scatter_(
                    1, prev_ids.unsqueeze(-1), -self.penalty_lambda, reduce="add"
                )

            x = torch.argmax(curr_logits, dim=-1)
            p = torch.squeeze(
                torch.gather(
                    F.softmax(curr_logits, dim=-1),
                    dim=-1,
                    index=torch.unsqueeze(x, -1),
                ),
                -1,
            )

            mask_index = (curr_input_ids == self.mask_id) & ~curr_prompt_mask
            has_mask = mask_index.any()

            # Mask to token (M2T)
            mask_transfer_index = torch.zeros_like(mask_index)
            budget_exhausted = False
            if has_mask:
                confidence = torch.where(mask_index, p, -np.inf)
                mask_transfer_index = confidence > self.threshold
                if not mask_transfer_index.any():
                    _, select_index = torch.topk(confidence, k=1)
                    mask_transfer_index[select_index] = True
            else:
                state["post_edit_steps"] += 1
                if state["post_edit_steps"] > self.max_post_edit_steps:
                    state["finished"] = True
                    budget_exhausted = True

            if not budget_exhausted:
                # Token to token (T2T)
                edit_mask = ~mask_index & ~curr_prompt_mask
                edit_transfer_index = (
                    (p > self.edit_threshold) & (curr_input_ids != x) & edit_mask
                )
                transfer_index = mask_transfer_index | edit_transfer_index
                if transfer_index.any():
                    curr_input_ids[transfer_index] = x[transfer_index]
                else:
                    state["finished"] = True

            # A terminating step changes nothing, so this forward already holds the
            # block's final KV: emit it now rather than after an extra forward.
            done.append(state["finished"])

        return done


Algorithm = JointThreshold
