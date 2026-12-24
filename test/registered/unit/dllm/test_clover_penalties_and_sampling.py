"""Unit tests for Clover-35B penalties, think-end bias, length penalty, and sampling."""

from __future__ import annotations

import types
import unittest

import torch

from sglang.srt.dllm.algorithm.block_buffer import (
    BlockBufferJointThreshold,
    apply_clover_penalties_to_slot_logits,
)
from sglang.srt.dllm.algorithm.joint_threshold import (
    joint_threshold_update_step_vectorized,
)


def _hf_clover_reference_apply(
    logits: torch.Tensor,
    block: torch.Tensor,
    *,
    mask_id: int,
    committed: list[int],
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    dllm_length_penalty: float = 0.0,
    dllm_length_penalty_start: int = 8192,
    dllm_length_penalty_window: int = 8192,
    dllm_think_end_bias: float = 0.0,
    dllm_think_end_start: int = 4096,
    dllm_think_end_window: int = 4096,
    dllm_think_end_token_id: int | None = None,
    stop_token_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    """Exact mirror of HF sampling_clover_moe.py::CloverPenaltyState.apply."""
    out = logits.clone().float()
    V = out.shape[-1]
    counts = torch.zeros(V, dtype=torch.int64, device=out.device)
    if committed:
        t = torch.tensor(committed, dtype=torch.long, device=out.device)
        counts.index_add_(0, t, torch.ones_like(t))
    seen = counts > 0
    if frequency_penalty:
        out.sub_(counts.float() * frequency_penalty)
    if presence_penalty:
        out.sub_(seen * presence_penalty)
    if repetition_penalty != 1.0:
        vals = out[:, seen]
        out[:, seen] = torch.where(
            vals < 0, vals * repetition_penalty, vals / repetition_penalty
        )
    positions = len(committed) + torch.arange(1, out.shape[0] + 1, device=out.device)

    def ramp(start, window, strength):
        return ((positions.float() - start) / window).clamp(0, 1) * strength

    if dllm_length_penalty and stop_token_ids:
        stops = sorted({i for i in stop_token_ids if 0 <= i < V})
        out[:, stops] += ramp(
            dllm_length_penalty_start, dllm_length_penalty_window, dllm_length_penalty
        )[:, None]
    if dllm_think_end_bias and dllm_think_end_token_id is not None:
        close = dllm_think_end_token_id
        visible_close = ((block != mask_id) & (block == close)).any()
        enabled = ~(seen[close] | visible_close)
        out[:, close] += enabled * ramp(
            dllm_think_end_start, dllm_think_end_window, dllm_think_end_bias
        )
    return out


class TestCloverPenaltiesAndSampling(unittest.TestCase):
    def test_exact_parity_with_hf_clover_penalty_state(self):
        torch.manual_seed(42)
        blk, V, mask_id = 32, 64, 63
        close_id = 60
        stop_ids = (61, 62)
        logits = torch.randn(blk, V, dtype=torch.float32) * 3.0
        committed = [1, 2, 2, 5, 5, 5] + [7] * 5000  # len=5006 -> inside think ramp!
        block_ids = torch.full((blk,), mask_id, dtype=torch.long)
        block_ids[:4] = torch.tensor([1, 2, 3, 4])

        ref = _hf_clover_reference_apply(
            logits,
            block_ids,
            mask_id=mask_id,
            committed=committed,
            presence_penalty=0.9,
            frequency_penalty=0.2,
            repetition_penalty=1.05,
            dllm_length_penalty=10.0,
            dllm_length_penalty_start=4096,
            dllm_length_penalty_window=2048,
            dllm_think_end_bias=10.0,
            dllm_think_end_start=4096,
            dllm_think_end_window=4096,
            dllm_think_end_token_id=close_id,
            stop_token_ids=stop_ids,
        )
        got = apply_clover_penalties_to_slot_logits(
            logits.clone(),
            input_ids_1d=block_ids,
            slot_counts=[1],
            algo_states=[{"committed_token_ids": committed, "committed_length": len(committed)}],
            block_size=blk,
            mask_id=mask_id,
            default_presence_penalty=0.9,
            default_frequency_penalty=0.2,
            default_repetition_penalty=1.05,
            default_length_penalty=10.0,
            default_length_penalty_start=4096,
            default_length_penalty_window=2048,
            default_think_end_bias=10.0,
            default_think_end_start=4096,
            default_think_end_window=4096,
            default_think_end_token_id=close_id,
            default_stop_token_ids=stop_ids,
        )
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_think_end_bias_disables_when_visible_or_committed(self):
        blk, V, mask_id, close_id = 8, 32, 31, 28
        logits = torch.zeros(blk, V, dtype=torch.float32)

        # Case 1: close_id NOT committed and NOT visible -> bias applied
        block_no_close = torch.full((blk,), mask_id, dtype=torch.long)
        out1 = apply_clover_penalties_to_slot_logits(
            logits.clone(),
            input_ids_1d=block_no_close,
            slot_counts=[1],
            algo_states=[{"committed_token_ids": [1] * 8192, "committed_length": 8192}],
            block_size=blk,
            mask_id=mask_id,
            default_think_end_bias=10.0,
            default_think_end_start=4096,
            default_think_end_window=4096,
            default_think_end_token_id=close_id,
        )
        self.assertTrue(torch.allclose(out1[:, close_id], torch.full((blk,), 10.0)))

        # Case 2: close_id visible in active block -> bias suppressed
        block_vis_close = block_no_close.clone()
        block_vis_close[2] = close_id
        out2 = apply_clover_penalties_to_slot_logits(
            logits.clone(),
            input_ids_1d=block_vis_close,
            slot_counts=[1],
            algo_states=[{"committed_token_ids": [1] * 8192, "committed_length": 8192}],
            block_size=blk,
            mask_id=mask_id,
            default_think_end_bias=10.0,
            default_think_end_start=4096,
            default_think_end_window=4096,
            default_think_end_token_id=close_id,
        )
        self.assertTrue(torch.allclose(out2[:, close_id], torch.zeros(blk)))

        # Case 3: close_id already committed -> bias suppressed
        out3 = apply_clover_penalties_to_slot_logits(
            logits.clone(),
            input_ids_1d=block_no_close,
            slot_counts=[1],
            algo_states=[
                {
                    "committed_token_ids": [1] * 8191 + [close_id],
                    "committed_length": 8192,
                }
            ],
            block_size=blk,
            mask_id=mask_id,
            default_think_end_bias=10.0,
            default_think_end_start=4096,
            default_think_end_window=4096,
            default_think_end_token_id=close_id,
        )
        self.assertTrue(torch.allclose(out3[:, close_id], torch.zeros(blk)))

    def test_validate_request_allows_penalties_rejects_min_new_tokens(self):
        req_ok = types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                presence_penalty=0.9,
                frequency_penalty=0.1,
                repetition_penalty=1.05,
                min_new_tokens=0,
            )
        )
        self.assertIsNone(BlockBufferJointThreshold.validate_request(req_ok))

        req_bad = types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
                min_new_tokens=16,
            )
        )
        self.assertIsNotNone(BlockBufferJointThreshold.validate_request(req_bad))

    def test_stochastic_sampling_uses_t1_confidence(self):
        torch.manual_seed(7)
        blk, V, mask_id = 4, 8, 7
        # Dominant token 0 has logit 10.0 (T=1 prob ~0.999 > 0.95); token 1 has logit 1.0
        logits = torch.zeros(1, blk, V, dtype=torch.float32)
        logits[:, :, 0] = 10.0
        logits[:, :, 1] = 1.0
        input_ids = torch.full((blk,), mask_id, dtype=torch.long)
        prompt_masks = torch.zeros(1, blk, dtype=torch.bool)
        finished = torch.zeros(1, dtype=torch.bool)
        post_edit = torch.zeros(1, dtype=torch.int32)

        joint_threshold_update_step_vectorized(
            input_ids_1d=input_ids,
            full_logits_2d=logits.view(blk, V),
            prompt_masks=prompt_masks,
            finished=finished,
            post_edit_steps=post_edit,
            mask_id=mask_id,
            blk=blk,
            threshold=0.95,
            edit_threshold=1.0,
            max_post_edit_steps=0,
            penalty_lambda=0.0,
            temperatures=[0.7],
            top_ps=[0.95],
            top_ks=[4],
        )
        # With T=0.7 & logit gap 9.0, all 4 positions sample token 0 with T=1 conf > 0.99
        self.assertTrue((input_ids == 0).all().item())


if __name__ == "__main__":
    unittest.main()
