"""Unit tests verifying vectorized BlockBufferDMax matches Diffulex bit-for-bit."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.dllm.algorithm.block_buffer_dmax import block_buffer_dmax_step_torch


def _diffulex_dmax_ref(
    block_ids: list[int],
    block_logits: torch.Tensor,
    editable_start: int,
    *,
    mask_id: int,
    accept_threshold: float = 0.5,
    commit_conf_threshold: float = 0.9,
) -> tuple[list[int], bool]:
    """Exact reference port of Diffulex LLaDA2DMaxSampler._build_dmax_block_outputs."""
    top1_tokens = torch.argmax(block_logits, dim=-1).tolist()
    logits_fp32 = block_logits.float()
    top1_logits = logits_fp32.gather(-1, torch.argmax(block_logits, dim=-1, keepdim=True)).squeeze(-1)
    top1_conf = torch.exp(top1_logits - torch.logsumexp(logits_fp32, dim=-1)).tolist()

    target = list(block_ids)
    mask_positions = [i for i, tok in enumerate(block_ids) if i >= editable_start and tok == mask_id]
    for i, tok in enumerate(block_ids):
        if i >= editable_start and tok != mask_id:
            target[i] = int(top1_tokens[i])
    if mask_positions:
        decode_upto = len(mask_positions)
        for offset, rel_idx in enumerate(mask_positions):
            if top1_conf[rel_idx] < accept_threshold:
                decode_upto = 1 if offset == 0 else offset
                break
        for rel_idx in mask_positions[:decode_upto]:
            target[rel_idx] = int(top1_tokens[rel_idx])

    no_masks = all(tok != mask_id for tok in target[editable_start:])
    same_as_prev = target[editable_start:] == block_ids[editable_start:]
    all_conf = all(top1_conf[i] >= commit_conf_threshold for i in range(editable_start, len(block_ids)))
    done = bool(no_masks and (same_as_prev or all_conf))
    return target, done


class TestBlockBufferDMax(unittest.TestCase):
    def test_first_mask_low_conf_stops_after_one(self):
        # [tokA, MASK(0.30), MASK(0.85), MASK(0.95)] -> must unmask ONLY slot 1!
        blk, V, mask_id = 4, 8, 7
        ids = torch.tensor([1, mask_id, mask_id, mask_id], dtype=torch.long)
        logits = torch.zeros(blk, V, dtype=torch.float32)
        logits[0, 2] = 5.0  # self-corrects pos 0 from 1 -> 2
        logits[1, 3] = 0.8  # low conf (< 0.5)
        logits[2, 4] = 6.0  # high conf (> 0.5), must NOT be unmasked!
        logits[3, 5] = 8.0  # high conf (> 0.5), must NOT be unmasked!

        ref_ids, ref_done = _diffulex_dmax_ref(ids.tolist(), logits, 0, mask_id=mask_id)
        got_ids, got_done, _, _ = block_buffer_dmax_step_torch(
            input_ids=ids.clone(),
            full_logits=logits,
            prompt_masks=torch.zeros(1, blk, dtype=torch.bool),
            finished=torch.zeros(1, dtype=torch.bool),
            post_edit_steps=torch.zeros(1, dtype=torch.int32),
            active_mask=torch.ones(1, dtype=torch.bool),
            mask_id=mask_id,
            block_size=blk,
            accept_threshold=0.5,
        )
        self.assertEqual(got_ids.tolist(), ref_ids)
        self.assertEqual(got_ids.tolist(), [2, 3, mask_id, mask_id])
        self.assertEqual(bool(got_done[0].item()), ref_done)
        self.assertFalse(ref_done)

    def test_randomized_parity_against_diffulex_reference(self):
        torch.manual_seed(123)
        blk, V, mask_id = 32, 64, 63
        num_slots = 12
        logits = torch.randn(num_slots * blk, V, dtype=torch.float32) * 2.5
        ids = torch.randint(0, V - 1, (num_slots, blk), dtype=torch.long)
        prompt_masks = torch.zeros(num_slots, blk, dtype=torch.bool)
        active_mask = torch.ones(num_slots, dtype=torch.bool)
        active_mask[2] = False  # DUMMY / TO_CACHE slot must stay untouched
        active_mask[9] = False

        # Mix editable_start, masks, and all-unmasked blocks
        editable_starts = [0, 5, 0, 12, 0, 0, 3, 0, 0, 0, 0, 0]
        for s in range(num_slots):
            es = editable_starts[s]
            if es > 0:
                prompt_masks[s, :es] = True
            if s % 3 != 0:
                # Sprinkle masks in editable region
                m = torch.rand(blk - es) < 0.5
                ids[s, es:][m] = mask_id

        orig_ids = ids.clone()
        got_ids, got_done, _, _ = block_buffer_dmax_step_torch(
            input_ids=ids.view(-1).clone(),
            full_logits=logits,
            prompt_masks=prompt_masks,
            finished=torch.zeros(num_slots, dtype=torch.bool),
            post_edit_steps=torch.zeros(num_slots, dtype=torch.int32),
            active_mask=active_mask,
            mask_id=mask_id,
            block_size=blk,
            accept_threshold=0.5,
            commit_conf_threshold=0.9,
        )
        got_2d = got_ids.view(num_slots, blk)
        for s in range(num_slots):
            if not active_mask[s]:
                self.assertEqual(got_2d[s].tolist(), orig_ids[s].tolist())
                self.assertFalse(bool(got_done[s].item()))
                continue
            ref_row, ref_done = _diffulex_dmax_ref(
                orig_ids[s].tolist(),
                logits[s * blk : (s + 1) * blk],
                editable_starts[s],
                mask_id=mask_id,
            )
            self.assertEqual(got_2d[s].tolist(), ref_row, f"slot {s} tokens mismatch")
            self.assertEqual(bool(got_done[s].item()), ref_done, f"slot {s} done mismatch")


if __name__ == "__main__":
    unittest.main()
