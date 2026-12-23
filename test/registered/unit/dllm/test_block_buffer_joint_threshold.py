"""Torch-free reference tests for Block Buffer JointThreshold stepping."""

from __future__ import annotations

import unittest

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from sglang.srt.dllm.block_buffer import BlockStatus, DllmBlockBuffer
from sglang.srt.dllm.block_buffer_step import (
    SlotJointThresholdState,
    apply_joint_threshold_to_buffer,
    joint_threshold_step_slot,
)


def _state(block_size, **kwargs):
    return SlotJointThresholdState(
        prompt_mask=tuple([False] * block_size),
        **kwargs,
    )


class TestJointThresholdSlot(unittest.TestCase):
    def test_m2t_unmasks_confident_tokens(self):
        ids, state, done = joint_threshold_step_slot(
            [0, 0],
            [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]],
            _state(2),
            mask_id=0,
            block_size=2,
            threshold=0.5,
        )
        self.assertEqual(ids, [2, 2])
        self.assertFalse(done)
        self.assertFalse(state.finished)
        self.assertEqual(state.post_edit_steps, 0)

    def test_m2t_force_one_when_no_confidence_passes(self):
        ids, state, done = joint_threshold_step_slot(
            [9, 9],
            [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]],
            _state(2),
            mask_id=9,
            block_size=2,
            threshold=0.99,
        )
        self.assertEqual(ids, [2, 9])
        self.assertFalse(done)

    def test_t2t_edit_then_finish_when_stable(self):
        first_ids, state, done = joint_threshold_step_slot(
            [1, 1],
            [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]],
            _state(2),
            mask_id=0,
            block_size=2,
            edit_threshold=0.0,
        )
        self.assertEqual(first_ids, [2, 2])
        self.assertFalse(done)
        self.assertEqual(state.post_edit_steps, 1)

        second_ids, state, done = joint_threshold_step_slot(
            first_ids,
            [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]],
            state,
            mask_id=0,
            block_size=2,
            edit_threshold=0.0,
        )
        self.assertEqual(second_ids, [2, 2])
        self.assertTrue(done)
        self.assertEqual(state.post_edit_steps, 2)

    def test_post_edit_budget_finishes_block(self):
        state = _state(2, post_edit_steps=16)
        ids, state, done = joint_threshold_step_slot(
            [1, 1],
            [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]],
            state,
            mask_id=0,
            block_size=2,
            max_post_edit_steps=16,
        )
        self.assertEqual(ids, [1, 1])
        self.assertTrue(done)
        self.assertTrue(state.finished)

    def test_prompt_mask_is_immutable(self):
        state = SlotJointThresholdState(prompt_mask=(True, False))
        ids, _, done = joint_threshold_step_slot(
            [0, 0],
            [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]],
            state,
            mask_id=0,
            block_size=2,
            threshold=0.5,
        )
        self.assertEqual(ids[0], 0)
        self.assertEqual(ids[1], 2)
        self.assertFalse(done)


class TestBufferJointThreshold(unittest.TestCase):
    def test_only_active_slots_are_updated(self):
        buffer = DllmBlockBuffer.from_prompt(block_size=2, buffer_size=2, prompt_len=4)
        buffer.activate_next()
        self.assertEqual(buffer.blocks[0].status, BlockStatus.ACTIVE)
        self.assertEqual(buffer.blocks[1].status, BlockStatus.DUMMY)

        ids = [[0, 0], [7, 7]]
        logits = [[[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]], [[0.0, 10.0, 0.0], [0.0, 10.0, 0.0]]]
        states = [_state(2), _state(2)]
        updated, new_states, done = apply_joint_threshold_to_buffer(
            buffer,
            ids,
            logits,
            states,
            mask_id=0,
            threshold=0.5,
            edit_threshold=0.0,
        )
        self.assertEqual(updated[0], [2, 2])
        self.assertEqual(updated[1], [7, 7])
        self.assertEqual(done, [False, False])
        self.assertEqual(new_states[0].post_edit_steps, 0)

        # Next step has no transferable tokens and marks the block ready.
        updated, new_states, done = apply_joint_threshold_to_buffer(
            buffer,
            updated,
            logits,
            new_states,
            mask_id=0,
            threshold=0.5,
            edit_threshold=0.0,
        )
        self.assertTrue(done[0])
        self.assertTrue(buffer.blocks[0].commit_ready)
        self.assertEqual(buffer.prepare_to_cache(), [buffer.blocks[0].block_id])
        self.assertEqual(buffer.blocks[0].status, BlockStatus.TO_CACHE)
        self.assertEqual(buffer.blocks[1].status, BlockStatus.DUMMY)


@unittest.skipIf(torch is None, "torch is required for the torch adapter test")
class TestJointThresholdTorchAdapter(unittest.TestCase):
    def test_inactive_slots_are_untouched(self):
        from sglang.srt.dllm.block_buffer_torch import (
            block_buffer_joint_threshold_step_torch,
        )

        block_size = 2
        input_ids = torch.tensor([0, 0, 7, 7], dtype=torch.int64)
        logits = torch.zeros((4, 3), dtype=torch.float32)
        for row in range(4):
            logits[row, 2] = 10.0
        prompt_masks = torch.zeros((2, block_size), dtype=torch.bool)
        finished = torch.zeros(2, dtype=torch.bool)
        post_edit_steps = torch.zeros(2, dtype=torch.int32)
        active_mask = torch.tensor([True, False])
        updated, finished_out, steps = block_buffer_joint_threshold_step_torch(
            input_ids,
            logits,
            prompt_masks,
            finished,
            post_edit_steps,
            active_mask,
            mask_id=0,
            block_size=block_size,
            threshold=0.5,
        )
        self.assertEqual(updated.tolist(), [2, 2, 7, 7])
        self.assertEqual(finished_out.tolist(), [False, False])
        self.assertEqual(steps.tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()
