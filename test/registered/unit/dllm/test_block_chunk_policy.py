"""Reference tests for the block-chunk (PP) scheduling policy."""

from __future__ import annotations

import unittest

from sglang.srt.dllm.chunk_policy import (
    PrefillChunkPolicy,
    allocate_block_chunks,
)


class TestPrefillChunkPolicy(unittest.TestCase):
    def test_grows_when_under_target_and_queue_present(self):
        policy = PrefillChunkPolicy(min_blocks=1, max_blocks=8, initial_blocks=1)
        self.assertEqual(
            policy.select(waiting_blocks=5, last_step_ms=5.0, target_step_ms=10.0),
            2,
        )
        self.assertEqual(
            policy.select(waiting_blocks=5, last_step_ms=5.0, target_step_ms=10.0),
            4,
        )

    def test_shrinks_when_over_target(self):
        policy = PrefillChunkPolicy(min_blocks=1, max_blocks=8, initial_blocks=4)
        self.assertEqual(
            policy.select(waiting_blocks=8, last_step_ms=20.0, target_step_ms=10.0),
            2,
        )
        self.assertEqual(
            policy.select(waiting_blocks=8, last_step_ms=20.0, target_step_ms=10.0),
            1,
        )

    def test_never_exceeds_waiting_or_bounds(self):
        policy = PrefillChunkPolicy(min_blocks=1, max_blocks=3, initial_blocks=2)
        self.assertEqual(
            policy.select(waiting_blocks=1, last_step_ms=1.0, target_step_ms=10.0),
            1,
        )
        self.assertEqual(
            policy.select(waiting_blocks=10, last_step_ms=1.0, target_step_ms=10.0),
            2,
        )
        self.assertEqual(
            policy.select(waiting_blocks=10, last_step_ms=1.0, target_step_ms=10.0),
            3,
        )
        self.assertEqual(
            policy.select(waiting_blocks=0, last_step_ms=1.0, target_step_ms=10.0),
            0,
        )


class TestAllocateBlockChunks(unittest.TestCase):
    def test_allocates_fairly_within_budget(self):
        allocation = allocate_block_chunks(
            {"a": 3, "b": 3, "c": 2},
            block_budget=5,
            max_blocks_per_request=2,
        )
        self.assertEqual(sum(allocation.values()), 5)
        self.assertEqual(allocation["a"], 2)
        self.assertEqual(allocation["b"], 2)
        self.assertEqual(allocation["c"], 1)

    def test_handles_empty_and_zero_budget(self):
        self.assertEqual(
            allocate_block_chunks({}, block_budget=4, max_blocks_per_request=2),
            {},
        )
        self.assertEqual(
            allocate_block_chunks({"a": 2}, block_budget=0, max_blocks_per_request=2),
            {"a": 0},
        )


class TestDllmSchedulerModeConfig(unittest.TestCase):
    def test_scheduler_mode_and_pp_flag(self):
        from sglang.srt.dllm.config import DllmConfig

        leg = DllmConfig("JointThreshold", {}, 32, 156895, 4)
        self.assertEqual(leg.scheduler_mode, "legacy")
        self.assertFalse(leg.is_pp_scheduler)

        buf = DllmConfig(
            "BlockBufferJointThreshold", {}, 32, 156895, 4, block_buffer_size=4
        )
        self.assertEqual(buf.scheduler_mode, "block_buffer")
        self.assertFalse(buf.is_pp_scheduler)

        pp = DllmConfig(
            "BlockBufferJointThreshold",
            {},
            32,
            156895,
            4,
            block_buffer_size=4,
            scheduler_mode="pp",
        )
        self.assertEqual(pp.scheduler_mode, "pp")
        self.assertTrue(pp.is_pp_scheduler)

        with self.assertRaises(ValueError):
            DllmConfig("JointThreshold", {}, 32, 156895, 4, scheduler_mode="invalid")


if __name__ == "__main__":
    unittest.main()
