"""Tests for the pure block-chunk scheduler scaffold."""

from __future__ import annotations

import unittest

from sglang.srt.dllm.block_buffer_scheduler import BlockBufferScheduler
from sglang.srt.dllm.block_buffer_session import BlockBufferSession
from sglang.srt.dllm.chunk_policy import PrefillChunkPolicy


def _session(prompt_tokens):
    return BlockBufferSession(
        block_size=2,
        buffer_size=2,
        mask_id=3,
        prompt_tokens=prompt_tokens,
    )


class TestBlockBufferScheduler(unittest.TestCase):
    def test_plans_decode_blocks_and_respects_pause(self):
        scheduler = BlockBufferScheduler(PrefillChunkPolicy(initial_blocks=1))
        session_a = _session([0, 1])
        session_a.activate_next()
        session_a.activate_next()
        scheduler.add_request("a", session_a)
        scheduler.add_request("b", _session([2, 3]))
        plan = scheduler.plan_round(block_budget=3, max_blocks_per_request=2)
        self.assertEqual(plan.decode_blocks, {"a": 2, "b": 1})
        self.assertEqual(plan.prefill_blocks, 0)

        scheduler.pause("a")
        plan = scheduler.plan_round(block_budget=3, max_blocks_per_request=2)
        self.assertEqual(plan.decode_blocks["a"], 0)
        self.assertEqual(plan.decode_blocks["b"], 1)

    def test_prefill_chunk_uses_remaining_budget(self):
        policy = PrefillChunkPolicy(min_blocks=1, max_blocks=4, initial_blocks=2)
        scheduler = BlockBufferScheduler(policy)
        session = _session([0, 1])
        session.activate_next()
        session.activate_next()
        scheduler.add_request("a", session)
        plan = scheduler.plan_round(
            block_budget=4,
            max_blocks_per_request=2,
            waiting_prefill_blocks=2,
            last_step_ms=5.0,
            target_step_ms=10.0,
        )
        self.assertEqual(plan.prefill_blocks, 2)
        self.assertEqual(plan.decode_blocks["a"], 2)

    def test_remove_request(self):
        scheduler = BlockBufferScheduler()
        scheduler.add_request("a", _session([0, 1]))
        self.assertIsNotNone(scheduler.remove_request("a"))
        self.assertIsNone(scheduler.remove_request("a"))
        self.assertEqual(scheduler.plan_round(block_budget=2, max_blocks_per_request=1).decode_blocks, {})


if __name__ == "__main__":
    unittest.main()
