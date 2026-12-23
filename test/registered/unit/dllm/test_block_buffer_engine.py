"""Tests for the pure multi-request Block Buffer engine."""

from __future__ import annotations

import unittest

from sglang.srt.dllm.block_buffer_engine import BlockBufferEngine
from sglang.srt.dllm.block_buffer_scheduler import BlockBufferScheduler
from sglang.srt.dllm.chunk_policy import PrefillChunkPolicy


class TestBlockBufferEngine(unittest.TestCase):
    def _logits_fn(self, token=2):
        def fn(request_id, query):
            block_size = len(query.attention_mask)
            # buffer_size * block_size query rows; active blocks not known here,
            # so provide logits for every slot; session ignores inactive slots.
            slots = block_size // 2
            slot_logits = {}
            for slot in range(slots):
                row = [0.0, 0.0, 10.0, 0.0]
                slot_logits[slot] = [row[:] for _ in range(2)]
            return slot_logits

        return fn

    def test_two_requests_progress_with_budget(self):
        scheduler = BlockBufferScheduler()
        engine = BlockBufferEngine(
            scheduler,
            block_size=2,
            buffer_size=2,
            mask_id=3,
        )
        engine.submit("a", [0, 1])
        engine.submit("b", [4, 5])
        plan, committed = engine.step_round(
            block_budget=1,
            max_blocks_per_request=1,
            logits_fn=self._logits_fn(),
        )
        self.assertEqual(sum(plan.decode_blocks.values()), 1)
        self.assertEqual(plan.decode_blocks["a"], 1)
        self.assertEqual(plan.decode_blocks["b"], 0)
        # Only a ran; b still has no committed tokens.
        self.assertEqual(len(engine.scheduler.sessions["a"].finished_tokens), 2)
        self.assertEqual(len(engine.scheduler.sessions["b"].finished_tokens), 2)

    def test_pause_skips_request(self):
        scheduler = BlockBufferScheduler()
        engine = BlockBufferEngine(
            scheduler,
            block_size=2,
            buffer_size=2,
            mask_id=3,
        )
        a = engine.submit("a", [0, 1])
        b = engine.submit("b", [4, 5])
        scheduler.pause("a")
        plan, _ = engine.step_round(
            block_budget=2,
            max_blocks_per_request=2,
            logits_fn=self._logits_fn(),
        )
        self.assertEqual(plan.decode_blocks["a"], 0)
        self.assertEqual(plan.decode_blocks["b"], 1)
        self.assertEqual(len(a.finished_tokens), 2)
        self.assertEqual(len(b.finished_tokens), 2)

    def test_prefill_budget_reduces_decode_budget(self):
        policy = PrefillChunkPolicy(min_blocks=1, max_blocks=4, initial_blocks=2)
        scheduler = BlockBufferScheduler(policy)
        engine = BlockBufferEngine(
            scheduler,
            block_size=2,
            buffer_size=2,
            mask_id=3,
        )
        engine.submit("a", [0, 1])
        plan, _ = engine.step_round(
            block_budget=2,
            max_blocks_per_request=2,
            waiting_prefill_blocks=2,
            last_step_ms=5.0,
            target_step_ms=10.0,
            logits_fn=self._logits_fn(),
        )
        self.assertEqual(plan.prefill_blocks, 2)
        self.assertEqual(plan.decode_blocks["a"], 0)

    def test_two_phase_commit_completes_across_rounds(self):
        scheduler = BlockBufferScheduler()
        engine = BlockBufferEngine(
            scheduler,
            block_size=2,
            buffer_size=2,
            mask_id=3,
        )
        session = engine.submit("a", [0, 1])
        committed_rounds = []
        for round_index in range(4):
            _, committed = engine.step_round(
                block_budget=1,
                max_blocks_per_request=1,
                logits_fn=self._logits_fn(),
            )
            if committed.get("a"):
                committed_rounds.append((round_index, committed["a"]))
        self.assertTrue(committed_rounds)
        self.assertEqual(committed_rounds[0][1], [[2, 2]])
        self.assertGreaterEqual(len(session.finished_tokens), 4)
        self.assertGreater(session.buffer.prefix_len, 2)


if __name__ == "__main__":
    unittest.main()
