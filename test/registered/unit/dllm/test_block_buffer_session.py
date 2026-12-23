"""End-to-end CPU reference tests for the Block Buffer control loop."""

from __future__ import annotations

import unittest

from sglang.srt.dllm.block_buffer_session import BlockBufferSession


def _confident(block_size: int, token: int, vocab: int = 4):
    row = [0.0] * vocab
    row[token] = 10.0
    return [row[:] for _ in range(block_size)]


class TestBlockBufferSession(unittest.TestCase):
    def test_end_to_end_two_phase_commit_and_slide(self):
        session = BlockBufferSession(
            block_size=2,
            buffer_size=2,
            mask_id=3,
            prompt_tokens=[0, 1],
            threshold=0.5,
        )
        self.assertEqual(session.finished_tokens, [0, 1])
        self.assertEqual(session.active_block_ids, ())
        block = session.activate_next()
        self.assertEqual(block.start, 2)
        self.assertEqual(session.active_block_ids, (block.block_id,))

        query = session.snapshot()
        self.assertEqual(query.input_ids, [3, 3, 3, 3])
        # Block 0: prefix 0..1 + own keys, dummy 0..1 not visible.
        self.assertEqual(query.attention_mask[0], [True, True, True, True, False, False])
        self.assertEqual(query.dummy_block_indices, (1,))

        # Step 1: unmask both positions.
        result = session.step({0: _confident(2, 2)})
        self.assertEqual(session.slot_tokens[0], [2, 2])
        self.assertFalse(result.to_cache_block_ids)
        self.assertEqual(session.to_cache_block_ids, ())

        # Step 2: stable, block finishes and is marked TO_CACHE.
        result = session.step({0: _confident(2, 2)})
        self.assertTrue(result.done_by_slot[0])
        self.assertEqual(result.to_cache_block_ids, (block.block_id,))
        self.assertEqual(session.to_cache_block_ids, (block.block_id,))
        # TO_CACHE is included in the next forward before retirement.
        query2 = session.snapshot()
        self.assertEqual(query2.input_ids[:2], [2, 2])
        self.assertEqual(query2.to_cache_block_ids, (block.block_id,))
        self.assertEqual(len(session.finished_tokens), 2)

        committed = session.finish_forward({block.block_id})
        self.assertEqual(committed, [[2, 2]])
        self.assertEqual(session.finished_tokens, [0, 1, 2, 2])
        self.assertEqual(session.buffer.prefix_len, 4)
        self.assertEqual(session.active_block_ids, ())

    def test_unaligned_prompt_tail_is_editable_after_prompt_prefix(self):
        session = BlockBufferSession(
            block_size=2,
            buffer_size=2,
            mask_id=3,
            prompt_tokens=[0, 1, 2],
            threshold=0.5,
        )
        # Tokens [0,1] are committed prefix; slot 0 holds prompt token 2 + mask.
        self.assertEqual(session.finished_tokens, [0, 1])
        self.assertEqual(session.slot_tokens[0], [2, 3])
        self.assertEqual(session.active_block_ids, (1,))
        # Only editable position is unmasked; prompt tail stays fixed.
        self.assertEqual(session.slot_states[0].prompt_mask, (True, False))
        session.step({0: _confident(2, 2)})
        self.assertEqual(session.slot_tokens[0], [2, 2])

    def test_session_activation_policy(self):
        session = BlockBufferSession(
            block_size=2,
            buffer_size=2,
            mask_id=3,
            prompt_tokens=[0, 1],
        )
        session.activate_next()
        # First block unmasked tokens but not finished yet.
        session.step({0: _confident(2, 2)})
        block0 = session.buffer.blocks[0]
        self.assertGreaterEqual(block0.progress, 0.0)
        # Activating a second block leaves both active.
        session.activate_next()
        self.assertEqual(len(session.active_block_ids), 2)

    def test_stress_commit_slide_loop(self):
        session = BlockBufferSession(
            block_size=2,
            buffer_size=3,
            mask_id=3,
            prompt_tokens=[0, 1],
            threshold=0.5,
        )
        expected_prefix = 2
        expected_committed = [0, 1]
        for round_index in range(24):
            if not session.active_block_ids:
                block = session.activate_next()
                self.assertIsNotNone(block)
                slot = session.buffer.blocks.index(block)
            else:
                slot = session.buffer.active_block_indices[0]
            # Two denoise steps per active front block: unmask then stabilize.
            session.step({slot: _confident(2, 4 + (round_index % 2), vocab=6)})
            result = session.step({slot: _confident(2, 4 + (round_index % 2), vocab=6)})
            self.assertTrue(result.to_cache_block_ids)
            # Next forward includes TO_CACHE and then retires it.
            before = len(session.finished_tokens)
            committed = session.finish_forward()
            self.assertEqual(len(committed), 1)
            expected_prefix += 2
            expected_committed.extend(committed[0])
            self.assertEqual(session.buffer.prefix_len, expected_prefix)
            self.assertEqual(session.finished_tokens, expected_committed)
            self.assertEqual(len(session.finished_tokens), before + 2)
            self.assertEqual(len(session.buffer.blocks), 3)
            # DUMMY/TO_CACHE tokens must never leak into committed output.
            self.assertTrue(all(tok != 3 for tok in session.finished_tokens))
            self.assertEqual(session.snapshot().dummy_block_indices, (0, 1, 2))

if __name__ == "__main__":
    unittest.main()
