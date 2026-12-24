"""Unit tests for the dLLM Block Buffer state machine."""

from __future__ import annotations

import unittest

from sglang.srt.dllm.block_buffer import (
    BlockStatus,
    DllmBlockBuffer,
)


class TestBlockBufferInit(unittest.TestCase):
    def test_aligned_prompt_starts_with_dummies(self):
        buf = DllmBlockBuffer.from_prompt(block_size=4, buffer_size=3, prompt_len=8)
        self.assertEqual(buf.prefix_len, 8)
        self.assertEqual(buf.query_len, 12)
        self.assertEqual(
            [b.start for b in buf.blocks],
            [8, 12, 16],
        )
        self.assertEqual([b.status for b in buf.blocks], [BlockStatus.DUMMY] * 3)
        self.assertEqual(buf.dummy_block_indices, (0, 1, 2))

    def test_unaligned_prompt_keeps_editable_tail_in_buffer(self):
        buf = DllmBlockBuffer.from_prompt(block_size=4, buffer_size=3, prompt_len=6)
        self.assertEqual(buf.prefix_len, 4)
        first = buf.blocks[0]
        self.assertEqual((first.start, first.end), (4, 8))
        self.assertEqual(first.status, BlockStatus.ACTIVE)
        self.assertEqual(first.editable_start, 2)
        self.assertEqual(buf.dummy_block_indices, (1, 2))
        self.assertEqual(buf.buffer_end, 16)

    def test_prompt_shorter_than_block_is_active_tail(self):
        buf = DllmBlockBuffer.from_prompt(block_size=4, buffer_size=2, prompt_len=2)
        self.assertEqual(buf.prefix_len, 0)
        first = buf.blocks[0]
        self.assertEqual((first.start, first.end, first.editable_start), (0, 4, 2))
        self.assertEqual(first.status, BlockStatus.ACTIVE)
        self.assertEqual(buf.dummy_block_indices, (1,))

    def test_zero_prompt_starts_all_dummy(self):
        buf = DllmBlockBuffer.from_prompt(block_size=4, buffer_size=2, prompt_len=0)
        self.assertEqual(buf.prefix_len, 0)
        self.assertEqual(buf.dummy_block_indices, (0, 1))

    def test_aligned_tail_can_be_active(self):
        buf = DllmBlockBuffer.from_prompt(
            block_size=4,
            buffer_size=2,
            prompt_len=4,
            tail_is_active=True,
        )
        self.assertEqual(buf.prefix_len, 0)
        self.assertEqual(buf.blocks[0].status, BlockStatus.ACTIVE)
        self.assertEqual(buf.blocks[0].start, 0)
        self.assertEqual(buf.dummy_block_indices, (1,))


class TestBlockBufferTransitions(unittest.TestCase):
    def _buffer(self):
        buf = DllmBlockBuffer.from_prompt(block_size=4, buffer_size=3, prompt_len=8)
        first = buf.activate_next()
        self.assertIsNotNone(first)
        return buf

    def test_activation_is_fifo(self):
        buf = self._buffer()
        second = buf.activate_next()
        self.assertEqual(second.block_id, 3)
        self.assertEqual(buf.active_block_indices, (0, 1))
        self.assertEqual(buf.dummy_block_indices, (2,))

    def test_two_phase_commit_and_slide(self):
        buf = self._buffer()
        block_id = buf.blocks[0].block_id
        buf.update_block(block_id, progress=1.0, commit_ready=True)
        self.assertEqual(buf.prepare_to_cache(), [block_id])
        self.assertEqual(buf.blocks[0].status, BlockStatus.TO_CACHE)
        # KV has not been written yet: cannot retire.
        self.assertEqual(buf.commit_written_to_cache(set()), [])
        committed = buf.commit_written_to_cache({block_id})
        self.assertEqual([b.block_id for b in committed], [block_id])
        self.assertEqual(committed[0].status, BlockStatus.IN_CACHE)
        self.assertEqual(buf.prefix_len, 12)
        self.assertEqual(buf.dummy_block_indices, (0, 1, 2))
        self.assertEqual(buf.blocks[-1].start, 20)

    def test_multiple_front_blocks_commit_in_order(self):
        buf = self._buffer()
        buf.activate_next()
        first, second = buf.blocks[0], buf.blocks[1]
        buf.update_block(first.block_id, progress=1.0, commit_ready=True)
        buf.update_block(second.block_id, progress=1.0, commit_ready=True)
        self.assertEqual(
            buf.prepare_to_cache(),
            [first.block_id, second.block_id],
        )
        committed = buf.commit_written_to_cache(
            {first.block_id, second.block_id, 999}
        )
        self.assertEqual([b.block_id for b in committed], [first.block_id, second.block_id])
        self.assertEqual(buf.prefix_len, 16)
        self.assertEqual([b.status for b in buf.blocks], [BlockStatus.DUMMY] * 3)

    def test_cannot_skip_front_block(self):
        buf = self._buffer()
        buf.activate_next()
        first, second = buf.blocks[0], buf.blocks[1]
        buf.update_block(second.block_id, progress=1.0, commit_ready=True)
        self.assertEqual(buf.prepare_to_cache(), [])
        buf.update_block(first.block_id, progress=1.0, commit_ready=True)
        self.assertEqual(buf.prepare_to_cache(), [first.block_id, second.block_id])

    def test_activation_policy_requires_progress_and_stability(self):
        buf = self._buffer()
        block = buf.blocks[0]
        self.assertFalse(buf.should_activate_next())
        buf.update_block(block.block_id, progress=0.6, stability=0.4)
        self.assertFalse(buf.should_activate_next())
        buf.update_block(block.block_id, progress=0.6, stability=0.8)
        self.assertTrue(buf.should_activate_next())
        activated = buf.try_activate_next()
        self.assertEqual(activated.block_id, buf.blocks[1].block_id)

    def test_build_query_and_attention_mask(self):
        buf = DllmBlockBuffer.from_prompt(block_size=2, buffer_size=2, prompt_len=2)
        buf.activate_next()
        ids, positions = buf.build_query(
            {0: [5, 6]},
            dummy_token_id=0,
        )
        self.assertEqual(ids, [5, 6, 0, 0])
        self.assertEqual(positions, [2, 3, 4, 5])
        mask = buf.attention_mask()
        self.assertEqual(len(mask), 4)
        self.assertEqual(len(mask[0]), 2 + 4)
        # Real query block sees prefix and itself but not dummy keys.
        self.assertEqual(mask[0], [True, True, True, True, False, False])
        # Dummy query rows only attend to themselves.
        self.assertEqual(mask[2], [False] * 4 + [True, False])
        self.assertEqual(mask[3], [False] * 4 + [False, True])

    def test_single_slot_buffer_commit_and_slide(self):
        buf = DllmBlockBuffer.from_prompt(block_size=4, buffer_size=1, prompt_len=4)
        blk = buf.activate_next()
        self.assertEqual(blk.start, 4)
        buf.update_block(blk.block_id, progress=1.0, commit_ready=True)
        self.assertEqual(buf.prepare_to_cache(), [blk.block_id])
        committed = buf.commit_written_to_cache({blk.block_id})
        self.assertEqual([b.block_id for b in committed], [blk.block_id])
        self.assertEqual(buf.prefix_len, 8)
        self.assertEqual(buf.blocks[0].start, 8)
        self.assertEqual(buf.blocks[0].status, BlockStatus.DUMMY)


class TestBlockBufferEarlyAdmission(unittest.TestCase):
    def test_buf1_clover_early_admits_b1_behind_in_flight_to_cache(self):
        buf = DllmBlockBuffer.from_prompt(
            block_size=32,
            buffer_size=1,
            prompt_len=64,
            add_block_threshold=0.5,
            max_to_cache_shadow_slots=1,
        )
        b0 = buf.activate_next()
        self.assertEqual((b0.block_id, b0.start, b0.end), (2, 64, 96))
        buf.update_block(b0.block_id, progress=1.0, commit_ready=True)
        buf.prepare_to_cache()
        self.assertEqual([b.status for b in buf.blocks], [BlockStatus.TO_CACHE])

        # Once b0 (TO_CACHE) launches into L0, admit b1 immediately behind it!
        b1 = buf.admit_early_behind_to_cache(max_active=1)
        self.assertIsNotNone(b1)
        self.assertEqual((b1.block_id, b1.start, b1.end), (3, 96, 128))
        self.assertEqual(
            [b.status for b in buf.blocks],
            [BlockStatus.TO_CACHE, BlockStatus.ACTIVE],
        )
        # Cannot admit a second shadow block while max_active=1
        self.assertIsNone(buf.admit_early_behind_to_cache(max_active=1))

        # Retiring b0 shrinks cleanly back to [b1(ACTIVE)] of length 1 (no extra DUMMY!)
        retired = buf.commit_written_to_cache({b0.block_id})
        self.assertEqual([b.block_id for b in retired], [2])
        self.assertEqual(len(buf.blocks), 1)
        self.assertEqual(buf.blocks[0].block_id, 3)
        self.assertEqual(buf.blocks[0].status, BlockStatus.ACTIVE)

    def test_buf2_dmax_early_admits_b2_and_respects_max_block_end(self):
        buf = DllmBlockBuffer.from_prompt(
            block_size=32,
            buffer_size=2,
            prompt_len=64,
            add_block_threshold=0.10,
            token_stability_threshold=0.0,
            max_to_cache_shadow_slots=1,
        )
        b0 = buf.activate_next()
        buf.update_block(b0.block_id, progress=0.5)
        b1 = buf.try_activate_next()
        self.assertIsNotNone(b1)
        buf.update_block(b0.block_id, progress=1.0, commit_ready=True)
        buf.prepare_to_cache()
        buf.update_block(b1.block_id, progress=0.25)

        # Cap prevents admitting past max_block_end
        self.assertIsNone(
            buf.admit_early_behind_to_cache(max_active=2, max_block_end=128)
        )
        # Sufficient cap admits b2 into shadow slot 2 -> [b0(TC), b1(ACT), b2(ACT)]
        b2 = buf.admit_early_behind_to_cache(max_active=2, max_block_end=160)
        self.assertIsNotNone(b2)
        self.assertEqual((b2.block_id, b2.start, b2.end), (4, 128, 160))
        self.assertEqual(len(buf.blocks), 3)

        # Retiring b0 shrinks cleanly back to [b1(ACT), b2(ACT)] of length 2
        retired = buf.commit_written_to_cache({b0.block_id})
        self.assertEqual([b.block_id for b in retired], [2])
        self.assertEqual([b.block_id for b in buf.blocks], [3, 4])
        self.assertEqual([b.status for b in buf.blocks], [BlockStatus.ACTIVE, BlockStatus.ACTIVE])

    def test_clover_exact_prompt_prefill_unaligned_and_early_admit(self):
        # Official Clover prefills exact [0, prompt_len) even when prompt_len < 32
        # or unaligned; every block starts at prompt_len + k*32 with editable_start=0.
        for plen in (2, 25, 47, 1785):
            buf = DllmBlockBuffer.from_prompt(
                block_size=32,
                buffer_size=1,
                prompt_len=plen,
                add_block_threshold=0.5,
                max_to_cache_shadow_slots=1,
                exact_prompt_prefill=True,
            )
            self.assertEqual(buf.prefix_len, plen)
            b0 = buf.activate_next()
            self.assertEqual((b0.start, b0.end, b0.editable_start), (plen, plen + 32, 0))
            buf.update_block(b0.block_id, progress=1.0, commit_ready=True)
            buf.prepare_to_cache()
            b1 = buf.admit_early_behind_to_cache(max_active=1)
            self.assertIsNotNone(b1)
            self.assertEqual((b1.start, b1.end, b1.editable_start), (plen + 32, plen + 64, 0))
            retired = buf.commit_written_to_cache({b0.block_id})
            self.assertEqual([b.start for b in retired], [plen])
            self.assertEqual(buf.prefix_len, plen + 32)
            self.assertEqual(len(buf.blocks), 1)
            self.assertEqual(buf.blocks[0].status, BlockStatus.ACTIVE)

    def test_logits_processor_skips_lm_head_on_dllm_pure_prefill(self):
        from types import SimpleNamespace
        from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardMode,
        )

        lp = object.__new__(LogitsProcessor)
        lp.return_full_logits = True

        def _boom(*args, **kwargs):
            raise AssertionError("lm_head should not be called during pure prefill")

        lp._get_logits = _boom
        meta = LogitsMetadata(
            forward_mode=ForwardMode.DLLM_EXTEND,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            dllm_is_pure_prefill=True,
        )
        out = lp._get_dllm_logits(None, None, meta)
        self.assertIsNone(out.full_logits)
        self.assertIsNone(out.next_token_logits)


if __name__ == "__main__":
    unittest.main()
