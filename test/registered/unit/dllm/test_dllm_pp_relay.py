# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dLLM PP>1 micro-batch scheduling and 1-tensor output relay packing."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.dllm.mixin.scheduler import DllmManager


class TestDllmPPRelay(unittest.TestCase):
    def test_dllm_manager_excludes_in_flight_rids(self):
        mgr = DllmManager(dllm_config=None, abort=lambda r: None)
        r0 = SimpleNamespace(
            rid="r0",
            is_dllm_prefill=lambda: False,
            dllm_block=None,
        )
        r1 = SimpleNamespace(
            rid="r1",
            is_dllm_prefill=lambda: False,
            dllm_block=None,
        )
        r2 = SimpleNamespace(
            rid="r2",
            is_dllm_prefill=lambda: True,
            dllm_block=None,
        )
        mgr.waiting_queue = [r0, r1, r2]
        self.assertEqual([r.rid for r in mgr.get_decode_requests()], ["r0", "r1"])
        self.assertEqual([r.rid for r in mgr.get_prefill_requests()], ["r2"])

        mgr.in_flight_rids.add("r0")
        mgr.in_flight_rids.add("r2")
        self.assertEqual([r.rid for r in mgr.get_decode_requests()], ["r1"])
        self.assertEqual([r.rid for r in mgr.get_prefill_requests()], [])

        mgr.in_flight_rids.discard("r0")
        self.assertEqual([r.rid for r in mgr.get_decode_requests()], ["r0", "r1"])

    def test_pp_block_buffer_1tensor_pack_unpack_roundtrip(self):
        """Verify 1-tensor int64 packing preserves tokens, finished, post_edit, active."""
        block_size = 4
        next_token_ids = [
            [10, 11, 12, 13, 20, 21, 22, 23],  # req 0: 2 slots
            [30, 31, 32, 33],  # req 1: 1 slot
        ]
        states = [
            {
                "finished": torch.tensor([True, False], dtype=torch.bool),
                "finished_cpu": [True, False],
                "post_edit_steps": torch.tensor([3, 0], dtype=torch.int32),
                "active_mask": torch.tensor([True, True], dtype=torch.bool),
            },
            {
                "finished": torch.tensor([False], dtype=torch.bool),
                "finished_cpu": [False],
                "post_edit_steps": torch.tensor([2], dtype=torch.int32),
                "active_mask": torch.tensor([False], dtype=torch.bool),
            },
        ]

        # Pack (mirrors scheduler_pp_mixin._pp_prepare_tensor_dict)
        bs = len(states)
        slot_counts = [int(st["finished"].numel()) for st in states]
        flat_toks = [tok for req_toks in next_token_ids for tok in req_toks]
        packed_flags = []
        for st in states:
            for f_v, p_v, a_v in zip(
                st["finished_cpu"],
                st["post_edit_steps"].tolist(),
                st["active_mask"].tolist(),
            ):
                packed_flags.append(
                    ((1 if a_v else 0) << 17)
                    | ((1 if f_v else 0) << 16)
                    | (int(p_v) & 0xFFFF)
                )
        payload = torch.tensor(
            [bs] + slot_counts + flat_toks + packed_flags, dtype=torch.int64
        )

        # Unpack (mirrors scheduler_pp_mixin._pp_prep_batch_result)
        raw = payload.tolist()
        u_bs = int(raw[0])
        u_slots = [int(x) for x in raw[1 : 1 + u_bs]]
        total_slots = sum(u_slots)
        t_start = 1 + u_bs
        t_end = t_start + total_slots * block_size
        u_toks = raw[t_start:t_end]
        u_flags = raw[t_end : t_end + total_slots]
        u_fin = [bool((f >> 16) & 1) for f in u_flags]
        u_pe = [int(f & 0xFFFF) for f in u_flags]
        u_act = [bool((f >> 17) & 1) for f in u_flags]

        self.assertEqual(u_bs, 2)
        self.assertEqual(u_slots, [2, 1])
        self.assertEqual(u_toks[:8], next_token_ids[0])
        self.assertEqual(u_toks[8:12], next_token_ids[1])
        self.assertEqual(u_fin, [True, False, False])
        self.assertEqual(u_pe, [3, 0, 2])
        self.assertEqual(u_act, [True, True, False])


if __name__ == "__main__":
    unittest.main()
