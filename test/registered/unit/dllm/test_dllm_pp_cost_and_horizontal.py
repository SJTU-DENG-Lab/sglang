# SPDX-License-Identifier: Apache-2.0
"""Unit tests for OnlineCostAwareScheduler and HorizontalBlockPPPlanner / TransientFrontierRing."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.dllm.horizontal_pp_planner import (
    BlockUnit,
    HorizontalBlockPPPlanner,
    TransientFrontierRing,
)
from sglang.srt.dllm.pp_cost_scheduler import (
    OnlineCostAwareScheduler,
    ScheduleRegime,
)


class TestOnlineCostAwareScheduler(unittest.TestCase):
    def test_decode_only_stays_in_cuda_graph(self):
        sched = OnlineCostAwareScheduler(
            pp_size=4,
            block_size=32,
            graph_block_buckets=(1, 2, 4, 8, 16),
            target_step_ms=15.0,
        )
        d = sched.plan(
            waiting_prefill_blocks=0,
            runnable_decode_blocks=6,
            busy_pp_stages=4,
        )
        self.assertEqual(d.regime, ScheduleRegime.DECODE_ONLY)
        self.assertTrue(d.use_cuda_graph)
        self.assertEqual(d.prefill_blocks, 0)
        self.assertEqual(d.decode_blocks, 6)
        self.assertEqual(d.target_graph_blocks, 8)

    def test_idle_pipeline_runs_chunked_prefill(self):
        sched = OnlineCostAwareScheduler(
            pp_size=4,
            block_size=32,
            target_step_ms=15.0,
            max_prefill_blocks=16,
        )
        d = sched.plan(
            waiting_prefill_blocks=12,
            runnable_decode_blocks=0,
            busy_pp_stages=0,
        )
        self.assertEqual(d.regime, ScheduleRegime.IDLE_CHUNKED_PREFILL)
        self.assertGreaterEqual(d.prefill_blocks, 4)
        self.assertEqual(d.decode_blocks, 0)

    def test_saturated_decode_piggybacks_prefill_inside_graph_bucket(self):
        sched = OnlineCostAwareScheduler(
            pp_size=4,
            block_size=32,
            graph_block_buckets=(1, 2, 4, 8, 16),
            target_step_ms=15.0,
        )
        # 4 decode blocks active across 4 busy PP stages, 2 prefill blocks arrive ->
        # fits inside the M=8 CUDA Graph bucket without stalling decode!
        d = sched.plan(
            waiting_prefill_blocks=2,
            runnable_decode_blocks=4,
            busy_pp_stages=4,
        )
        self.assertEqual(d.regime, ScheduleRegime.PIGGYBACK_GRAPH)
        self.assertTrue(d.use_cuda_graph)
        self.assertEqual(d.decode_blocks, 4)
        self.assertEqual(d.prefill_blocks, 2)
        self.assertEqual(d.target_graph_blocks, 8)

    def test_online_ewma_observation_updates_cost_model(self):
        sched = OnlineCostAwareScheduler(
            pp_size=4,
            init_alpha_ms=2.0,
            init_beta_prefill_ms=0.5,
            init_beta_decode_ms=0.5,
            ewma_alpha=0.5,
        )
        before = sched.predict_ms(4, 2)
        for _ in range(15):
            sched.observe(prefill_blocks=4, decode_blocks=2, observed_ms=18.0)
        after = sched.predict_ms(4, 2)
        self.assertGreater(after, before)
        self.assertLess(abs(after - 18.0), 1.5)
        self.assertEqual(sched.num_observations, 15)


class TestHorizontalBlockPPPlanner(unittest.TestCase):
    def test_multi_req_zero_dummy_wave_packing(self):
        """Mirrors r0: [b0s3, b1s1, b2s0], r1: [b0s3, b1s1], r2: [b0s0]."""
        planner = HorizontalBlockPPPlanner(pp_size=4, max_blocks_per_wave=4)
        req_blocks = {
            "r0": [
                BlockUnit("r0", block_id=0, slot_idx=0, denoise_step=3),
                BlockUnit("r0", block_id=1, slot_idx=1, denoise_step=1),
                BlockUnit("r0", block_id=2, slot_idx=2, denoise_step=0),
            ],
            "r1": [
                BlockUnit("r1", block_id=0, slot_idx=0, denoise_step=3),
                BlockUnit("r1", block_id=1, slot_idx=1, denoise_step=1),
            ],
            "r2": [
                BlockUnit("r2", block_id=0, slot_idx=0, denoise_step=0),
            ],
        }
        waves = planner.plan_waves(req_blocks)
        # Depth 0 packs r0/r1/r2 front blocks; rebalancing splits to saturate all 4 PP stages!
        self.assertEqual(len(waves), 4)
        self.assertEqual(planner.pipeline_bubble_ratio(waves, pp_size=4), 0.0)
        total_units = sum(w.num_blocks for w in waves)
        self.assertEqual(total_units, 6)  # exact 6 real blocks, 0 dummy blocks!

    def test_single_req_4_blocks_saturates_4_pp_stages(self):
        """Even at bs=1, R=4 active blocks fill all 4 PP stages with 0% bubble."""
        planner = HorizontalBlockPPPlanner(pp_size=4, max_blocks_per_wave=4)
        req_blocks = {
            "r0": [
                BlockUnit("r0", block_id=i, slot_idx=i, denoise_step=3 - i)
                for i in range(4)
            ]
        }
        waves = planner.plan_waves(req_blocks)
        self.assertEqual(len(waves), 4)
        self.assertEqual(planner.pipeline_bubble_ratio(waves, pp_size=4), 0.0)
        self.assertEqual([w.units[0].block_id for w in waves], [0, 1, 2, 3])

        # Exclude in-flight (r0, block 0): remaining 3 blocks still launch cleanly!
        waves_inflight = planner.plan_waves(req_blocks, in_flight_units={("r0", 0)})
        self.assertEqual(len(waves_inflight), 3)
        self.assertEqual(
            [w.units[0].block_id for w in waves_inflight], [1, 2, 3]
        )

    def test_transient_frontier_ring_lifecycle(self):
        ring = TransientFrontierRing(num_local_gdn_layers=15, ring_depth=4)
        s0 = torch.ones((4, 8))
        c0 = torch.full((4, 3), 2.0)
        ring.put(req_pool_idx=7, layer_local_idx=0, block_id=10, ssm_state=s0, conv_state=c0)
        ring.put(req_pool_idx=7, layer_local_idx=0, block_id=11, ssm_state=s0 * 3, conv_state=c0 * 3)
        self.assertEqual(len(ring), 2)

        got_s, got_c = ring.get(req_pool_idx=7, layer_local_idx=0, block_id=10)
        self.assertTrue(torch.equal(got_s, s0))
        self.assertTrue(torch.equal(got_c, c0))

        # Retire committed block 10 -> block 11 survives locally!
        removed = ring.retire_up_to(req_pool_idx=7, committed_block_id=10)
        self.assertEqual(removed, 1)
        self.assertEqual(ring.get(req_pool_idx=7, layer_local_idx=0, block_id=10), (None, None))
        got_s11, _ = ring.get(req_pool_idx=7, layer_local_idx=0, block_id=11)
        self.assertTrue(torch.equal(got_s11, s0 * 3))

        ring.clear_request(7)
        self.assertEqual(len(ring), 0)

    def test_horizontal_pp_graph_bucket_alignment(self):
        from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin

        buckets = (1, 2, 4, 8, 12, 16, 24, 32, 64)
        align = SchedulerDllmMixin._align_wave_to_cg_bucket

        # bs=64 steady state: 35 blocks would overflow into bucket 64 (+83% pad) -> snap down to 32 (0% pad)
        self.assertEqual(
            align(target=35, avail=44, total_live=140, pp_size=4, max_wave=64, buckets=buckets),
            32,
        )
        # Mid drain: T=36, target=9 with avail=12 -> snap UP to 12 (0% pad), leaving 24 for 8,8,8
        self.assertEqual(
            align(target=9, avail=12, total_live=36, pp_size=4, max_wave=64, buckets=buckets),
            12,
        )
        # Same T=36, target=9 with avail=9 (< 12) -> snap DOWN to 8 (0% pad)
        self.assertEqual(
            align(target=9, avail=9, total_live=36, pp_size=4, max_wave=64, buckets=buckets),
            8,
        )
        # Final tail: T=3 <= b_hi=4 -> do NOT snap down (finish cleanly in 1 wave)
        self.assertEqual(
            align(target=3, avail=3, total_live=3, pp_size=4, max_wave=64, buckets=buckets),
            3,
        )
        # bs=1: target=1 -> exact bucket 1
        self.assertEqual(
            align(target=1, avail=1, total_live=4, pp_size=4, max_wave=64, buckets=buckets),
            1,
        )

    def test_coalesced_to_cache_wave_batching_policy(self):
        """Verify hybrid-SSM TO_CACHE commits coalesce into full waves with bounded defer."""
        from types import SimpleNamespace
        from sglang.srt.dllm.block_buffer import BlockStatus, DllmBlockBuffer
        from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
        from sglang.srt.dllm.mixin.req import DllmReqPhase

        class _MockReq:
            def __init__(self, rid: str, buf):
                self.rid = rid
                self.prefix_len = 64
                self.output_ids = []
                self.sampling_params = SimpleNamespace(max_new_tokens=512)
                self.dllm_phase = DllmReqPhase.STAGING_DECODE
                self.dllm_block_buffer = buf
                self.dllm_horiz_draining = False
                self.dllm_horiz_last_sched_tick = 0

            def finished(self):
                return False

            def is_dllm_prefill(self):
                return False

            def dllm_buffer_runnable_slots(self):
                return 1

        def _make_req(rid: str, to_cache: bool):
            buf = DllmBlockBuffer.from_prompt(
                block_size=32, buffer_size=1, prompt_len=64, exact_prompt_prefill=True
            )
            b0 = buf.activate_next()
            if to_cache:
                buf.update_block(b0.block_id, progress=1.0, commit_ready=True)
                buf.prepare_to_cache()
            return _MockReq(rid, buf)

        # Build a minimal mock Scheduler carrying only what _plan_horizontal_pp_decode_reqs reads
        reqs = [_make_req(f"r{i}", to_cache=(i == 0)) for i in range(16)]
        mock_sched = SimpleNamespace(
            dllm_config=SimpleNamespace(
                block_size=32,
                block_buffer_size=1,
                max_running_requests=64,
                algorithm_config={},
            ),
            dllm_manager=SimpleNamespace(
                in_flight_units=set(),
                paused_rids=set(),
                waiting_queue=reqs,
            ),
            model_config=SimpleNamespace(is_hybrid_ssm=True, hf_config=None),
            is_hybrid_ssm=True,
            _dllm_horiz_saved_prefixes={},
            _dllm_cached_cg_buckets=(1, 2, 4, 8, 12, 16),
            _get_dllm_cg_buckets=lambda: (1, 2, 4, 8, 12, 16),
            _align_wave_to_cg_bucket=SchedulerDllmMixin._align_wave_to_cg_bucket,
        )
        # Monkeypatch get_parallel().pp_size = 4 inside scheduler module
        import sglang.srt.dllm.mixin.scheduler as sched_mod

        orig_get_par = sched_mod.get_parallel
        sched_mod.get_parallel = lambda: SimpleNamespace(pp_size=4)
        try:
            # Tick 1..4: only 1 TO_CACHE out of 16 reqs (wave_cap=4) -> defers TO_CACHE
            # and dispatches homogeneous pure-ACTIVE Full CG waves of 4 reqs!
            for tick in range(4):
                sel = SchedulerDllmMixin._plan_horizontal_pp_decode_reqs(mock_sched, reqs)
                self.assertEqual(len(sel), 4)
                self.assertTrue(
                    all(r.rid != "r0" for r in sel),
                    f"tick {tick} should keep wave pure-ACTIVE while deferring single TO_CACHE",
                )
            # Tick 5 (defer_ticks == pp_size == 4): starvation bound triggers -> flushes TO_CACHE!
            sel_flush = SchedulerDllmMixin._plan_horizontal_pp_decode_reqs(mock_sched, reqs)
            self.assertEqual([r.rid for r in sel_flush], ["r0"])
            self.assertEqual(mock_sched._dllm_tc_defer_ticks, 0)
            # bs=1: single request in TO_CACHE with zero act_cands -> flushes immediately (0 defer)!
            one_tc = [_make_req("solo", to_cache=True)]
            mock_sched.dllm_manager.waiting_queue = one_tc
            sel_solo = SchedulerDllmMixin._plan_horizontal_pp_decode_reqs(mock_sched, one_tc)
            self.assertEqual([r.rid for r in sel_solo], ["solo"])
        finally:
            sched_mod.get_parallel = orig_get_par


if __name__ == "__main__":
    unittest.main()
