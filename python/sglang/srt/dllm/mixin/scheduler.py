from __future__ import annotations

import logging
import time
from array import array
from functools import partial
from typing import TYPE_CHECKING, Callable, List, Optional, Set

from sglang.srt.dllm.admission import DllmAdmission, block_quota
from sglang.srt.dllm.chunk_policy import PrefillChunkPolicy, allocate_block_chunks
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.pp_cost_scheduler import OnlineCostAwareScheduler, ScheduleRegime
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_victim
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import (
    stream_then_release,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult


class SchedulerDllmMixin:
    def init_diffusion_llm(self: Scheduler):
        self.dllm_config = (
            DllmConfig.from_server_args(self.server_args)
            if get_exec().dllm.dllm_algorithm is not None
            else None
        )
        if (
            self.dllm_config is not None
            and self.dllm_config.algorithm == "NemotronFastDiffuser"
            and self.max_req_input_len < 2
        ):
            raise ValueError(
                f"NemotronFastDiffuser block_size ({self.dllm_config.block_size}) "
                f"leaves no prompt headroom "
                f"(max_req_len={self.max_req_len}, "
                f"max_req_input_len={self.max_req_input_len})"
            )
        self.dllm_manager = DllmManager(
            dllm_config=self.dllm_config,
            abort=self._abort_dllm_req,
        )
        self._dllm_prefill_chunk_policy: Optional[PrefillChunkPolicy] = None
        self._dllm_cost_scheduler: Optional[OnlineCostAwareScheduler] = None
        self._dllm_last_step_start_s: Optional[float] = None
        self._dllm_last_step_ms: Optional[float] = None
        self._dllm_horiz_tick: int = 0
        self._dllm_prefill_burst_blocks: int = 0
        if self.dllm_config is not None and self.dllm_config.is_pp_scheduler:
            algo_cfg = self.dllm_config.algorithm_config
            self._dllm_prefill_chunk_policy = PrefillChunkPolicy(
                min_blocks=int(algo_cfg.get("pp_prefill_min_blocks", 1)),
                max_blocks=int(algo_cfg.get("pp_prefill_max_blocks", 16)),
                initial_blocks=int(algo_cfg.get("pp_prefill_initial_blocks", 4)),
            )
            self._dllm_cost_scheduler = OnlineCostAwareScheduler(
                pp_size=max(1, int(getattr(self.server_args, "pp_size", 1) or 1)),
                block_size=self.dllm_config.block_size,
                graph_block_buckets=(1, 2, 4, 8, 12, 16, 24, 32, 64),
                target_step_ms=float(algo_cfg.get("pp_target_step_ms", 25.0)),
                min_prefill_blocks=int(algo_cfg.get("pp_prefill_min_blocks", 1)),
                max_prefill_blocks=int(algo_cfg.get("pp_prefill_max_blocks", 16)),
            )

    def _abort_dllm_req(self: Scheduler, req: Req) -> None:
        req.dllm_block = None
        self.dllm_manager.paused_rids.discard(req.rid)
        self.dllm_manager.in_flight_rids.discard(req.rid)
        self.dllm_manager.clear_in_flight_units(req.rid)
        if req.is_dllm_block_buffer() and req.kv.holds_kv:
            committed = (
                req.dllm_block_buffer.prefix_len
                if req.dllm_block_buffer is not None
                else req.prefix_len
            )
            self._free_dllm_buffer_scratch_kv(req, committed_end=committed)
        self.request_retirer.abort(req)
        logger.debug(f"Abort dLLM queued request. {req.rid=}")

    def validate_dllm_request(self: Scheduler, req: Req) -> Optional[str]:
        if self.dllm_config is None:
            return None
        return self.dllm_config.validate_request(req)

    def get_new_batch_dllm(
        self: Scheduler, running_batch: ScheduleBatch, staged: List[Req]
    ) -> Optional[ScheduleBatch]:
        """Generate a new batch for DLLM (Diffusion LLM) scheduling."""
        if self.enable_priority_preemption or running_batch.is_empty():
            running_batch.batch_is_full = False

        # Early exit if batch is full or no requests available
        if self._should_skip_prefill(running_batch=running_batch):
            return None

        running_bs = len(running_batch.reqs)
        self._ack_waiting_health_checks()
        self.waiting_queue.reorder(
            self.schedule_planner.calc_priority(self.waiting_queue)
        )

        # Create prefill adder with resource constraints
        adder = self._create_dllm_prefill_adder(running_bs, running_batch=running_batch)

        # The last round's requests start their next block.
        for req in staged:
            req.init_next_round_input()
        self._fetch_waiting_reqs()

        # Process batches
        self._dllm_horiz_saved_prefixes: dict[Req, int] = {}
        try:
            forward_mode = self._process_dllm_batches(
                adder, running_batch=running_batch
            )

            can_run_list = adder.can_run_list
            if not can_run_list:
                return None

            # Record metrics and update state
            set_time_batch(can_run_list, "set_forward_entry_time")
            self._update_state_for_batch(adder)

            # Create and prepare batch
            new_batch = self._create_dllm_batch(
                can_run_list, forward_mode, adder=adder, running_batch=running_batch
            )
            return new_batch
        finally:
            for req, orig_prefix in self._dllm_horiz_saved_prefixes.items():
                req.prefix_len = orig_prefix
                req.dllm_horiz_block_id = None
            self._dllm_horiz_saved_prefixes.clear()

    def process_batch_result_dllm(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        dllm_mgr = getattr(self, "dllm_manager", None)
        if dllm_mgr is not None:
            fastpp_prefill = bool(
                getattr(self.dllm_config, "fastpp_prefill_enabled", False)
            )
            if getattr(batch, "dllm_is_pure_prefill", False):
                if not fastpp_prefill:
                    for req in batch.reqs:
                        dllm_mgr.in_flight_rids.discard(req.rid)
            else:
                prefill_mask = getattr(batch, "dllm_prefill_row_mask", None)
                for idx, req in enumerate(batch.reqs):
                    if fastpp_prefill and prefill_mask is not None and prefill_mask[idx]:
                        continue
                    dllm_mgr.in_flight_rids.discard(req.rid)
        if result.copy_done is not None:
            result.copy_done.synchronize()

        if getattr(batch, "dllm_is_pure_prefill", False):
            last_start = getattr(self, "_dllm_last_step_start_s", None)
            if last_start is not None:
                self._dllm_last_step_ms = (time.perf_counter() - last_start) * 1000.0
                cost_sched = getattr(self, "_dllm_cost_scheduler", None)
                if cost_sched is not None and get_parallel().pp_size == 1 and get_parallel().tp_size == 1:
                    blk = self.dllm_config.block_size
                    p_blks = sum(int(x) // blk for x in (batch.extend_lens or ()))
                    cost_sched.observe(
                        prefill_blocks=p_blks,
                        decode_blocks=0,
                        observed_ms=self._dllm_last_step_ms,
                    )
            for req in batch.reqs:
                if getattr(req, "dllm_block_buffer", None) is None:
                    req.dllm_incomplete_ids = array("q")
                    req.dllm_algo_state = None
            self.metrics_reporter.report_prefill_stats(
                batch=batch,
                prefill_stats=batch.prefill_stats,
                can_run_cuda_graph=result.can_run_cuda_graph,
                dp_cooperation_info=batch.dp_cooperation_info,
            )
            return

        if getattr(self.dllm_config, "block_buffer_enabled", False):
            self._process_batch_result_dllm_block_buffer(batch, result)
            return

        if (
            self.dllm_config.requires_separate_context_encoding
            and not batch.forward_mode.is_dllm_extend()
        ):
            # A causal context pass can seed the following denoising block.
            if result.dllm_algo_state is not None:
                for req, state in zip(batch.reqs, result.dllm_algo_state):
                    req.dllm_algo_state = state
            self.metrics_reporter.report_prefill_stats(
                batch=batch,
                prefill_stats=batch.prefill_stats,
                can_run_cuda_graph=result.can_run_cuda_graph,
                dp_cooperation_info=batch.dp_cooperation_info,
            )
            return

        fdfo_mode = self.dllm_config.first_done_first_out_mode
        blocks = result.dllm_blocks
        assert (
            not fdfo_mode
            or blocks is not None
            or result.accept_length_per_req_cpu is not None
        ), "FDFO dLLM result is missing accept lengths."

        # Unfinished FDFO blocks retain their KV until commit.
        if fdfo_mode or result.next_token_ids:
            block_size = self.dllm_config.block_size
            algo_states = result.dllm_algo_state
            rows = result.next_token_ids
            canvas = (
                blocks is not None
                and self.dllm_config.requires_separate_context_encoding
            )
            if blocks is not None:
                if not canvas:
                    rows = rows.tolist()
                block_done = result.dllm_block_done.tolist()

            self.token_to_kv_pool_allocator.free_group_begin()
            release_ops: List[Callable[[], None]] = []
            stream_reqs = batch.reqs if blocks is None else []
            for idx in range(batch.batch_size()):
                req = batch.reqs[idx]

                if not fdfo_mode:
                    next_token_ids = result.next_token_ids[idx].tolist()
                    new_tokens = len(next_token_ids)
                    if new_tokens == 0:
                        continue

                    req.full_untruncated_fill_ids[
                        req.extend_end - new_tokens : req.extend_end
                    ] = array("q", next_token_ids)
                    self.metrics_reporter.num_generated_tokens += new_tokens

                    req.output_ids.extend(next_token_ids)
                    self.batch_result_processor._maybe_update_reasoning_tokens(
                        req, next_token_ids
                    )
                    req.update_finish_state(new_accepted_len=new_tokens)
                    self._finish_dllm_request_if_needed(req, release_ops)
                    continue

                if canvas and not block_done[idx]:
                    # A pending canvas lives on its block. Its argmax IDs are
                    # only valid for commit, never as the next noisy input.
                    continue
                next_token_ids = rows[idx].tolist() if canvas else rows[idx]
                assert len(next_token_ids) == block_size

                if blocks is not None:
                    if not blocks[idx].consume(req, next_token_ids, block_done[idx]):
                        continue
                    stream_reqs.append(req)
                elif result.accept_length_per_req_cpu[idx] == 0:
                    # Unresolved: keep partial state and KV for the next FDFO round.
                    req.dllm_incomplete_ids = array("q", next_token_ids)
                    req.dllm_algo_state = (
                        algo_states[idx] if algo_states is not None else None
                    )
                    continue

                next_token_ids = req.commit_dllm_block(next_token_ids)
                if not next_token_ids:
                    continue

                self.metrics_reporter.num_generated_tokens += len(next_token_ids)
                req.output_ids.extend(next_token_ids)
                self.batch_result_processor._maybe_update_reasoning_tokens(
                    req, next_token_ids
                )
                req.update_finish_state(new_accepted_len=len(next_token_ids))
                self._finish_dllm_request_if_needed(req, release_ops)

            if stream_reqs:
                stream_then_release(
                    stream=lambda: self.output_streamer.stream_output(
                        stream_reqs, batch.return_logprob
                    ),
                    reqs=stream_reqs,
                    release_ops=release_ops,
                )
            self.token_to_kv_pool_allocator.free_group_end()
        last_start = getattr(self, "_dllm_last_step_start_s", None)
        if last_start is not None:
            self._dllm_last_step_ms = (time.perf_counter() - last_start) * 1000.0
            cost_sched = getattr(self, "_dllm_cost_scheduler", None)
            if cost_sched is not None and get_parallel().pp_size == 1 and get_parallel().tp_size == 1:
                blk = self.dllm_config.block_size
                d_blks = sum(int(x) // blk for x in (batch.extend_lens or ()))
                cost_sched.observe(
                    prefill_blocks=0,
                    decode_blocks=d_blks,
                    observed_ms=self._dllm_last_step_ms,
                )

        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=result.can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def _finish_dllm_request_if_needed(
        self: Scheduler, req: Req, release_ops: List[Callable[[], None]]
    ) -> None:
        if (
            not req.finished()
            and req.seqlen + self.dllm_config.block_size > self.model_config.context_len
        ):
            req.finish_outside_step(
                FINISH_LENGTH(
                    length=len(req.output_ids),
                    ignored_stop_position=req.ignored_stop_token_len,
                )
            )

        if req.finished():
            release_ops.append(
                partial(
                    self.request_retirer.release,
                    req,
                    checkpoint=not self.dllm_config.requires_separate_context_encoding,
                )
            )
            req.time_stats.set_completion_time()

    def _stash_dllm_context(self: Scheduler, req: Req) -> None:
        context_len = req.dllm_block_offset
        block_size = self.dllm_config.block_size
        assert req.extend_end == context_len + block_size
        assert req.kv is not None and req.kv.req_pool_idx is not None

        allocated_len = req.kv.kv_allocated_len
        page_size = self.token_to_kv_pool_allocator.page_size
        free_start = -(-context_len // page_size) * page_size
        if free_start < allocated_len:
            slots = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, free_start:allocated_len
            ]
            self.token_to_kv_pool_allocator.free_segment(slots, start_pos=free_start)

        req.kv.set_row_len(context_len)
        assert req.kv.max_evicted_seqlen <= context_len
        req.extend_end = context_len
        self.stash_chunked_request(req)

    def _free_dllm_buffer_scratch_kv(
        self: Scheduler, req: Req, *, committed_end: int
    ) -> None:
        """Free uncommitted Block Buffer scratch KV slots beyond committed_end."""
        if not req.kv.holds_kv or req.kv.req_pool_idx is None:
            return
        allocated_len = req.kv.kv_allocated_len
        page_size = self.token_to_kv_pool_allocator.page_size
        free_start = -(-committed_end // page_size) * page_size
        if free_start < allocated_len:
            slots = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, free_start:allocated_len
            ]
            self.token_to_kv_pool_allocator.free_segment(slots, start_pos=free_start)
        req.kv.set_row_len(committed_end)
        req.extend_end = committed_end

    @staticmethod
    def _shift_dllm_buffer_algo_state(state: Optional[dict], num_committed: int):
        if state is None or num_committed <= 0:
            return state
        import torch

        fin = state["finished"]
        steps = state["post_edit_steps"]
        total = fin.numel()
        if num_committed >= total:
            return None
        pad = num_committed
        return {
            "finished": torch.cat(
                [fin[num_committed:], torch.zeros(pad, dtype=fin.dtype, device=fin.device)]
            ),
            "post_edit_steps": torch.cat(
                [
                    steps[num_committed:],
                    torch.zeros(pad, dtype=steps.dtype, device=steps.device),
                ]
            ),
        }

    def _process_batch_result_dllm_block_buffer(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        if getattr(batch, "dllm_horiz_blocks", None) is not None:
            self._process_batch_result_dllm_horizontal_pp(batch, result)
            return
        block_size = self.dllm_config.block_size
        mask_id = self.dllm_config.mask_id
        algo_cfg = self.dllm_config.algorithm_config
        max_active = int(
            algo_cfg.get("max_active_blocks", self.dllm_config.block_buffer_size)
        )
        algo_states = result.dllm_algo_state or [None] * batch.batch_size()

        self.token_to_kv_pool_allocator.free_group_begin()
        release_ops: List[Callable[[], None]] = []
        stream_reqs: List[Req] = []

        prefill_mask = getattr(batch, "dllm_prefill_row_mask", None)
        for idx, req in enumerate(batch.reqs):
            if prefill_mask is not None and prefill_mask[idx]:
                if getattr(req, "dllm_block_buffer", None) is None:
                    req.dllm_incomplete_ids = array("q")
                    req.dllm_algo_state = None
                continue
            buf = req.dllm_block_buffer
            assert buf is not None, f"Block buffer missing for request {req.rid}"
            sched_slots = req.dllm_buffer_scheduled_slots or buf.buffer_size
            to_cache_before = req.dllm_buffer_written_to_cache or set()
            req.dllm_buffer_written_to_cache = None
            req.dllm_buffer_scheduled_slots = None

            updated_flat = result.next_token_ids[idx]
            state = algo_states[idx]
            finished_cpu = state["finished_cpu"] if state is not None else [False] * sched_slots

            # Update ACTIVE slots in-place inside full_untruncated_fill_ids.
            for slot_idx in range(sched_slots):
                block = buf.blocks[slot_idx]
                if not block.is_active:
                    continue
                slot_tokens = updated_flat[
                    slot_idx * block_size : (slot_idx + 1) * block_size
                ]
                req.full_untruncated_fill_ids[block.start : block.end] = array(
                    "q", slot_tokens
                )
                done = bool(finished_cpu[slot_idx])
                editable = slot_tokens[block.editable_start :]
                remaining_masks = sum(1 for tok in editable if tok == mask_id)
                progress = 1.0 if done else (1.0 - remaining_masks / block_size)
                buf.update_block(
                    block.block_id,
                    progress=progress,
                    commit_ready=done,
                )

            # Phase 1: mark newly completed front ACTIVE blocks as TO_CACHE.
            buf.prepare_to_cache()

            # Phase 2: retire leading TO_CACHE blocks whose final KV was written
            # during THIS forward pass.
            committed_blocks = buf.commit_written_to_cache(to_cache_before)
            if committed_blocks:
                emitted_any = False
                for blk in committed_blocks:
                    block_tokens = list(
                        req.full_untruncated_fill_ids[blk.start : blk.end]
                    )
                    if blk.end > req.seqlen:
                        cut = max(0, req.seqlen - blk.start)
                        new_tokens = block_tokens[cut:]
                        if new_tokens:
                            self.metrics_reporter.num_generated_tokens += len(
                                new_tokens
                            )
                            req.output_ids.extend(new_tokens)
                            self.batch_result_processor._maybe_update_reasoning_tokens(
                                req, new_tokens
                            )
                            req.update_finish_state(new_accepted_len=len(new_tokens))
                            emitted_any = True
                    if req.finished():
                        break
                if emitted_any:
                    stream_reqs.append(req)
                req.dllm_algo_state = self._shift_dllm_buffer_algo_state(
                    state, len(committed_blocks)
                )
                if req.output_ids:
                    if req.dllm_algo_state is None:
                        import torch

                        req.dllm_algo_state = {
                            "finished": torch.zeros(0, dtype=torch.bool),
                            "post_edit_steps": torch.zeros(0, dtype=torch.int32),
                        }
                    req.dllm_algo_state["committed_token_ids"] = list(req.output_ids)
                req.dllm_buffer_pending_checkpoint_end = buf.prefix_len
                req._sync_buffer_fill_ids()
            else:
                if state is not None and req.output_ids:
                    state["committed_token_ids"] = list(req.output_ids)
                req.dllm_algo_state = state

            # Check context length / completion before activating new slots.
            if (
                not req.finished()
                and buf.prefix_len + block_size > self.model_config.context_len
            ):
                req.finish_outside_step(
                    FINISH_LENGTH(
                        length=len(req.output_ids),
                        ignored_stop_position=req.ignored_stop_token_len,
                    )
                )

            if req.finished():
                self._free_dllm_buffer_scratch_kv(req, committed_end=buf.prefix_len)
                req.dllm_buffer_pending_checkpoint_end = None
                req.dllm_algo_state = None
                release_ops.append(
                    partial(
                        self.request_retirer.release,
                        req,
                        checkpoint=buf.prefix_len > 0,
                    )
                )
                req.time_stats.set_completion_time()
                if req not in stream_reqs:
                    stream_reqs.append(req)
            else:
                # For hybrid linear-attention models (e.g. Clover BD-GDN), a
                # non-block-aligned prompt tail sits inside slot 0 (editable_start > 0)
                # before its recurrent state is committed to the clean GDN/Conv pool.
                # Wait for that prompt stub block to commit before speculatively
                # activating trailing slots so GDN layers see the complete prompt.
                from sglang.srt.mem_cache.kv_cache_builder import uses_ssm_state

                has_uncommitted_prompt_stub = bool(
                    (
                        getattr(self, "is_hybrid_ssm", False)
                        or getattr(self.model_config, "is_hybrid_ssm", False)
                        or uses_ssm_state(self.model_config)
                    )
                    and buf.blocks
                    and buf.blocks[0].editable_start > 0
                )
                if has_uncommitted_prompt_stub:
                    # Wait for slot 0's TO_CACHE commit to write the full prompt
                    # tail into clean GDN/Conv state before activating slot 1.
                    if buf.num_active == 0 and not buf.to_cache_block_indices:
                        buf.activate_next()
                elif buf.num_active == 0:
                    buf.activate_next()
                elif buf.num_active < max_active and buf.should_activate_next():
                    buf.activate_next()

        if stream_reqs:
            stream_then_release(
                stream=lambda: self.output_streamer.stream_output(
                    stream_reqs, batch.return_logprob
                ),
                reqs=stream_reqs,
                release_ops=release_ops,
            )
        self.token_to_kv_pool_allocator.free_group_end()
        last_start = getattr(self, "_dllm_last_step_start_s", None)
        if last_start is not None:
            self._dllm_last_step_ms = (time.perf_counter() - last_start) * 1000.0
            cost_sched = getattr(self, "_dllm_cost_scheduler", None)
            if cost_sched is not None and get_parallel().pp_size == 1 and get_parallel().tp_size == 1:
                blk = self.dllm_config.block_size
                d_blks = sum(int(x) // blk for x in (batch.extend_lens or ()))
                cost_sched.observe(
                    prefill_blocks=0,
                    decode_blocks=d_blks,
                    observed_ms=self._dllm_last_step_ms,
                )

        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=result.can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def _process_batch_result_dllm_horizontal_pp(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        """Process one 1-block-per-row Horizontal Block-Granular Async PP wave."""
        block_size = self.dllm_config.block_size
        mask_id = self.dllm_config.mask_id
        algo_cfg = self.dllm_config.algorithm_config
        max_active = int(
            algo_cfg.get("max_active_blocks", self.dllm_config.block_buffer_size)
        )
        algo_states = result.dllm_algo_state or [None] * batch.batch_size()
        horiz_blocks = batch.dllm_horiz_blocks

        self.token_to_kv_pool_allocator.free_group_begin()
        release_ops: List[Callable[[], None]] = []
        stream_reqs: List[Req] = []

        for idx, (req, hb) in enumerate(zip(batch.reqs, horiz_blocks)):
            block_id, _edit_start, was_to_cache, was_active, _slot_idx = hb
            if block_id == -1:
                # Piggybacked prefill row inside a mixed (k, d) Horizontal PP wave.
                if getattr(req, "dllm_block_buffer", None) is None:
                    req.dllm_incomplete_ids = array("q")
                    req.dllm_algo_state = None
                continue
            self.dllm_manager.in_flight_units.discard((req.rid, block_id))
            buf = req.dllm_block_buffer
            assert buf is not None, f"Block buffer missing for request {req.rid}"

            if req.finished():
                # Trailing in-flight block from an already-finished request:
                # free scratch KV and retire only once the final unit drains.
                if (
                    getattr(req, "dllm_horiz_draining", False)
                    and not self.dllm_manager.has_in_flight_units(req.rid)
                ):
                    req.dllm_horiz_draining = False
                    self._free_dllm_buffer_scratch_kv(req, committed_end=buf.prefix_len)
                    req.dllm_buffer_pending_checkpoint_end = None
                    req.dllm_algo_state = None
                    req.dllm_horiz_algo_states.clear()
                    req.dllm_horiz_written_to_cache.clear()
                    release_ops.append(
                        partial(
                            self.request_retirer.release,
                            req,
                            checkpoint=buf.prefix_len > 0,
                        )
                    )
                continue

            updated_flat = result.next_token_ids[idx]
            state = algo_states[idx]
            finished_cpu = (
                state["finished_cpu"] if state is not None else [False]
            )

            block = next((b for b in buf.blocks if b.block_id == block_id), None)
            if block is not None and was_active and block.is_active:
                slot_tokens = updated_flat[:block_size]
                req.full_untruncated_fill_ids[block.start : block.end] = array(
                    "q", slot_tokens
                )
                done = bool(finished_cpu[0])
                editable = slot_tokens[block.editable_start :]
                remaining_masks = sum(1 for tok in editable if tok == mask_id)
                progress = 1.0 if done else (1.0 - remaining_masks / block_size)
                buf.update_block(
                    block_id,
                    progress=progress,
                    commit_ready=done,
                )
                if state is not None:
                    req.dllm_horiz_algo_states[block_id] = state

            # Phase 1: mark newly completed leading ACTIVE blocks as TO_CACHE.
            buf.prepare_to_cache()

            # Phase 2: record completed TO_CACHE write and retire leading committed blocks.
            if was_to_cache:
                req.dllm_horiz_written_to_cache.add(block_id)
            committed_blocks = buf.commit_written_to_cache(
                req.dllm_horiz_written_to_cache
            )
            if committed_blocks:
                emitted_any = False
                for blk in committed_blocks:
                    req.dllm_horiz_written_to_cache.discard(blk.block_id)
                    req.dllm_horiz_algo_states.pop(blk.block_id, None)
                    block_tokens = list(
                        req.full_untruncated_fill_ids[blk.start : blk.end]
                    )
                    if blk.end > req.seqlen:
                        cut = max(0, req.seqlen - blk.start)
                        new_tokens = block_tokens[cut:]
                        if new_tokens:
                            self.metrics_reporter.num_generated_tokens += len(
                                new_tokens
                            )
                            req.output_ids.extend(new_tokens)
                            self.batch_result_processor._maybe_update_reasoning_tokens(
                                req, new_tokens
                            )
                            req.update_finish_state(new_accepted_len=len(new_tokens))
                            emitted_any = True
                    if req.finished():
                        break
                if emitted_any:
                    stream_reqs.append(req)
                req.dllm_buffer_pending_checkpoint_end = buf.prefix_len
                req._sync_buffer_fill_ids()

            if (
                not req.finished()
                and buf.prefix_len + block_size > self.model_config.context_len
            ):
                req.finish_outside_step(
                    FINISH_LENGTH(
                        length=len(req.output_ids),
                        ignored_stop_position=req.ignored_stop_token_len,
                    )
                )

            if req.finished():
                req.dllm_buffer_pending_checkpoint_end = None
                req.time_stats.set_completion_time()
                if req not in stream_reqs:
                    stream_reqs.append(req)
                if self.dllm_manager.has_in_flight_units(req.rid):
                    # Defer KV pool release until remaining in-flight blocks drain.
                    req.dllm_horiz_draining = True
                else:
                    self._free_dllm_buffer_scratch_kv(req, committed_end=buf.prefix_len)
                    req.dllm_algo_state = None
                    req.dllm_horiz_algo_states.clear()
                    req.dllm_horiz_written_to_cache.clear()
                    release_ops.append(
                        partial(
                            self.request_retirer.release,
                            req,
                            checkpoint=buf.prefix_len > 0,
                        )
                    )
            else:
                from sglang.srt.mem_cache.kv_cache_builder import uses_ssm_state

                has_uncommitted_prompt_stub = bool(
                    (
                        getattr(self, "is_hybrid_ssm", False)
                        or getattr(self.model_config, "is_hybrid_ssm", False)
                        or uses_ssm_state(self.model_config)
                    )
                    and buf.blocks
                    and buf.blocks[0].editable_start > 0
                )
                if has_uncommitted_prompt_stub:
                    if buf.num_active == 0 and not buf.to_cache_block_indices:
                        buf.activate_next()
                        req._sync_buffer_fill_ids()
                elif buf.num_active == 0:
                    buf.activate_next()
                    req._sync_buffer_fill_ids()
                elif buf.num_active < max_active and buf.should_activate_next():
                    buf.activate_next()
                    req._sync_buffer_fill_ids()
                if (
                    getattr(self.dllm_config, "early_admit_on_to_cache_enabled", False)
                    and buf.to_cache_block_indices
                    and any(
                        (req.rid, buf.blocks[ti].block_id)
                        in self.dllm_manager.in_flight_units
                        for ti in buf.to_cache_block_indices
                    )
                ):
                    self._try_early_admit_behind_to_cache(req)

        if stream_reqs or release_ops:
            stream_then_release(
                stream=lambda: (
                    self.output_streamer.stream_output(
                        stream_reqs, batch.return_logprob
                    )
                    if stream_reqs
                    else None
                ),
                reqs=stream_reqs,
                release_ops=release_ops,
            )
        self.token_to_kv_pool_allocator.free_group_end()

        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=result.can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def finish_dllm_forward(self: Scheduler, req: Req) -> None:
        """Commit or discard KV after one scheduler-visible dLLM forward."""
        is_buf = getattr(req, "is_dllm_block_buffer", None)
        if is_buf is not None and is_buf() and req.dllm_block_buffer is not None:
            req.dllm_block = None
            if req.dllm_buffer_pending_checkpoint_end is not None:
                ckpt_end = req.dllm_buffer_pending_checkpoint_end
                req.dllm_buffer_pending_checkpoint_end = None
                req.extend_end = ckpt_end
                self.stash_chunked_request(req)
            return

        fdfo_mode = self.dllm_config.first_done_first_out_mode
        if fdfo_mode and req.dllm_incomplete_ids:
            return
        req.dllm_block = None

        if req.is_dllm_prefill():
            if getattr(req, "dllm_pipelined_prefill_end", 0) > 0:
                # Pipelined FastPP prefill already advanced req.prefix_len on
                # launch; never regress it with an earlier chunk's extend_end.
                return
            self.stash_chunked_request(req)
        elif self.dllm_config.requires_separate_context_encoding:
            self._stash_dllm_context(req)
        else:
            # The row stays with the request between blocks: a later abort
            # releases its KV and tree lock through it.
            self.stash_chunked_request(req)

    def _fetch_waiting_reqs(self: Scheduler):
        # Calculate how many requests can be added to DLLM manager
        max_dllm_capacity = self.dllm_config.max_running_requests - len(
            self.dllm_manager.waiting_queue
        )
        num_requests_to_add = min(max_dllm_capacity, len(self.waiting_queue))

        if num_requests_to_add > 0:
            self.dllm_manager.add_waiting_reqs(self.waiting_queue[:num_requests_to_add])

    def _should_skip_prefill(self: Scheduler, running_batch: ScheduleBatch) -> bool:
        """Check if DLLM prefill should be skipped."""
        # A session match can supply its own row even if the table is full.
        return self.dllm_manager.is_empty() and (
            running_batch.batch_is_full or not self.waiting_queue
        )

    def _create_dllm_prefill_adder(
        self: Scheduler, running_bs: int, running_batch: ScheduleBatch
    ) -> PrefillAdder:
        """Create a prefill adder configured for DLLM scheduling."""
        mixed_tokens = running_bs if self.is_mixed_chunk else 0
        return PrefillAdder(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            self.chunked_prefill_size,
            mixed_tokens,
            self.priority_scheduling_preemption_threshold,
            prefill_max_requests=get_schedule().prefill_max_requests,
            block_tokens=block_quota(
                self.dllm_config, input_tokens=self.max_prefill_tokens - mixed_tokens
            ),
        )

    def _process_dllm_batches(
        self: Scheduler, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> ForwardMode:
        """Process prefill or decode batches for DLLM."""
        admission = DllmAdmission(self.dllm_config, adder)
        prefill_reqs = self.dllm_manager.get_prefill_requests()
        if prefill_reqs:
            saved_block_tokens = adder.rem_block_tokens
            is_pp_sched = getattr(self.dllm_config, "is_pp_scheduler", False)
            fastpp_prefill = getattr(self.dllm_config, "fastpp_prefill_enabled", False)
            mixed_piggy = getattr(self.dllm_config, "mixed_piggyback_enabled", False)
            horiz_pp = getattr(self.dllm_config, "horizontal_pp_enabled", False)
            cost_sched = getattr(self, "_dllm_cost_scheduler", None)
            blk = self.dllm_config.block_size
            pp_size = max(1, get_parallel().pp_size)

            decode_reqs = (
                self.dllm_manager.get_decode_requests() if mixed_piggy else []
            )
            if (
                mixed_piggy
                and decode_reqs
                and cost_sched is not None
                and adder.rem_block_tokens is not None
            ):
                # Shortest-Remaining-Prefill-First (SRPF) prevents short arrivals
                # (1-2 blocks) from HoL-blocking behind 1k+ long-context prefills.
                prefill_reqs = sorted(
                    prefill_reqs,
                    key=lambda r: max(1, ((r.seqlen // blk) * blk - r.prefix_len) // blk),
                )
                head_rem_blocks = max(
                    1,
                    ((prefill_reqs[0].seqlen // blk) * blk - prefill_reqs[0].prefix_len)
                    // blk,
                )
                waiting_blocks = sum(
                    max(1, ((req.seqlen // blk) * blk - req.prefix_len) // blk)
                    for req in prefill_reqs
                )
                ready_decode_staging = [
                    r
                    for r in decode_reqs
                    if r.dllm_phase == DllmReqPhase.STAGING_DECODE
                    and r.dllm_block_buffer is not None
                    and not r.finished()
                    and not getattr(r, "dllm_horiz_draining", False)
                ]
                runnable_decode = (
                    len(ready_decode_staging)
                    if horiz_pp
                    else sum(
                        r.dllm_buffer_runnable_slots() for r in ready_decode_staging
                    )
                )
                busy_stages = min(
                    pp_size,
                    len(self.dllm_manager.in_flight_units)
                    + len(self.dllm_manager.in_flight_rids),
                )
                decision = cost_sched.plan(
                    waiting_prefill_blocks=waiting_blocks,
                    runnable_decode_blocks=runnable_decode,
                    busy_pp_stages=busy_stages,
                    allow_piggyback=True,
                )
                short_prefill_cap = int(
                    self.dllm_config.algorithm_config.get(
                        "pp_graph_piggyback_max_blocks", 4
                    )
                )
                if (
                    horiz_pp
                    and decision.regime == ScheduleRegime.PIGGYBACK_GRAPH
                    and decision.prefill_blocks > 0
                    and ready_decode_staging
                    and head_rem_blocks <= short_prefill_cap
                ):
                    # Graph-locked mixed (k, d) piggybacking for short prefills:
                    # admit 1 block (B tokens) per short prefill req + d horizontal
                    # decode rows so EVERY row has width B and stays inside Full CG.
                    short_prefills = [
                        r
                        for r in prefill_reqs
                        if max(1, ((r.seqlen // blk) * blk - r.prefix_len) // blk)
                        <= short_prefill_cap
                        and (
                            not getattr(self.dllm_config, "exact_prompt_prefill", False)
                            or (r.seqlen - r.prefix_len) >= blk
                        )
                    ]
                    k_reqs = min(len(short_prefills), decision.prefill_blocks)
                    saved_full = running_batch.batch_is_full
                    admitted_p = 0
                    for p_req in short_prefills[:k_reqs]:
                        adder.rem_block_tokens = blk
                        running_batch.batch_is_full = False
                        before_n = len(adder.can_run_list)
                        self._process_batch_by_phase(
                            admission,
                            [p_req],
                            DllmReqPhase.STAGING_PREFILL,
                            DllmReqPhase.INCOMING_PREFILL,
                            running_batch=running_batch,
                        )
                        if len(adder.can_run_list) > before_n:
                            admitted_p += 1
                    running_batch.batch_is_full = saved_full
                    adder.rem_block_tokens = max(
                        0, saved_block_tokens - admitted_p * blk
                    )
                    if decision.decode_blocks > 0 and adder.rem_block_tokens >= blk:
                        planned_dec = self._plan_horizontal_pp_decode_reqs(
                            ready_decode_staging
                        )[: decision.decode_blocks]
                        if planned_dec:
                            admission.add_staged_reqs(planned_dec)
                    if adder.can_run_list:
                        return ForwardMode.DLLM_EXTEND
                    adder.rem_block_tokens = saved_block_tokens
                elif decision.prefill_blocks > 0:
                    # Long-context FastPP multi-block prefill + piggybacked decode:
                    # avoid choking 1k+ prompts through 1-block straws while still
                    # advancing active decode blocks on the exact same forward pass.
                    k_blocks = decision.prefill_blocks
                    if fastpp_prefill and head_rem_blocks > short_prefill_cap:
                        k_blocks = min(
                            cost_sched.max_prefill_blocks,
                            max(
                                8,
                                (int(waiting_blocks * 1.25) + pp_size - 1) // pp_size,
                            ),
                        )
                    elif (
                        fastpp_prefill
                        and decision.regime == ScheduleRegime.IDLE_CHUNKED_PREFILL
                    ):
                        k_blocks = min(
                            cost_sched.max_prefill_blocks,
                            max(
                                k_blocks,
                                (int(waiting_blocks * 1.25) + pp_size - 1) // pp_size,
                            ),
                        )
                    adder.rem_block_tokens = min(saved_block_tokens, k_blocks * blk)
                    saved_full = running_batch.batch_is_full
                    self._process_batch_by_phase(
                        admission,
                        prefill_reqs,
                        DllmReqPhase.STAGING_PREFILL,
                        DllmReqPhase.INCOMING_PREFILL,
                        running_batch=running_batch,
                    )
                    used_p_tokens = sum(
                        max(0, r.extend_end - r.prefix_len) for r in adder.can_run_list
                    )
                    running_batch.batch_is_full = saved_full
                    adder.rem_block_tokens = max(0, saved_block_tokens - used_p_tokens)
                    exact_prefill = getattr(
                        self.dllm_config, "exact_prompt_prefill", False
                    )
                    prefill_aligned = (not exact_prefill) or all(
                        (r.extend_end - r.prefix_len) % blk == 0
                        for r in adder.can_run_list
                    )
                    if (
                        prefill_aligned
                        and decision.decode_blocks > 0
                        and ready_decode_staging
                        and adder.rem_block_tokens >= blk
                    ):
                        if horiz_pp:
                            planned_dec = self._plan_horizontal_pp_decode_reqs(
                                ready_decode_staging
                            )[: decision.decode_blocks]
                        else:
                            planned_dec = self._plan_pp_decode_reqs(
                                ready_decode_staging
                            )[
                                : max(
                                    1,
                                    decision.decode_blocks
                                    // max(1, self.dllm_config.block_buffer_size),
                                )
                            ]
                        if planned_dec:
                            admission.add_staged_reqs(planned_dec)
                    if adder.can_run_list:
                        return ForwardMode.DLLM_EXTEND
                    adder.rem_block_tokens = saved_block_tokens

            if (
                is_pp_sched
                and getattr(self, "_dllm_prefill_chunk_policy", None) is not None
                and adder.rem_block_tokens is not None
            ):
                waiting_blocks = sum(
                    max(1, ((req.seqlen // blk) * blk - req.prefix_len) // blk)
                    for req in prefill_reqs
                )
                target_ms = float(
                    self.dllm_config.algorithm_config.get("pp_target_step_ms", 25.0)
                )
                if pp_size > 1 and fastpp_prefill:
                    # FastPP chunked prefill across pp_size pipeline stages:
                    # - For single/few long-context requests (< pp_size reqs), use
                    #   tapered intra-request chunks (~1.25 * waiting / pp_size) so
                    #   one long prompt fills all PP stages back-to-back.
                    # - For multi-request bursts (>= pp_size reqs, e.g. bs=64), latch
                    #   a balanced wave stride ceil(waiting / pp_size) across the burst
                    #   to avoid Zeno geometric decay (16,12,9,7,...,1,1,1,1).
                    max_p = int(
                        self.dllm_config.algorithm_config.get("pp_prefill_max_blocks", 16)
                    )
                    if len(prefill_reqs) >= pp_size:
                        burst_cap = max(max_p, 24)
                        want_stride = min(
                            burst_cap,
                            max(4, (waiting_blocks + pp_size - 1) // pp_size),
                        )
                        # Monotonically latch the peak wave stride as async HTTP/ZMQ
                        # arrivals land in waiting_queue so an early partial tick
                        # never locks the whole 64-req burst to tiny 4-block chunks.
                        self._dllm_prefill_burst_blocks = max(
                            getattr(self, "_dllm_prefill_burst_blocks", 0),
                            want_stride,
                        )
                        prefill_blocks = min(
                            waiting_blocks, self._dllm_prefill_burst_blocks
                        )
                    else:
                        self._dllm_prefill_burst_blocks = 0
                        tapered = (int(waiting_blocks * 1.25) + pp_size - 1) // pp_size
                        prefill_blocks = min(
                            waiting_blocks, max(4, min(max_p, tapered))
                        )
                elif get_parallel().pp_size > 1 or get_parallel().tp_size > 1:
                    # Deterministic cross-rank chunk budget under PP>1 or TP>1
                    # (never read rank-local wall-clock timing into schedule decisions).
                    fixed_blocks = int(
                        self.dllm_config.algorithm_config.get(
                            "pp_prefill_chunk_blocks",
                            max(4, self.dllm_config.block_buffer_size),
                        )
                    )
                    prefill_blocks = min(waiting_blocks, max(1, fixed_blocks))
                else:
                    prefill_blocks = self._dllm_prefill_chunk_policy.select(
                        waiting_blocks=waiting_blocks,
                        last_step_ms=self._dllm_last_step_ms,
                        target_step_ms=target_ms,
                    )
                if prefill_blocks > 0:
                    adder.rem_block_tokens = min(
                        adder.rem_block_tokens, prefill_blocks * blk
                    )
            self._process_batch_by_phase(
                admission,
                prefill_reqs,
                DllmReqPhase.STAGING_PREFILL,
                DllmReqPhase.INCOMING_PREFILL,
                running_batch=running_batch,
            )
            if adder.can_run_list:
                if self.dllm_config.requires_separate_context_encoding:
                    return ForwardMode.EXTEND
                return ForwardMode.DLLM_EXTEND
            adder.rem_block_tokens = saved_block_tokens

            # A blocked prefill may need KV held by a decode, even between
            # denoising blocks. A retained canvas can also run with no free KV.
            holders = [
                req
                for req in self.dllm_manager.get_decode_requests()
                if req.dllm_phase == DllmReqPhase.STAGING_DECODE and req.kv.holds_kv
            ]
            admission.add_staged_reqs(holders)
        else:
            self._dllm_prefill_burst_blocks = 0
            decode_reqs = self.dllm_manager.get_decode_requests()
            if getattr(self.dllm_config, "horizontal_pp_enabled", False):
                decode_reqs = self._plan_horizontal_pp_decode_reqs(decode_reqs)
            elif getattr(self.dllm_config, "is_pp_scheduler", False):
                decode_reqs = self._plan_pp_decode_reqs(decode_reqs)
            self._process_batch_by_phase(
                admission,
                decode_reqs,
                DllmReqPhase.STAGING_DECODE,
                DllmReqPhase.INCOMING_DECODE,
                running_batch=running_batch,
            )
        if (
            not adder.can_run_list
            and running_batch.is_empty()
            and admission.blocked_on_kv
            and not adder.memory_budget.block_release_pending()
        ):
            self._retract_stalled_dllm_request()
        return ForwardMode.DLLM_EXTEND

    def _plan_pp_decode_reqs(self: Scheduler, decode_reqs: List[Req]) -> List[Req]:
        """Assign per-request runnable block chunks in PP mode (zero dummy slots)."""
        cfg = self.dllm_config
        algo_cfg = cfg.algorithm_config
        default_budget = cfg.max_running_requests * cfg.block_buffer_size
        block_budget = int(algo_cfg.get("pp_block_budget", default_budget))
        max_blocks_per_req = int(
            algo_cfg.get("pp_max_blocks_per_req", cfg.block_buffer_size)
        )
        runnable: dict[str, int] = {}
        staged_by_rid: dict[str, Req] = {}
        incoming: List[Req] = []
        for req in decode_reqs:
            if req.rid in self.dllm_manager.paused_rids:
                continue
            if req.dllm_phase == DllmReqPhase.STAGING_DECODE:
                staged_by_rid[req.rid] = req
                runnable[req.rid] = req.dllm_buffer_runnable_slots()
            else:
                incoming.append(req)
        if not runnable:
            return incoming
        allocation = allocate_block_chunks(
            runnable,
            block_budget=block_budget,
            max_blocks_per_request=max_blocks_per_req,
        )
        selected: List[Req] = []
        for rid, alloc_blocks in allocation.items():
            if alloc_blocks > 0:
                req = staged_by_rid[rid]
                req.dllm_buffer_scheduled_slots = alloc_blocks
                selected.append(req)
        selected.extend(incoming)
        return selected

    def _get_dllm_cg_buckets(self: Scheduler) -> tuple[int, ...]:
        """Return sorted captured decode CUDA Graph batch-size buckets (empty if CG disabled)."""
        cached = getattr(self, "_dllm_cached_cg_buckets", None)
        if cached is not None:
            return cached
        sa = getattr(self, "server_args", None)
        if sa is not None and getattr(sa, "disable_cuda_graph", False):
            self._dllm_cached_cg_buckets = ()
            return ()
        cg_cfg = None
        try:
            cg_cfg = get_exec().graph.cuda_graph_config
        except Exception:
            cg_cfg = getattr(sa, "cuda_graph_config", None) if sa is not None else None
        if cg_cfg is not None:
            dec_cfg = getattr(cg_cfg, "decode", None)
            if dec_cfg is not None:
                backend = getattr(dec_cfg, "backend", None)
                if backend is not None and str(backend).upper().endswith("DISABLED"):
                    self._dllm_cached_cg_buckets = ()
                    return ()
                bs_list = getattr(dec_cfg, "bs", None)
                if bs_list:
                    buckets = tuple(
                        sorted(set(int(b) for b in bs_list if int(b) > 0))
                    )
                    self._dllm_cached_cg_buckets = buckets
                    logger.info(
                        "dLLM Horizontal PP Graph-Bucket-Aligned buckets=%s",
                        list(buckets),
                    )
                    return buckets
        self._dllm_cached_cg_buckets = ()
        return ()

    @staticmethod
    def _align_wave_to_cg_bucket(
        *,
        target: int,
        avail: int,
        total_live: int,
        pp_size: int,
        max_wave: int,
        buckets: tuple[int, ...],
    ) -> int:
        """Align horizontal wave width to captured CUDA Graph buckets with zero overflow waste.

        Avoids dispatching awkward slightly-over-bucket waves (e.g. 33..47 blocks
        padded to bucket 64 = +83% wasted compute) when queued blocks exist:
        1. Snap UP to ``b_hi`` if ready candidates fill it without starving other stages.
        2. Else snap DOWN to ``b_lo`` whenever padding waste exceeds 10% and the
           remaining queue still exceeds ``b_hi`` (leftover blocks coalesce on Tick+1).
        """
        if not buckets or target <= 0:
            return target
        b_lo = 0
        b_hi = 0
        for b in buckets:
            if b <= target:
                b_lo = b
            if b >= target:
                b_hi = b
                break
        if b_hi == 0 or target == b_lo:
            return target
        # 1. Try clean snap-UP to b_hi (0% padding, fewer waves, higher GEMM utilization).
        if (
            avail >= b_hi
            and b_hi <= max_wave
            and (b_hi - target) <= max(4, target // 2)
            and (total_live - b_hi) >= (pp_size - 1) * max(1, b_lo // 2)
        ):
            return b_hi
        # 2. Else snap-DOWN to b_lo to prevent massive bucket-overflow padding waste
        #    (only when total_live > b_hi so final draining tail finishes in 1 wave).
        pad_frac = (b_hi - target) / float(b_hi)
        if b_lo >= 1 and pad_frac > 0.10 and total_live > b_hi:
            return b_lo
        return target

    def _try_early_admit_behind_to_cache(self: Scheduler, req: Req) -> bool:
        """Bubble-aware & prefix-safe Early Admission behind an in-flight TO_CACHE block.

        - When ``buf.num_active == 0`` (e.g. ``BufSz=1`` Clover/LLaDA2): always admit
          ``b_next`` immediately behind the in-flight ``TO_CACHE`` block (100% clean
          prefix at every stage, zero stale conditioning, eliminates 4-stage bubble).
        - When ``buf.num_active > 0`` (``BufSz >= 2``): only admit a shadow block when
          (1) the PP pipeline actually has bubbles to fill (``total_live < pp_size``),
          (2) the preceding active block has already populated contiguous KV
              (``req.kv.kv_allocated_len >= last_act.end``), and
          (3) the preceding active block has high confidence progress (``>= 0.5``),
              preventing low-confidence speculative waste and wave-bucket jitter at
              saturated concurrency (``bs >= pp_size``).
        """
        if req.finished() or getattr(req, "dllm_horiz_draining", False):
            return False
        buf = getattr(req, "dllm_block_buffer", None)
        if buf is None or buf.max_to_cache_shadow_slots <= 0:
            return False
        blk = self.dllm_config.block_size
        algo_cfg = self.dllm_config.algorithm_config
        max_active = int(
            algo_cfg.get("max_active_blocks", self.dllm_config.block_buffer_size)
        )
        if buf.num_active > 0:
            pp_size = max(1, get_parallel().pp_size)
            paused = self.dllm_manager.paused_rids
            total_live = sum(
                r.dllm_buffer_runnable_slots()
                for r in self.dllm_manager.waiting_queue
                if r.rid not in paused
                and not r.is_dllm_prefill()
                and not r.finished()
                and not getattr(r, "dllm_horiz_draining", False)
                and r.dllm_block_buffer is not None
            )
            if total_live >= pp_size:
                return False
            active_blks = [b for b in buf.blocks if b.is_active]
            last_act = active_blks[-1]
            min_shadow_progress = float(
                algo_cfg.get(
                    "early_admit_shadow_progress",
                    max(0.5, buf.add_block_threshold),
                )
            )
            if last_act.progress < min_shadow_progress:
                return False
            if getattr(req, "kv", None) is not None and req.kv.holds_kv:
                if req.kv.kv_allocated_len < last_act.end:
                    return False
        exact_prefill = getattr(self.dllm_config, "exact_prompt_prefill", False)
        ctx_end = (
            self.model_config.context_len
            if exact_prefill
            else (self.model_config.context_len // blk) * blk
        )
        sp = getattr(req, "sampling_params", None)
        max_new = getattr(sp, "max_new_tokens", None) if sp is not None else None
        if max_new is not None and int(max_new) > 0:
            # Never admit speculative blocks completely past max_new_tokens.
            if exact_prefill:
                sp_end = req.seqlen + ((int(max_new) + blk - 1) // blk) * blk
            else:
                sp_end = ((req.seqlen + int(max_new) + blk - 1) // blk) * blk
            max_block_end = min(ctx_end, sp_end)
        else:
            max_block_end = ctx_end
        admitted = buf.admit_early_behind_to_cache(
            max_active=max_active, max_block_end=max_block_end
        )
        if admitted is not None:
            req._sync_buffer_fill_ids()
            return True
        return False

    def _plan_horizontal_pp_decode_reqs(
        self: Scheduler, decode_reqs: List[Req]
    ) -> List[Req]:
        """Select 1 runnable block per ready request for Horizontal Block-PP.

        Uses Graph-Bucket-Aligned wave packing (zero overflow padding without
        extra CUDA Graph buckets) and Longest-Remaining-First + Frontier-First +
        Fair LRU priority to eliminate straggler tails across concurrent batches.
        """
        pp_size = max(1, get_parallel().pp_size)
        blk_sz = self.dllm_config.block_size
        in_flight_units = self.dllm_manager.in_flight_units
        paused = self.dllm_manager.paused_rids

        total_live_blocks = sum(
            r.dllm_buffer_runnable_slots()
            for r in self.dllm_manager.waiting_queue
            if r.rid not in paused
            and not r.is_dllm_prefill()
            and not r.finished()
            and not getattr(r, "dllm_horiz_draining", False)
            and r.dllm_block_buffer is not None
        )
        max_wave = int(
            self.dllm_config.algorithm_config.get(
                "pp_max_blocks_per_wave",
                max(self.dllm_config.max_running_requests, pp_size * 16),
            )
        )
        raw_wave_cap = min(
            max_wave, max(1, (total_live_blocks + pp_size - 1) // pp_size)
        )

        candidates: List[tuple[int, int, int, int, Req, object]] = []
        incoming: List[Req] = []
        for order_idx, req in enumerate(decode_reqs):
            if req.rid in paused or req.finished() or getattr(req, "dllm_horiz_draining", False):
                continue
            if req.dllm_phase == DllmReqPhase.STAGING_DECODE and req.dllm_block_buffer is not None:
                buf = req.dllm_block_buffer
                runnable = [
                    (slot_idx, b)
                    for slot_idx, b in enumerate(buf.blocks)
                    if b.is_to_cache or b.is_active
                ]
                if not runnable:
                    continue
                # Pure Frontier-First: always pick the earliest runnable block
                # NOT currently in flight in the PP pipeline.
                # - At bs=1, while b0 is in stages L0..L3, Ticks 1..3 naturally
                #   pipeline b1, b2, b3 (100% zero-bubble intra-request PP).
                # - At bs=16..64, once b0 returns from L3, it runs immediately
                #   instead of skipping to stale b2/b3 speculative blocks.
                picked = None
                for slot_idx, b in runnable:
                    if (req.rid, b.block_id) not in in_flight_units:
                        picked = (slot_idx, b)
                        break
                if picked is not None:
                    sp = getattr(req, "sampling_params", None)
                    max_new = int(getattr(sp, "max_new_tokens", 128) or 128)
                    in_prog_toks = int(
                        sum(
                            b.progress
                            for b in buf.blocks
                            if b.is_active or b.is_to_cache
                        )
                        * blk_sz
                    )
                    rem_toks = max(0, max_new - len(req.output_ids) - in_prog_toks)
                    # Quantize remaining work into 8-token tiers so lagging/slower
                    # prompts catch up continuously while equal-tier requests stay
                    # strictly fair via LRU last_tick.
                    rem_tier = rem_toks // 8
                    last_tick = getattr(req, "dllm_horiz_last_sched_tick", 0)
                    # Frontier-first (slot_idx) ensures speculative trailing blocks
                    # (b1..b3) of new arrivals NEVER preempt frontier b0 of ongoing
                    # decode requests; within each depth, LPT (-rem_tier) pulls
                    # lagging/slower prompts forward and LRU last_tick keeps fairness.
                    candidates.append(
                        (picked[0], -rem_tier, last_tick, order_idx, req, picked[1])
                    )
            else:
                incoming.append(req)

        avail = min(len(candidates), max_wave)
        target = min(avail, raw_wave_cap)
        wave_cap = self._align_wave_to_cg_bucket(
            target=target,
            avail=avail,
            total_live=total_live_blocks,
            pp_size=pp_size,
            max_wave=max_wave,
            buckets=self._get_dllm_cg_buckets(),
        )

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        from sglang.srt.mem_cache.kv_cache_builder import uses_ssm_state

        is_hybrid_ssm = bool(
            getattr(self, "is_hybrid_ssm", False)
            or getattr(self.model_config, "is_hybrid_ssm", False)
            or uses_ssm_state(self.model_config)
        )
        if is_hybrid_ssm and candidates:
            # Keep Clover Horizontal PP waves homogeneous between causal TO_CACHE
            # commits (eager) and pure-ACTIVE zero-write preview (Full CUDA Graph).
            # Coalesce TO_CACHE commits up to a full wave (with bounded max-defer
            # = pp_size ticks so no request starves) to avoid dispatching tiny bs=1
            # eager commit waves at high concurrency (bs=16..32).
            tc_cands = [c for c in candidates if c[5].is_to_cache]
            act_cands = [c for c in candidates if not c[5].is_to_cache]
            if tc_cands:
                tc_target = min(max_wave, max(1, wave_cap))
                defer_ticks = getattr(self, "_dllm_tc_defer_ticks", 0)
                max_defer = max(1, pp_size)
                should_flush_tc = (
                    not act_cands
                    or len(tc_cands) >= tc_target
                    or len(act_cands) < max(1, wave_cap // 2)
                    or defer_ticks >= max_defer
                )
                if should_flush_tc:
                    self._dllm_tc_defer_ticks = 0
                    candidates = tc_cands
                    wave_cap = min(len(candidates), max_wave)
                else:
                    self._dllm_tc_defer_ticks = defer_ticks + 1
                    candidates = act_cands
                    avail_act = min(len(candidates), max_wave)
                    target_act = min(avail_act, raw_wave_cap)
                    wave_cap = self._align_wave_to_cg_bucket(
                        target=target_act,
                        avail=avail_act,
                        total_live=total_live_blocks,
                        pp_size=pp_size,
                        max_wave=max_wave,
                        buckets=self._get_dllm_cg_buckets(),
                    )
            else:
                self._dllm_tc_defer_ticks = 0
        self._dllm_horiz_tick = getattr(self, "_dllm_horiz_tick", 0) + 1
        cur_tick = self._dllm_horiz_tick
        zero_write_active = bool(
            is_hybrid_ssm and self.dllm_config.block_buffer_size == 1
        )
        selected: List[Req] = []
        for _neg_rem, _slot_idx, _lt, _order_idx, req, blk in candidates[:wave_cap]:
            self._dllm_horiz_saved_prefixes[req] = req.prefix_len
            req.dllm_horiz_block_id = blk.block_id
            req.dllm_horiz_last_sched_tick = cur_tick
            req.dllm_horiz_zero_write_active = zero_write_active
            req.prefix_len = blk.start
            req.dllm_buffer_scheduled_slots = 1
            selected.append(req)
        selected.extend(incoming)
        return selected

    def _retract_stalled_dllm_request(self: Scheduler) -> None:
        """Free one row only when no outstanding work can make progress."""
        holders = self.dllm_manager.active_holders()
        if not holders or any(
            req.inflight_steps or req.dllm_block is not None for req in holders
        ):
            return
        if len(holders) == 1:
            # Replaying the only live row would reproduce the same shortfall.
            logger.warning("dLLM KV stall. The only active request cannot advance.")
            self._abort_unavailable(
                holders[0], message="No pending work can free the next dLLM block."
            )
            return

        # Only ordinary requests are eligible for stall recovery by replay.
        for victim in reversed(holders):
            if not self.tree_cache.is_session_owned(victim):
                break
        else:
            logger.warning("dLLM KV stall. All active rows belong to sessions.")
            self._abort_unavailable(
                holders[-1], message="No dLLM session can allocate its next KV block."
            )
            return

        # A resumable victim stays in the dLLM queue with its committed output.
        if retract_victim(
            victim, request_retirer=self.request_retirer, evict_for_req_count=1
        ):
            self.metrics_reporter.record_retractions([victim])
            logger.warning(
                "dLLM KV stall. Retracted one of %d active requests.", len(holders)
            )
        else:
            self.metrics_reporter.record_retractions([], aborted=[victim])
            logger.warning("dLLM KV stall. The retracted request cannot resume.")
            self.request_retirer.abort_retracted(victim, reason=victim.to_finish)

    def _process_batch_by_phase(
        self,
        admission: DllmAdmission,
        batch: List[Req],
        staging_phase: DllmReqPhase,
        incoming_phase: DllmReqPhase,
        running_batch: ScheduleBatch,
    ) -> None:
        """Process a batch, separating staging and incoming requests."""
        pp_size = get_parallel().pp_size
        is_horiz_decode = (
            getattr(self.dllm_config, "horizontal_pp_enabled", False)
            and staging_phase == DllmReqPhase.STAGING_DECODE
        )
        is_fastpp_prefill = (
            getattr(self.dllm_config, "fastpp_prefill_enabled", False)
            and staging_phase == DllmReqPhase.STAGING_PREFILL
        )
        pp_mb_cap: Optional[int] = None
        if pp_size > 1 and not is_horiz_decode and not is_fastpp_prefill:
            # Spread all active live requests evenly across pp_size micro-batches so
            # every PP stage stays saturated concurrently (zero pipeline bubble).
            total_live = sum(
                1
                for r in self.dllm_manager.waiting_queue
                if r.rid not in self.dllm_manager.paused_rids
                and (
                    (staging_phase == DllmReqPhase.STAGING_PREFILL and r.is_dllm_prefill())
                    or (staging_phase != DllmReqPhase.STAGING_PREFILL and not r.is_dllm_prefill())
                )
            )
            pp_mb_cap = max(1, (total_live + pp_size - 1) // pp_size)

        staging_reqs = [req for req in batch if req.dllm_phase == staging_phase]
        if pp_mb_cap is not None and len(staging_reqs) > pp_mb_cap:
            staging_reqs = staging_reqs[:pp_mb_cap]
        if staging_reqs:
            staging_result = admission.add_staged_reqs(staging_reqs)
            if staging_result != AddReqResult.CONTINUE:
                return
            if is_horiz_decode and admission.adder.can_run_list:
                # Keep horizontal 1-block waves homogeneous so every row matches 1*B CG width.
                return
            if pp_mb_cap is not None and len(admission.adder.can_run_list) >= pp_mb_cap:
                return

        incoming_reqs = [req for req in batch if req.dllm_phase == incoming_phase]
        if pp_mb_cap is not None:
            rem = max(0, pp_mb_cap - len(admission.adder.can_run_list))
            incoming_reqs = incoming_reqs[:rem]
        if not incoming_reqs:
            return
        # Restore the reservation before a fallback decode spends it.
        adder = admission.adder
        blocks = self.dllm_manager.pending_decode_blocks(adder.can_run_list)
        with adder.memory_budget.reserve_decode_blocks(
            count=blocks, block_size=self.dllm_config.block_size
        ):
            self.process_dllm_incoming_reqs(
                admission, incoming_reqs, running_batch=running_batch
            )

    def _update_state_for_batch(self: Scheduler, adder: PrefillAdder) -> None:
        """Update state for the batch."""

        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

    def _create_dllm_batch(
        self: Scheduler,
        can_run_list: List[Req],
        forward_mode: ForwardMode,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
    ) -> ScheduleBatch:
        """Create and prepare a new DLLM batch."""
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.spec_algorithm,
            dllm_config=self.dllm_config,
        )
        new_batch.prepare_for_extend()
        self._dllm_last_step_start_s = time.perf_counter()
        if (
            self.dllm_config is not None
            and self.dllm_config.block_buffer_enabled
        ):
            blk = self.dllm_config.block_size
            self.dllm_manager.record_step_stats(new_batch, blk)
            if not new_batch.dllm_is_pure_prefill:
                for req, ext_len in zip(new_batch.reqs, new_batch.extend_lens):
                    if req.dllm_block_buffer is not None:
                        # Store block_ids (not slot indices!) of TO_CACHE blocks before forward.
                        req.dllm_buffer_written_to_cache = {
                            req.dllm_block_buffer.blocks[i].block_id
                            for i in req.dllm_block_buffer.to_cache_block_indices
                            if i < ext_len // blk
                        }
                        req.dllm_buffer_scheduled_slots = ext_len // blk
        self.sampling_params_pool.write(new_batch.reqs)
        new_batch.forward_mode = forward_mode
        new_batch.decoding_reqs = None

        # Record prefill stats for logging after forward
        from sglang.srt.managers.scheduler_components.metrics_reporter import (
            PrefillStats,
        )

        new_batch.prefill_stats = PrefillStats.from_adder(
            adder, running_batch.reqs, self.enable_priority_scheduling
        )
        if get_parallel().pp_size > 1:
            fastpp_prefill = getattr(self.dllm_config, "fastpp_prefill_enabled", False)
            blk = self.dllm_config.block_size
            horiz_blocks = getattr(new_batch, "dllm_horiz_blocks", None)
            prefill_mask = getattr(new_batch, "dllm_prefill_row_mask", None)
            for idx, req in enumerate(new_batch.reqs):
                is_p_row = bool(
                    new_batch.dllm_is_pure_prefill
                    or (prefill_mask is not None and prefill_mask[idx])
                    or (horiz_blocks is not None and horiz_blocks[idx][0] == -1)
                )
                if is_p_row:
                    if fastpp_prefill:
                        # Intra-request pipelined FastPP prefill: pure causal/block-causal
                        # prefill chunks have zero L3->L0 sampling dependency, so advance
                        # req.prefix_len immediately on launch to pipeline Chunk c+1 (or b0)
                        # on the very next tick behind Chunk c.
                        full_prefill_end = (
                            req.seqlen
                            if getattr(self.dllm_config, "exact_prompt_prefill", False)
                            else (req.seqlen // blk) * blk
                        )
                        req.prefix_len = req.extend_end
                        req.dllm_pipelined_prefill_end = req.extend_end
                        req.dllm_initialized = True
                        if req.extend_end >= full_prefill_end:
                            if req.dllm_block_buffer is None:
                                req.init_dllm_block_buffer(prompt_len=req.seqlen)
                            req.dllm_phase = DllmReqPhase.STAGING_DECODE
                        else:
                            req.dllm_phase = DllmReqPhase.STAGING_PREFILL
                    else:
                        self.dllm_manager.in_flight_rids.add(req.rid)
                elif horiz_blocks is not None:
                    hbid = horiz_blocks[idx][0]
                    req.dllm_horiz_last_launched_block_id = hbid
                    self.dllm_manager.in_flight_units.add((req.rid, hbid))
                    if (
                        horiz_blocks[idx][2]
                        and getattr(
                            self.dllm_config, "early_admit_on_to_cache_enabled", False
                        )
                    ):
                        # b0 (TO_CACHE) has just entered PP stage L0: admit b_next
                        # so it can enter L0 on Tick+1 right behind b0's cache write.
                        self._try_early_admit_behind_to_cache(req)
                else:
                    self.dllm_manager.in_flight_rids.add(req.rid)

        return new_batch

    def process_dllm_incoming_reqs(
        self: Scheduler,
        admission: DllmAdmission,
        reqs: List[Req],
        running_batch: ScheduleBatch,
    ) -> AddReqResult:
        """Process incoming DLLM requests with resource allocation and preemption."""
        adder = admission.adder
        unschedulable = None
        with self.tree_cache.prefill_scan(
            adder.memory_budget, num_candidates=len(reqs)
        ) as scan:
            for req in reqs:
                if (
                    getattr(self.dllm_config, "block_buffer_enabled", False)
                    and not getattr(self.dllm_config, "mixed_piggyback_enabled", False)
                    and adder.can_run_list
                    and req.is_dllm_prefill()
                    and any(
                        r.dllm_block_buffer is not None for r in adder.can_run_list
                    )
                ):
                    # Keep pure-prefill batches separate from Block Buffer decode batches.
                    break
                with scan.match(req) as scope:
                    held = sum(r.kv.holds_kv for r in adder.can_run_list)
                    if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                        len(running_batch.reqs),
                        num_held_rows=held + int(req.kv.holds_kv),
                    ):
                        running_batch.batch_is_full = True
                    if running_batch.batch_is_full and (
                        not self.enable_priority_preemption
                        or not adder.preempt_to_schedule(req, self.request_retirer)
                    ):
                        if self._only_parked_dllm_rows(adder, running_batch):
                            unschedulable = (
                                req,
                                "No pending work can free a request row for this dLLM request.",
                            )
                        break

                    outcome = admission.add_incoming(
                        req,
                        truncation_align_size=self.truncation_align_size,
                        match=scope,
                    )
                    if outcome.admitted:
                        req.determine_dllm_phase()
                    elif outcome.scan_verdict == AddReqResult.UNSCHEDULABLE or (
                        outcome.scan_verdict == AddReqResult.NO_TOKEN
                        and self._only_parked_dllm_rows(adder, running_batch)
                    ):
                        unschedulable = (
                            req,
                            "No pending work can free enough KV memory for this dLLM request.",
                        )
                        break
                    if outcome.scan_verdict == AddReqResult.NO_TOKEN:
                        running_batch.batch_is_full = True
                    if outcome.scan_verdict != AddReqResult.CONTINUE:
                        return outcome.scan_verdict

        if unschedulable is not None:
            # Roll back the provisional match before retiring the request.
            req, message = unschedulable
            logger.warning("%s", message)
            self._abort_unavailable(req, message=message)
            return AddReqResult.UNSCHEDULABLE
        return AddReqResult.CONTINUE

    def _only_parked_dllm_rows(
        self: Scheduler, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> bool:
        """Parked sessions keep their rows until a later turn or close."""
        return (
            not adder.can_run_list
            and running_batch.is_empty()
            and any(kv.holds_kv for kv in self.tree_cache.session_records().values())
            and not self.dllm_manager.active_holders()
            and not adder.memory_budget.block_release_pending()
        )


class DllmManager:
    """Manager for Diffusion LLM request scheduling: `waiting_queue` holds every
    dLLM request until it finishes, the ones a round runs included."""

    def __init__(
        self,
        dllm_config: Optional[DllmConfig],
        abort: Callable[[Req], None],
    ):
        self.dllm_config = dllm_config
        self.waiting_queue = IndexedReqList(ListKind.DLLM, abort=self._abort)
        self._abort_one = abort
        self.paused_rids: Set[str] = set()
        self.in_flight_rids: Set[str] = set()
        self.in_flight_units: Set[tuple[str, int]] = set()
        self.total_steps = 0
        self.total_physical_blocks = 0
        self.total_dummy_blocks = 0
        self.total_prefill_blocks = 0

    def pause_request(self, rid: str) -> None:
        self.paused_rids.add(rid)

    def resume_request(self, rid: str) -> None:
        self.paused_rids.discard(rid)

    def has_in_flight_units(self, rid: str) -> bool:
        return any(r == rid for r, _ in self.in_flight_units)

    def clear_in_flight_units(self, rid: str) -> None:
        self.in_flight_units = {u for u in self.in_flight_units if u[0] != rid}

    def record_step_stats(self, batch: ScheduleBatch, block_size: int) -> None:
        self.total_steps += 1
        phys = sum(ext // block_size for ext in batch.extend_lens)
        self.total_physical_blocks += phys
        if batch.dllm_is_pure_prefill:
            self.total_prefill_blocks += phys
        elif batch.dllm_dummy_blocks is not None:
            self.total_dummy_blocks += sum(len(d) for d in batch.dllm_dummy_blocks)

    @property
    def dummy_token_ratio(self) -> float:
        decode_blocks = self.total_physical_blocks - self.total_prefill_blocks
        if decode_blocks <= 0:
            return 0.0
        return self.total_dummy_blocks / decode_blocks

    def get_prefill_requests(self) -> List[Req]:
        """Get all prefill requests from waiting queue."""
        return [
            req
            for req in self.waiting_queue
            if req.is_dllm_prefill() and req.rid not in self.in_flight_rids
        ]

    def get_decode_requests(self) -> List[Req]:
        """Skip blocks awaiting handoff, in-flight PP micro-batches, or final results."""
        horiz = bool(
            self.dllm_config is not None
            and getattr(self.dllm_config, "horizontal_pp_enabled", False)
        )
        if horiz:
            return [
                req
                for req in self.waiting_queue
                if not req.is_dllm_prefill()
                and not req.finished()
                and not getattr(req, "dllm_horiz_draining", False)
                and req.rid not in self.in_flight_rids
                and (req.dllm_block is None or req.dllm_block.can_launch(req))
            ]
        return [
            req
            for req in self.waiting_queue
            if not req.is_dllm_prefill()
            and req.rid not in self.in_flight_rids
            and (req.dllm_block is None or req.dllm_block.can_launch(req))
        ]

    def active_holders(self) -> List[Req]:
        # A rejected match can borrow a parked session row without activating it.
        return [
            req
            for req in self.waiting_queue
            if req.dllm_initialized and req.kv.holds_kv
        ]

    def pending_decode_blocks(self, scheduled: List[Req]) -> int:
        """Protect surviving holders from a retry taking their next block."""
        if not any(req.is_retracted for req in self.waiting_queue):
            return 0
        selected = set(scheduled)
        return sum(
            1
            for req in self.waiting_queue
            if req.dllm_initialized
            and req.kv.holds_kv
            and req not in selected
            and not req.dllm_incomplete_ids
        )

    def add_waiting_reqs(self, reqs: List[Req]) -> None:
        """Move requests into the waiting queue, with a redundancy check."""
        assert self.dllm_config is not None, "Diffusion LLM config is not set."

        # Check for duplicate request IDs
        if self._has_duplicate_reqs(reqs):
            raise RuntimeError("Redundant requests detected in dLLM requests.")

        move(reqs, self.waiting_queue)

    def _has_duplicate_reqs(self, reqs: List[Req]) -> bool:
        """Check if any request ID already exists in waiting queue."""
        existing_rids: Set[str] = {r.rid for r in self.waiting_queue}
        return any(req.rid in existing_rids for req in reqs)

    def staged_reqs(self, last_batch: Optional[ScheduleBatch]) -> List[Req]:
        """Return rows that need a KV handoff and input preparation."""
        if get_schedule().launches_before_result:
            # A refresh may finish after its batch has left last_batch.
            return [
                req
                for req in self.waiting_queue
                if req.dllm_block is not None and req.dllm_block.done
            ]
        if last_batch is None:
            return []
        return [req for req in last_batch.reqs if req in self.waiting_queue]

    def is_empty(self) -> bool:
        if self.dllm_config is None:
            return True
        return len(self.waiting_queue) == 0

    def _abort(self, recv_req: AbortReq) -> None:
        for req in [r for r in self.waiting_queue if recv_req.matches(r.rid)]:
            self._abort_one(req)
