from __future__ import annotations

import enum
from array import array
from typing import TYPE_CHECKING, Optional

from sglang.srt.dllm.blocks import DllmStep, match_limit
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.dllm.overlap import DllmBlock
    from sglang.srt.managers.req import Req


class DllmReqPhase(str, enum.Enum):
    STAGING_PREFILL = "staging_prefill"
    STAGING_DECODE = "staging_decode"
    INCOMING_PREFILL = "incoming_prefill"
    INCOMING_DECODE = "incoming_decode"


class ReqDllmMixin:
    def init_diffusion_llm(self: Req, dllm_config: DllmConfig):
        self.dllm_config = dllm_config
        self.dllm_block_offset = 0
        self.reset_dllm_progress()

    def reset_dllm_progress(self: Req):
        self.dllm_initialized = False
        self.dllm_has_literal_mask: Optional[bool] = None
        self.dllm_block: Optional[DllmBlock] = None
        self.dllm_incomplete_ids = array("q")
        self.dllm_algo_state = None
        self.dllm_block_buffer = None
        self.dllm_buffer_states = None
        self.dllm_buffer_written_to_cache: Optional[set[int]] = None
        self.dllm_buffer_pending_checkpoint_end: Optional[int] = None
        self.dllm_buffer_scheduled_slots: Optional[int] = None
        self.dllm_horiz_block_id: Optional[int] = None
        self.dllm_horiz_last_launched_block_id: int = -1
        self.dllm_horiz_last_sched_tick: int = 0
        self.dllm_horiz_draining: bool = False
        self.dllm_horiz_zero_write_active: bool = False
        self.dllm_horiz_algo_states: dict = {}
        self.dllm_horiz_written_to_cache: set[int] = set()
        self.dllm_pipelined_prefill_end: int = 0
        self.dllm_phase: Optional[DllmReqPhase] = None
        if self.dllm_config is None:
            return
        # A retracted request re-encodes its output too.
        if (
            self.dllm_config.requires_separate_context_encoding
            or getattr(self.dllm_config, "exact_prompt_prefill", False)
            or self.seqlen >= self.dllm_config.block_size
        ):
            self.dllm_phase = DllmReqPhase.INCOMING_PREFILL
        else:
            self.dllm_phase = DllmReqPhase.INCOMING_DECODE

    def is_dllm(self: Req) -> bool:
        return self.dllm_config is not None

    def is_dllm_block_buffer(self: Req) -> bool:
        return self.dllm_config is not None and self.dllm_config.block_buffer_enabled

    def init_dllm_block_buffer(self: Req, prompt_len: Optional[int] = None):
        if not self.is_dllm_block_buffer():
            return None
        from sglang.srt.dllm.block_buffer import DllmBlockBuffer

        if prompt_len is None:
            prompt_len = self.seqlen
        algo_cfg = self.dllm_config.algorithm_config
        add_block_threshold = float(algo_cfg.get("add_block_threshold", 0.5))
        token_stability_threshold = float(
            algo_cfg.get("token_stability_threshold", 0.5)
        )
        shadow_slots = (
            1
            if getattr(self.dllm_config, "early_admit_on_to_cache_enabled", False)
            else 0
        )
        self.dllm_block_buffer = DllmBlockBuffer.from_prompt(
            self.dllm_config.block_size,
            self.dllm_config.block_buffer_size,
            prompt_len,
            add_block_threshold=add_block_threshold,
            token_stability_threshold=token_stability_threshold,
            max_to_cache_shadow_slots=shadow_slots,
            exact_prompt_prefill=getattr(
                self.dllm_config, "exact_prompt_prefill", False
            ),
        )
        if self.dllm_block_buffer.num_active == 0:
            self.dllm_block_buffer.activate_next()
        self._sync_buffer_fill_ids()
        return self.dllm_block_buffer

    def _sync_buffer_fill_ids(self: Req) -> None:
        buf = self.dllm_block_buffer
        if buf is None:
            return
        target_len = buf.buffer_end
        mask_id = self.dllm_config.mask_id
        if not hasattr(self, "full_untruncated_fill_ids") or len(
            self.full_untruncated_fill_ids
        ) < self.seqlen:
            self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids
        if len(self.full_untruncated_fill_ids) < target_len:
            self.full_untruncated_fill_ids.extend(
                [mask_id] * (target_len - len(self.full_untruncated_fill_ids))
            )
        elif len(self.full_untruncated_fill_ids) > target_len:
            del self.full_untruncated_fill_ids[target_len:]

    def dllm_buffer_runnable_slots(self: Req) -> int:
        buf = self.dllm_block_buffer
        if buf is None:
            return 1
        runnable = len(buf.to_cache_block_indices) + len(buf.active_block_indices)
        return max(1, min(runnable, len(buf.blocks)))

    def is_dllm_prefill(self: Req) -> bool:
        return self.dllm_phase in [
            DllmReqPhase.STAGING_PREFILL,
            DllmReqPhase.INCOMING_PREFILL,
        ]

    def dllm_match_limit(self: Req, key_limit: int) -> int:
        return match_limit(
            self.dllm_config,
            key_limit=key_limit,
            committed_end=self.seqlen,
            context_end=self.dllm_block_offset,
        )

    def _default_buffer_slots(self: Req) -> int:
        if self.dllm_config.is_pp_scheduler:
            return self.dllm_buffer_runnable_slots()
        return self.dllm_block_buffer.buffer_size

    def next_dllm_step(self: Req) -> DllmStep:
        if self.is_dllm_block_buffer():
            if self.dllm_block_buffer is not None:
                horiz_bid = getattr(self, "dllm_horiz_block_id", None)
                if horiz_bid is not None:
                    blk_obj = self.dllm_block_buffer.get(horiz_bid)
                    return DllmStep(
                        start=blk_obj.start,
                        end=blk_obj.end,
                        is_prefill=False,
                        mode=ForwardMode.DLLM_EXTEND,
                    )
                slots = (
                    self.dllm_buffer_scheduled_slots
                    if self.dllm_buffer_scheduled_slots is not None
                    else self._default_buffer_slots()
                )
                return DllmStep(
                    start=self.prefix_len,
                    end=self.prefix_len + slots * self.dllm_config.block_size,
                    is_prefill=False,
                    mode=ForwardMode.DLLM_EXTEND,
                )
            step = DllmStep.at_prefix(
                self.dllm_config,
                start=self.prefix_len,
                committed_end=self.seqlen,
                context_end=self.dllm_block_offset,
            )
            if not step.is_prefill:
                self.init_dllm_block_buffer(prompt_len=self.seqlen)
                slots = (
                    self.dllm_buffer_scheduled_slots
                    if self.dllm_buffer_scheduled_slots is not None
                    else self._default_buffer_slots()
                )
                return DllmStep(
                    start=self.prefix_len,
                    end=self.prefix_len + slots * self.dllm_config.block_size,
                    is_prefill=False,
                    mode=ForwardMode.DLLM_EXTEND,
                )
            return step
        if self.dllm_incomplete_ids:
            return DllmStep(
                start=self.prefix_len,
                end=self.prefix_len + self.dllm_config.block_size,
                is_prefill=False,
                mode=ForwardMode.DLLM_EXTEND,
            )
        return DllmStep.at_prefix(
            self.dllm_config,
            start=self.prefix_len,
            committed_end=self.seqlen,
            context_end=self.dllm_block_offset,
        )

    def determine_dllm_phase(self: Req):
        if not self.dllm_initialized:
            # A host load may have extended the prefix since matching.
            self._update_block_offset_for_dllm()
            self.dllm_initialized = True
        if self.is_dllm_block_buffer():
            if self.dllm_block_buffer is not None:
                self.dllm_phase = DllmReqPhase.STAGING_DECODE
                return
            full_prefill_end = (
                self.seqlen
                if getattr(self.dllm_config, "exact_prompt_prefill", False)
                else (self.seqlen // self.dllm_config.block_size)
                * self.dllm_config.block_size
            )
            if self.prefix_len < full_prefill_end:
                self.dllm_phase = DllmReqPhase.STAGING_PREFILL
            else:
                self.init_dllm_block_buffer(prompt_len=self.seqlen)
                self.dllm_phase = DllmReqPhase.STAGING_DECODE
            return
        if self.dllm_incomplete_ids:
            self.dllm_phase = DllmReqPhase.STAGING_DECODE
            return

        step = self.next_dllm_step()
        if not self.dllm_config.requires_separate_context_encoding and step.end > len(
            self.full_untruncated_fill_ids
        ):
            return
        self.dllm_phase = (
            DllmReqPhase.STAGING_PREFILL
            if step.is_prefill
            else DllmReqPhase.STAGING_DECODE
        )

    def commit_dllm_block(self: Req, token_ids: list[int]) -> list[int]:
        """Restore the cache key and return only the newly generated suffix."""
        self.dllm_incomplete_ids = array("q")
        self.dllm_algo_state = None
        # Admission can leave a synthetic tail beyond the launched block.
        start = self.extend_end - len(token_ids)
        self.full_untruncated_fill_ids[start : self.extend_end] = array("q", token_ids)
        if self.extend_end <= self.seqlen:
            return []
        if start < self.seqlen:
            return token_ids[self.seqlen - start :]
        return token_ids

    def _init_fill_ids_for_dllm(self: Req):
        if self.is_dllm_block_buffer():
            if self.dllm_has_literal_mask is None:
                mask_id = self.dllm_config.mask_id
                self.dllm_has_literal_mask = (
                    mask_id in self.origin_input_ids or mask_id in self.output_ids
                )
            if self.dllm_block_buffer is not None:
                self.dllm_block_offset = self.dllm_block_buffer.prefix_len
                self._sync_buffer_fill_ids()
                return
            full_prefill_end = (
                self.seqlen
                if getattr(self.dllm_config, "exact_prompt_prefill", False)
                else (self.seqlen // self.dllm_config.block_size)
                * self.dllm_config.block_size
            )
            if self.dllm_initialized and self.prefix_len >= full_prefill_end:
                self.init_dllm_block_buffer(prompt_len=self.seqlen)
                self.dllm_block_offset = self.dllm_block_buffer.prefix_len
                return
            self.dllm_block_offset = 0 if not self.dllm_initialized else self.prefix_len
            pad_tokens = (
                self.dllm_config.block_buffer_size * self.dllm_config.block_size
            )
            self.full_untruncated_fill_ids = (
                self.origin_input_ids
                + self.output_ids
                + array("q", [self.dllm_config.mask_id] * pad_tokens)
            )
            return

        if self.dllm_incomplete_ids:
            prefix_len = self.prefix_len
            assert len(self.dllm_incomplete_ids) == self.dllm_config.block_size
            self.full_untruncated_fill_ids = (
                self.full_untruncated_fill_ids[:prefix_len] + self.dllm_incomplete_ids
            )
            # Admission sets extend_end, including on a revisit.
            return

        if self.dllm_has_literal_mask is None:
            # Retries rematch a changing prefix over the same committed tokens.
            # Retraction starts a new prompt that also includes generated output.
            mask_id = self.dllm_config.mask_id
            self.dllm_has_literal_mask = (
                mask_id in self.origin_input_ids or mask_id in self.output_ids
            )

        if self.dllm_config.requires_separate_context_encoding:
            self.refresh_fill_ids()
            self.dllm_block_offset = self.seqlen
            if self.dllm_initialized:
                self.full_untruncated_fill_ids.extend([0] * self.dllm_config.block_size)
        else:
            self.dllm_block_offset = (
                0
                if not self.dllm_initialized
                else max(
                    self.prefix_len,
                    self.dllm_block_offset + self.dllm_config.block_size,
                )
            )
            self.full_untruncated_fill_ids = (
                self.origin_input_ids
                + self.output_ids
                + array(
                    "q",
                    [self.dllm_config.mask_id] * self.dllm_config.block_size,
                )
            )

    def _update_block_offset_for_dllm(self):
        prefix_len = self.prefix_len
        if self.dllm_config.requires_separate_context_encoding:
            assert prefix_len <= self.dllm_block_offset
        elif getattr(self.dllm_config, "exact_prompt_prefill", False):
            if prefix_len > self.dllm_block_offset:
                self.dllm_block_offset = prefix_len
        else:
            assert prefix_len % self.dllm_config.block_size == 0, (
                f"Unexpected prefix len: {prefix_len}"
            )
            if prefix_len > self.dllm_block_offset:
                self.dllm_block_offset = prefix_len
