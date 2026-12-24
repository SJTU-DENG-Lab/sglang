"""Select dLLM work for one scheduling pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.dllm.blocks import DllmStep, OutputBlocks
from sglang.srt.managers.scheduler_components.prefill_admission import (
    CLIP_MAX_NEW_TOKENS,
    AddReqResult,
    BlockConstraint,
    PrefillAdder,
    PrefillOutcome,
)
from sglang.srt.mem_cache.allocation import (
    dllm_buffer_write_len,
    dllm_reusable_kv_len,
    dllm_zero_write_kv_supported,
    reuses_block_kv,
)
from sglang.srt.mem_cache.capacity import capacity_decision
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.dllm.config import DllmConfig
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.prefill_match import MatchScope


def block_quota(config: DllmConfig, *, input_tokens: int) -> int:
    if config.requires_separate_context_encoding:
        return input_tokens
    slots = 1 if not config.block_buffer_enabled else config.block_buffer_size
    min_quota = config.max_running_requests * config.block_size * slots
    if config.block_causal_attn_enabled:
        aligned_input = (input_tokens // config.block_size) * config.block_size
        return max(min_quota, aligned_input)
    return min_quota


class DllmAdmission:
    """Apply block boundaries while the common adder owns locks and accounting."""

    def __init__(self, config: DllmConfig, adder: PrefillAdder):
        self.adder = adder
        self.blocked_on_kv = False
        self._config = config
        self._width = config.block_size
        self._separate = config.requires_separate_context_encoding
        self._block_causal = config.block_causal_attn_enabled

    def _output_span(self, req: Req) -> int:
        remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        return OutputBlocks.at_input(req.dllm_config, req.seqlen).span(
            min(remaining, CLIP_MAX_NEW_TOKENS)
        )

    def _incoming_decode_width(self) -> int:
        if self._config.block_buffer_enabled:
            if getattr(self._config, "is_pp_scheduler", False):
                return self._width
            return self._config.block_buffer_size * self._width
        return self._width

    def _incoming_block(self, req: Req) -> BlockConstraint:
        # A host hit can move the prefix under the adder's temporary pin.
        # Synthetic masks cover output positions already priced in the span.
        width, end, align, fallback_width = self._width, None, None, None
        if self._separate:
            if req.is_dllm_prefill():
                width, end = None, req.dllm_block_offset
            else:
                end = len(req.full_untruncated_fill_ids)
        elif self._block_causal and req.is_dllm_prefill():
            exact_prefill = getattr(self._config, "exact_prompt_prefill", False)
            full_prefill_end = (
                req.seqlen
                if exact_prefill
                else (req.seqlen // self._width) * self._width
            )
            if full_prefill_end > 0:
                width = None
                end = full_prefill_end
                align = None if exact_prefill else self._width
                # Avoid mixing a cache-hit decode request into a multi-block
                # pure-prefill batch; defer it to the next pass when batch is non-empty.
                if not self.adder.can_run_list:
                    fallback_width = self._incoming_decode_width()
        elif self._config.block_buffer_enabled and not req.is_dllm_prefill():
            width = self._incoming_decode_width()
        return BlockConstraint(
            width=width,
            end=end,
            align=align,
            fallback_width=fallback_width,
            input_tokens=req.seqlen,
            output_tokens=self._output_span(req),
        )

    def add_incoming(
        self,
        req: Req,
        *,
        truncation_align_size: int | None,
        match: MatchScope | None = None,
    ) -> PrefillOutcome:
        return self.adder.add_one_req(
            req,
            has_chunked_req=True,
            truncation_align_size=truncation_align_size,
            block=self._incoming_block(req),
            match=match,
        )

    def add_staged_reqs(self, reqs: list[Req]) -> AddReqResult:
        # Even after a refusal, a later block can reuse its existing KV.
        result = AddReqResult.CONTINUE
        for req in reqs:
            if self.add_staged(req) == AddReqResult.NO_TOKEN:
                result = AddReqResult.NO_TOKEN
        return result

    @capacity_decision
    def add_staged(self, req: Req) -> AddReqResult:
        memory = self.adder.memory_budget
        reuses_kv = reuses_block_kv(req)
        memory.prepare_block_for_pricing(req)
        step = req.next_dllm_step()
        context = step.mode == ForwardMode.EXTEND
        multi_block_prefill = (
            not context
            and self._block_causal
            and step.is_prefill
            and step.width > self._width
        )
        reused_len = dllm_reusable_kv_len(req, step.width) if not context else 0
        zero_write_active = (
            not context
            and not step.is_prefill
            and self._config.block_buffer_enabled
            and getattr(req, "dllm_block_buffer", None) is not None
            and dllm_zero_write_kv_supported()
        )
        if zero_write_active:
            write_need = dllm_buffer_write_len(
                req, step.width, is_pure_prefill=False
            )
            fresh_need = max(0, write_need - reused_len)
        else:
            fresh_need = max(0, step.width - reused_len)
        minimum = 1 if context else (self._width if multi_block_prefill else step.width)
        if self.adder.rem_block_tokens < minimum:
            return AddReqResult.NO_TOKEN
        if reuses_kv or (not context and not step.is_prefill and fresh_need == 0):
            limit = step.width
            reuses_kv = True
        elif (
            not context
            and not step.is_prefill
            and (reused_len > 0 or zero_write_active)
            and fresh_need > 0
        ):
            limit = (
                step.width
                if self.adder.rem_block_tokens >= step.width
                and memory.can_fit_block(
                    req, width=fresh_need, check_current=self._separate
                )
                else 0
            )
        else:
            limit = self._fresh_limit(req, step)
        if limit <= 0:
            if req.kv.holds_kv:
                self.blocked_on_kv = True
            return AddReqResult.NO_TOKEN

        # On a revisit the input can extend past the retained block.
        length = len(req.full_untruncated_fill_ids) - req.prefix_len
        if req.dllm_incomplete_ids:
            length = len(req.dllm_incomplete_ids)
        elif context or multi_block_prefill or (
            self._config.block_buffer_enabled
            and (
                not step.is_prefill
                or getattr(self._config, "exact_prompt_prefill", False)
            )
        ):
            length = min(length, step.width)
        extend = min(length, limit)
        # Reserve only positions beyond this block. An unfinished context
        # will return for its next slice before any output can be generated.
        decode_tokens = (
            max(0, req.seqlen + self._output_span(req) - (req.prefix_len + extend))
            if extend == length
            else 0
        )
        kv_extend_len = (
            fresh_need
            if (not reuses_kv and (reused_len > 0 or zero_write_active))
            else None
        )
        self.adder.commit_staged_block(
            req,
            extend_len=extend,
            max_new_tokens=decode_tokens,
            reuses_kv=reuses_kv,
            kv_extend_len=kv_extend_len,
        )
        if not self._can_try_incoming(req, step):
            return AddReqResult.NO_TOKEN
        return AddReqResult.CONTINUE

    def _fresh_limit(self, req: Req, step: DllmStep) -> int:
        memory = self.adder.memory_budget
        remaining = self.adder.rem_block_tokens
        if step.mode == ForwardMode.EXTEND:
            return memory.max_extend_tokens(req, limit=remaining)
        if (
            not self._separate
            and self._block_causal
            and step.is_prefill
            and step.width > self._width
        ):
            cap = min(step.width, remaining)
            max_fit = memory.max_extend_tokens(req, limit=cap)
            if getattr(self._config, "exact_prompt_prefill", False):
                return max_fit
            return (max_fit // self._width) * self._width
        if remaining < step.width or not memory.can_fit_block(
            req, width=step.width, check_current=self._separate
        ):
            return 0
        return step.width

    def _can_try_incoming(self, req: Req, step: DllmStep) -> bool:
        if self.adder.rem_block_tokens <= 0:
            return False
        # A mixed pass can still use retained KV. With per-request pricing,
        # a different prefix can change the cost of the next write.
        if not self._separate or self.adder.memory_budget.prices_by_demand:
            return True
        return self._fresh_limit(req, step) > 0
