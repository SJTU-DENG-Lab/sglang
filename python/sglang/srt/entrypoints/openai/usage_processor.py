from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, final

from sglang.srt.entrypoints.openai.protocol import PromptTokensDetails, UsageInfo


@final
class UsageProcessor:
    """Stateless helpers that turn raw token counts into a UsageInfo."""

    @staticmethod
    def _details_if_cached(count: int) -> Optional[PromptTokensDetails]:
        """Return PromptTokensDetails only when count > 0 (keeps JSON slim)."""
        return PromptTokensDetails(cached_tokens=count) if count > 0 else None

    @staticmethod
    def calculate_response_usage(
        responses: List[Dict[str, Any]],
        n_choices: int = 1,
        enable_cache_report: bool = False,
        image_tokens: int = 0,
        audio_tokens: int = 0,
        video_tokens: int = 0,
    ) -> UsageInfo:
        completion_tokens = sum(
            r["meta_info"].get("completion_tokens", 0) for r in responses
        )
        prompt_tokens = sum(
            responses[i]["meta_info"].get("prompt_tokens", 0)
            for i in range(0, len(responses), n_choices)
        )

        # some API don't have reasoning_tokens semantics
        reasoning_tokens = sum(
            r["meta_info"].get("reasoning_tokens", 0) for r in responses
        )
        dllm_metrics = UsageProcessor._calculate_dllm_metrics(
            completion_tokens=completion_tokens,
            prefill_output_tokens=sum(
                r["meta_info"].get("dllm_prefill_output_tokens", 0)
                for r in responses
            ),
            decode_output_tokens=sum(
                r["meta_info"].get("dllm_decode_output_tokens", 0) for r in responses
            ),
            nfe=sum(r["meta_info"].get("nfe", 0) for r in responses),
            prefill_steps=sum(
                r["meta_info"].get("dllm_prefill_steps", 0) for r in responses
            ),
            decode_steps=sum(
                r["meta_info"].get("dllm_decode_steps", 0) for r in responses
            ),
            prefill_time_s=sum(
                r["meta_info"].get("prefill_time_s", 0.0) for r in responses
            ),
            decode_time_s=sum(
                r["meta_info"].get("decode_time_s", 0.0) for r in responses
            ),
            decode_tps_values=[
                r["meta_info"].get("decode_tps")
                for r in responses
                if r["meta_info"].get("decode_tps") is not None
            ],
            e2e_tps_values=[
                r["meta_info"].get("e2e_tps")
                for r in responses
                if r["meta_info"].get("e2e_tps") is not None
            ],
        )

        cached_details = None
        if enable_cache_report:
            cached_total = sum(
                responses[i]["meta_info"].get("cached_tokens", 0)
                for i in range(0, len(responses), n_choices)
            )
            cached_details = UsageProcessor._details_if_cached(cached_total)

        return UsageProcessor.calculate_token_usage(
            prompt_tokens=prompt_tokens,
            reasoning_tokens=reasoning_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_details,
            image_tokens=image_tokens,
            audio_tokens=audio_tokens,
            video_tokens=video_tokens,
            **dllm_metrics,
        )

    @staticmethod
    def calculate_streaming_usage(
        prompt_tokens: Mapping[int, int],
        reasoning_tokens: Mapping[int, int],
        completion_tokens: Mapping[int, int],
        cached_tokens: Mapping[int, int],
        n_choices: int,
        enable_cache_report: bool = False,
        image_tokens: int = 0,
        audio_tokens: int = 0,
        video_tokens: int = 0,
        nfe: Optional[Mapping[int, int]] = None,
        dllm_prefill_steps: Optional[Mapping[int, int]] = None,
        dllm_decode_steps: Optional[Mapping[int, int]] = None,
        dllm_prefill_output_tokens: Optional[Mapping[int, int]] = None,
        dllm_decode_output_tokens: Optional[Mapping[int, int]] = None,
        prefill_time_s: Optional[Mapping[int, float]] = None,
        decode_time_s: Optional[Mapping[int, float]] = None,
    ) -> UsageInfo:
        # index % n_choices == 0 marks the first choice of a prompt
        total_prompt_tokens = sum(
            tok for idx, tok in prompt_tokens.items() if idx % n_choices == 0
        )
        total_reasoning_tokens = sum(reasoning_tokens.values())
        total_completion_tokens = sum(completion_tokens.values())
        dllm_metrics = UsageProcessor._calculate_dllm_metrics(
            completion_tokens=total_completion_tokens,
            prefill_output_tokens=sum(
                (dllm_prefill_output_tokens or {}).values()
            ),
            decode_output_tokens=sum((dllm_decode_output_tokens or {}).values()),
            nfe=sum((nfe or {}).values()),
            prefill_steps=sum((dllm_prefill_steps or {}).values()),
            decode_steps=sum((dllm_decode_steps or {}).values()),
            prefill_time_s=sum((prefill_time_s or {}).values()),
            decode_time_s=sum((decode_time_s or {}).values()),
            decode_tps_values=UsageProcessor._per_item_tps_values(
                dllm_decode_output_tokens or completion_tokens, decode_time_s
            ),
            e2e_tps_values=UsageProcessor._per_item_tps_values(
                completion_tokens,
                {
                    idx: (prefill_time_s or {}).get(idx, 0.0)
                    + (decode_time_s or {}).get(idx, 0.0)
                    for idx in set((prefill_time_s or {})) | set((decode_time_s or {}))
                },
            ),
        )

        cached_details = (
            UsageProcessor._details_if_cached(
                sum(tok for idx, tok in cached_tokens.items() if idx % n_choices == 0)
            )
            if enable_cache_report
            else None
        )

        return UsageProcessor.calculate_token_usage(
            prompt_tokens=total_prompt_tokens,
            reasoning_tokens=total_reasoning_tokens,
            completion_tokens=total_completion_tokens,
            cached_tokens=cached_details,
            image_tokens=image_tokens,
            audio_tokens=audio_tokens,
            video_tokens=video_tokens,
            **dllm_metrics,
        )

    @staticmethod
    def calculate_token_usage(
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: Optional[int] = 0,
        cached_tokens: Optional[PromptTokensDetails] = None,
        image_tokens: int = 0,
        audio_tokens: int = 0,
        video_tokens: int = 0,
        nfe: Optional[int] = None,
        dllm_prefill_steps: Optional[int] = None,
        dllm_decode_steps: Optional[int] = None,
        dllm_prefill_output_tokens: Optional[int] = None,
        dllm_decode_output_tokens: Optional[int] = None,
        prefill_time_s: Optional[float] = None,
        decode_time_s: Optional[float] = None,
        e2e_time_s: Optional[float] = None,
        tpf: Optional[float] = None,
        decode_tpf: Optional[float] = None,
        decode_tps: Optional[float] = None,
        e2e_tps: Optional[float] = None,
        aggregate_decode_tps: Optional[float] = None,
        avg_decode_tps: Optional[float] = None,
        aggregate_e2e_tps: Optional[float] = None,
        avg_e2e_tps: Optional[float] = None,
        dllm_time_semantics: Optional[str] = None,
    ) -> UsageInfo:
        """Calculate token usage information"""
        # `cached_tokens` is already a PromptTokensDetails (or None) carrying the
        # cached count. Attach multimodal counts to the same object, creating one
        # only when there is something to report so plain-text requests keep
        # prompt_tokens_details=None (backward compatible).
        details = cached_tokens
        if image_tokens or audio_tokens or video_tokens:
            if details is None:
                details = PromptTokensDetails()
            if image_tokens:
                details.image_tokens = image_tokens
            if audio_tokens:
                details.audio_tokens = audio_tokens
            if video_tokens:
                details.video_tokens = video_tokens

        return UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=details,
            reasoning_tokens=reasoning_tokens,
            nfe=nfe,
            num_forward_steps=nfe,
            dllm_prefill_steps=dllm_prefill_steps,
            dllm_decode_steps=dllm_decode_steps,
            dllm_prefill_output_tokens=dllm_prefill_output_tokens,
            dllm_decode_output_tokens=dllm_decode_output_tokens,
            prefill_time_s=prefill_time_s,
            decode_time_s=decode_time_s,
            e2e_time_s=e2e_time_s,
            tpf=tpf,
            decode_tpf=decode_tpf,
            decode_tps=decode_tps,
            e2e_tps=e2e_tps,
            aggregate_decode_tps=aggregate_decode_tps,
            avg_decode_tps=avg_decode_tps,
            aggregate_e2e_tps=aggregate_e2e_tps,
            avg_e2e_tps=avg_e2e_tps,
            dllm_time_semantics=dllm_time_semantics,
        )

    @staticmethod
    def _calculate_dllm_metrics(
        completion_tokens: int,
        prefill_output_tokens: int,
        decode_output_tokens: int,
        nfe: int,
        prefill_steps: int,
        decode_steps: int,
        prefill_time_s: float,
        decode_time_s: float,
        decode_tps_values: Optional[List[float]] = None,
        e2e_tps_values: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        if nfe <= 0:
            return {}

        if decode_output_tokens <= 0:
            decode_output_tokens = completion_tokens
        if prefill_output_tokens <= 0 and decode_output_tokens <= completion_tokens:
            prefill_output_tokens = completion_tokens - decode_output_tokens

        e2e_time_s = prefill_time_s + decode_time_s
        aggregate_decode_tps = (
            decode_output_tokens / decode_time_s if decode_time_s > 0 else None
        )
        aggregate_e2e_tps = completion_tokens / e2e_time_s if e2e_time_s > 0 else None
        avg_decode_tps = UsageProcessor._mean_tps(decode_tps_values or [])
        avg_e2e_tps = UsageProcessor._mean_tps(e2e_tps_values or [])
        return {
            "nfe": nfe,
            "dllm_prefill_steps": prefill_steps,
            "dllm_decode_steps": decode_steps,
            "dllm_prefill_output_tokens": prefill_output_tokens,
            "dllm_decode_output_tokens": decode_output_tokens,
            "prefill_time_s": prefill_time_s,
            "decode_time_s": decode_time_s,
            "e2e_time_s": e2e_time_s,
            "tpf": completion_tokens / nfe if nfe > 0 else None,
            "decode_tpf": (
                decode_output_tokens / decode_steps if decode_steps > 0 else None
            ),
            "decode_tps": aggregate_decode_tps,
            "e2e_tps": aggregate_e2e_tps,
            "aggregate_decode_tps": aggregate_decode_tps,
            "avg_decode_tps": avg_decode_tps,
            "aggregate_e2e_tps": aggregate_e2e_tps,
            "avg_e2e_tps": avg_e2e_tps,
            "dllm_time_semantics": "server_wall_time_s",
        }

    @staticmethod
    def _per_item_tps_values(
        completion_tokens: Mapping[int, int],
        time_s: Mapping[int, float],
    ) -> List[float]:
        values = []
        for idx, tokens in completion_tokens.items():
            elapsed = time_s.get(idx, 0.0)
            if tokens > 0 and elapsed > 0:
                values.append(tokens / elapsed)
        return values

    @staticmethod
    def _mean_tps(values: List[float]) -> Optional[float]:
        clean_values = [float(v) for v in values if v is not None]
        return sum(clean_values) / len(clean_values) if clean_values else None
