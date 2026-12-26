# SPDX-License-Identifier: Apache-2.0
"""Config-time override declarations for Clover-35B-A3B (dual-mode: CLOVER AR-Verify & Pure BD/MBD/PP)."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.utils.device import get_device_sm

logger = logging.getLogger(__name__)


@_register_for("CloverMoeModelLM")
def _clover_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    spec_algo = (
        cfg.speculative_algorithm.upper()
        if cfg.speculative_algorithm is not None
        else None
    )
    is_clover_spec = spec_algo == "CLOVER"
    has_dllm = cfg.dllm_algorithm is not None

    if has_dllm and spec_algo is not None:
        raise ValueError(
            "Clover cannot combine --speculative-algorithm with --dllm-algorithm; "
            "use either --speculative-algorithm clover or --dllm-algorithm"
        )

    # Pure Block-Diffusion / MBD / Async-PP mode (--dllm-algorithm ...)
    if has_dllm:
        if cfg.device != "cuda" or cfg.dtype not in ("auto", "bfloat16", "float16"):
            raise ValueError(
                "Clover Multi-Block BD-GDN kernels require CUDA with BF16/FP16"
            )
        if get_device_sm() < 80:
            raise ValueError(
                "Clover Multi-Block BD-GDN Triton kernels require CUDA compute capability >= 8.0 (A100/3090+)"
            )
        strategy = "no_buffer" if cfg.disable_radix_cache else "extra_buffer"
        overrides: dict[str, Any] = {
            "mamba_radix_cache_strategy": strategy,
        }
        if cfg.linear_attn_backend not in ("triton", "flashinfer"):
            overrides["linear_attn_backend"] = "triton"
        # Default to native block-causal Triton for Multi-Block / PP dLLM serving
        if cfg.attention_backend is None:
            overrides["attention_backend"] = "triton"
        if cfg.ep_size > 1:
            overrides["moe_runner_backend"] = "triton"
        return overrides

    # Self-Speculative AR-Verify mode (--speculative-algorithm CLOVER)
    if not is_clover_spec:
        raise ValueError(
            "CloverMoeModelLM requires --speculative-algorithm clover (or --dllm-algorithm)"
        )
    if cfg.device != "cuda" or cfg.dtype not in ("auto", "bfloat16", "float16"):
        raise ValueError(
            "Clover preview kernels require CUDA; serving dtypes other than BF16/FP16 are unvalidated"
        )
    device_sm = get_device_sm()
    if device_sm < 80:
        raise ValueError(
            "Clover preview kernels require CUDA compute capability >= 8.0 (SM80+)"
        )
    if (
        cfg.linear_attn_backend not in ("triton", "flashinfer")
        or cfg.linear_attn_prefill_backend not in (None, "triton", "flashinfer")
        or cfg.linear_attn_decode_backend not in (None, "triton", "flashinfer")
        or cfg.linear_attn_verify_backend not in (None, "triton", "flashinfer")
    ):
        raise ValueError(
            "Clover GDN backends other than Triton and FlashInfer are unvalidated"
        )
    if any(
        backend not in (None, "triton", "flashinfer")
        for backend in (
            cfg.attention_backend,
            cfg.prefill_attention_backend,
            cfg.decode_attention_backend,
        )
    ):
        raise ValueError(
            "Clover full-attention backends other than Triton and FlashInfer are unvalidated"
        )
    if cfg.dcp_size != 1 or cfg.attn_cp_size != 1 or cfg.attn_dp_size != 1:
        raise ValueError(
            "Clover with DCP or attention DP/CP greater than 1 is unvalidated"
        )
    if cfg.pp_size < 1:
        raise ValueError("Clover requires pipeline parallel size >= 1")
    # A2A backends can expand EP during later argument resolution.
    if cfg.moe_a2a_backend not in (None, "none") or cfg.enable_waterfill:
        raise ValueError("Clover requires --moe-a2a-backend none")
    if cfg.ep_size > 1 and cfg.moe_runner_backend not in ("auto", "triton"):
        raise ValueError("Clover EP requires --moe-runner-backend triton")
    if cfg.enable_eplb:
        raise ValueError("Clover does not support --enable-eplb")
    if cfg.quantization is not None:
        raise ValueError("Clover supports only unquantized models")
    if cfg.disaggregation_mode != "null" or cfg.enable_hierarchical_cache:
        raise ValueError("Clover with disaggregation or HiCache is unvalidated")
    strategy = "no_buffer" if cfg.disable_radix_cache else "extra_buffer"
    if cfg.mamba_radix_cache_strategy not in ("auto", strategy):
        logger.warning(
            "Clover requires mamba_radix_cache_strategy=%s, overriding %s.",
            strategy,
            cfg.mamba_radix_cache_strategy,
        )
    default_attn_backend = "triton" if device_sm < 90 else "flashinfer"
    overrides = {
        "mamba_radix_cache_strategy": strategy,
    }
    if cfg.attention_backend is None:
        overrides["attention_backend"] = default_attn_backend
    if cfg.ep_size > 1:
        overrides["moe_runner_backend"] = "triton"
    return overrides
