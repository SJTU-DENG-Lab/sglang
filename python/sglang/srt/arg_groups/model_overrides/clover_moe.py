# SPDX-License-Identifier: Apache-2.0
"""Config-time override declarations for Clover-35B-A3B (Multi-Block MBD & Async PP enabled)."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.utils.device import get_device_sm

logger = logging.getLogger(__name__)


@_register_for("CloverMoeModelLM")
def _clover_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if cfg.device != "cuda" or cfg.dtype not in ("auto", "bfloat16", "float16"):
        raise ValueError(
            "Clover Multi-Block BD-GDN kernels require CUDA with BF16/FP16"
        )
    if get_device_sm() // 10 < 8:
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
    if cfg.attention_backend is None and cfg.dllm_algorithm is not None:
        overrides["attention_backend"] = "triton"
    if cfg.ep_size > 1:
        overrides["moe_runner_backend"] = "triton"
    return overrides
