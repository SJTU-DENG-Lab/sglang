# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for diffusion-LM inference."""

from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import (
    _dllm_attention_backend,
    _dllm_overlap_disable,
    _dllm_page_size,
    declare_resolution,
    run_post_process_pass,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def handle_dllm_inference(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.dllm_algorithm is None:
        return
    from sglang.srt.dllm.algorithm import get_algorithm_cls

    is_block_causal_or_buffer = bool(
        getattr(cfg, "dllm_block_buffer_size", None)
        or getattr(cfg, "dllm_block_causal_attn", False)
        or getattr(cfg, "dllm_scheduler", "legacy") in ("block_buffer", "pp")
    )

    if is_block_causal_or_buffer:
        if (
            cfg.cuda_graph_config.decode.backend != Backend.DISABLED
            or cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
        ):
            logger.warning(
                "CUDA graph is disabled for the experimental dLLM block-causal / Block Buffer path"
            )
            disabled_cg = with_phase(
                with_phase(
                    cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
                Phase.PREFILL,
                backend=Backend.DISABLED,
            )
            declare_resolution(
                server_args,
                "_handle_dllm_inference",
                cuda_graph_config=disabled_cg,
            )
        if not getattr(cfg, "disable_overlap_schedule", True):
            logger.warning(
                "Overlap scheduling is disabled for the experimental dLLM block-causal / Block Buffer path"
            )
            declare_resolution(
                server_args,
                "_handle_dllm_inference",
                disable_overlap_schedule=True,
            )

    run_post_process_pass(server_args, _dllm_attention_backend)
    get_algorithm_cls(cfg.dllm_algorithm).configure_server_args(server_args)

    # DLLM CUDA graphs are disabled on AMD/HIP.
    if get_platform().is_hip:
        if (
            cfg.cuda_graph_config.decode.backend != Backend.DISABLED
            or cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
        ):
            logger.warning(
                "Cuda graph is disabled for diffusion LLM inference on AMD GPUs"
            )
            declare_resolution(
                server_args,
                "_handle_dllm_inference",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
            )
            declare_resolution(
                server_args,
                "_handle_dllm_inference",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )

    run_post_process_pass(server_args, _dllm_overlap_disable)

    # The page-size alignment + block-size cap for dllm moved to the
    # resolution pipeline (arg_groups/overrides.py: _dllm_page_size).
    # Invoked outside the radix gate: the alignment fill keeps its radix
    # gate inside the pass, the block-size cap applies regardless (it
    # replaces the unconditional scheduler-init fallback).

    run_post_process_pass(server_args, _dllm_page_size)

    if not cfg.disable_radix_cache:
        if cfg.enable_hierarchical_cache:
            logger.warning(
                "Hierarchical cache is disabled because of using diffusion LLM inference"
            )
            declare_resolution(
                server_args,
                "_handle_dllm_inference",
                enable_hierarchical_cache=False,
            )
        if cfg.enable_lmcache:
            logger.warning(
                "LMCache is disabled because of using diffusion LLM inference"
            )
            declare_resolution(
                server_args, "_handle_dllm_inference", enable_lmcache=False
            )
        if cfg.enable_flexkv:
            logger.warning(
                "FlexKV is disabled because of using diffusion LLM inference"
            )
            declare_resolution(
                server_args, "_handle_dllm_inference", enable_flexkv=False
            )

    if cfg.pp_size > 1 and not is_block_causal_or_buffer:
        logger.warning(
            "Pipeline parallelism is disabled for legacy diffusion LLM inference "
            "(enable --dllm-scheduler block_buffer or pp for PP>1)"
        )
        declare_resolution(
            server_args,
            "_handle_dllm_inference",
            pp_size=1,
        )

    if cfg.enable_lora:
        logger.warning("Currently LoRA is not supported by diffusion LLM inference.")
        declare_resolution(server_args, "_handle_dllm_inference", enable_lora=False)

    if cfg.disaggregation_mode != "null":
        logger.warning(
            "Currently disaggregation is not supported by diffusion LLM inference."
        )
        declare_resolution(
            server_args,
            "_handle_dllm_inference",
            disaggregation_mode="null",
        )

    if cfg.enable_mixed_chunk:
        logger.warning(
            "Mixed chunked prefill is disabled because of using diffusion LLM inference."
        )
        declare_resolution(
            server_args,
            "_handle_dllm_inference",
            enable_mixed_chunk=False,
        )
