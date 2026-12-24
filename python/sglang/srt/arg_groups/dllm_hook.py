# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for diffusion-LM inference."""

from __future__ import annotations

import logging
import os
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
        updated_cg = cfg.cuda_graph_config
        cg_changed = False
        if updated_cg.prefill.backend != Backend.DISABLED:
            logger.warning(
                "Prefill CUDA graph is disabled for the experimental dLLM block-causal / Block Buffer path "
                "(fixed-shape decode block CUDA graphs remain enabled unless --disable-cuda-graph is set)"
            )
            updated_cg = with_phase(
                updated_cg, Phase.PREFILL, backend=Backend.DISABLED
            )
            cg_changed = True
        if updated_cg.decode.backend != Backend.DISABLED:
            # Each block-buffer decode request carries R*B tokens (e.g. 128), so
            # full-vocab lm_head logits during graph capture scale with bs * R * B.
            # Cap BOTH decode.max_bs AND decode.bs (get_batch_sizes_to_capture
            # reads decode.bs directly) to avoid OOM at bs=256.
            cur_max_bs = updated_cg.decode.max_bs
            env_cap_bs = int(os.environ.get("SGLANG_DLLM_CG_MAX_BS", "0") or 0)
            pp_sz = int(getattr(cfg, "pp_size", 1) or 1)
            is_horiz_pp = (
                getattr(cfg, "dllm_scheduler", "legacy") == "pp"
                and int(getattr(cfg, "dllm_block_buffer_size", 0) or 0) > 1
                and pp_sz > 1
                and os.environ.get("SGLANG_DLLM_HORIZONTAL_PP", "0") == "1"
            )
            default_cap = max(64, pp_sz * 16) if is_horiz_pp else max(16, pp_sz * 4)
            cap_bs = max(default_cap, env_cap_bs)
            cur_bs = list(updated_cg.decode.bs or [1, 2, 4, 8, 16])
            capped_bs = [b for b in cur_bs if b <= cap_bs] or [cap_bs]
            if cur_max_bs is None or cur_max_bs > cap_bs or cur_bs != capped_bs:
                updated_cg = with_phase(
                    updated_cg, Phase.DECODE, max_bs=cap_bs, bs=capped_bs
                )
                cg_changed = True
        if cg_changed:
            declare_resolution(
                server_args,
                "_handle_dllm_inference",
                cuda_graph_config=updated_cg,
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
