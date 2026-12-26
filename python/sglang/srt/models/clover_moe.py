# SPDX-License-Identifier: Apache-2.0
"""Clover-35B-A3B model with Multi-Block BD-GDN Triton kernels and PP support."""

from __future__ import annotations

import os
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.clover_multiblock_gdn_triton import (
    clover_multiblock_gdn_triton,
    supports_clover_multiblock_gdn_triton,
)
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.kernels.ops.mamba.clover_multiblock_conv_triton import (
    clover_multiblock_conv_triton,
    supports_clover_multiblock_conv,
)
from sglang.kernels.ops.moe.clover_coreset_triton import (
    clover_block_coreset_triton,
    supports_clover_block_coreset_triton,
)
from sglang.srt.configs.clover_moe import CloverMoeConfig
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.layer_boundary import append_stages, declare_attn, declare_ffn
from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_QUANT_READOUT
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    ReplicatedParallelGroup,
    RowParallelLinear,
    resolve_linear_parallel_group,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import is_shared_experts_fusion_disabled
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.qwen2_moe import (
    Qwen2MoeSparseMoeBlock,
    num_fusable_qwen_shared_experts,
    qwen_shared_experts_fusion_disable_reason,
)
from sglang.srt.models.qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
    _fp8_tuple_input,
)
from sglang.srt.runtime_context import get_parallel, linear_attn_parallel_group
from sglang.srt.utils import is_cuda
from sglang.srt.utils.aiter import use_aiter

_is_cuda = is_cuda()

if _is_cuda:
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
        fused_qk_gemma_rmsnorm_rope_gate,
    )


def block_coreset(logits, block_size, top_k, top_p):
    if 0.0 < top_p < 1.0 and supports_clover_block_coreset_triton(
        logits, top_k=top_k, block_size=block_size
    ):
        return clover_block_coreset_triton(logits, block_size, top_k, top_p)
    return _block_coreset_reference(logits, block_size, top_k, top_p)


def _block_coreset_reference(logits, block_size, top_k, top_p):
    scores = logits.view(-1, block_size, logits.shape[-1]).float()
    ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :top_k]
    mass = scores.softmax(-1).gather(-1, ids)
    totals = torch.zeros_like(scores[:, 0])
    totals.scatter_add_(1, ids.flatten(1), mass.flatten(1))
    probs = totals / totals.sum(-1, keepdim=True).clamp_min(1e-9)
    order = probs.argsort(dim=-1, descending=True, stable=True)
    ordered = probs.gather(-1, order)
    keep = ordered.cumsum(-1) - ordered < top_p
    allowed = torch.zeros_like(keep).scatter(1, order, keep)
    return (
        logits.view_as(scores)
        .masked_fill(~allowed[:, None], -float("inf"))
        .view_as(logits)
    )


def _clover_stage_facts(config, layer_id, *, attn_read=NORM_QUANT_READOUT):
    return declare_attn(read=attn_read), declare_ffn(
        sparse=True, next_layer_sparse=True
    )


class CloverRouterGate(ReplicatedLinear):
    """Router gate that applies per-block coreset during diffusion preview."""

    def __init__(self, *args, top_k, top_p, **kwargs):
        super().__init__(*args, **kwargs)
        self.top_k = top_k
        self.top_p = top_p
        self.preview_block_size = None
        self.preview_block_mask: Optional[list[bool]] = None

    def forward(self, x):
        logits, bias = super().forward(x)
        blk_sz = self.preview_block_size
        if blk_sz is not None and x.shape[0] > 0 and x.shape[0] % blk_sz == 0:
            mask = self.preview_block_mask
            if mask is None or all(mask):
                logits = block_coreset(logits, blk_sz, self.top_k, self.top_p)
            elif any(mask):
                # Apply coreset only to ACTIVE preview blocks; keep TO_CACHE causal commit blocks unmasked.
                num_blocks = x.shape[0] // blk_sz
                preview_idx = [i for i in range(min(num_blocks, len(mask))) if mask[i]]
                if preview_idx:
                    logits_3d = logits.view(num_blocks, blk_sz, -1).clone()
                    idx_t = torch.tensor(preview_idx, dtype=torch.long, device=logits.device)
                    sel = logits_3d.index_select(0, idx_t).reshape(-1, logits.shape[-1])
                    sel = block_coreset(sel, blk_sz, self.top_k, self.top_p)
                    logits_3d.index_copy_(0, idx_t, sel.view(len(preview_idx), blk_sz, -1))
                    logits = logits_3d.view_as(logits)
        return logits, bias


class CloverSparseMoeBlock(Qwen2MoeSparseMoeBlock):
    """Sparse MoE with per-block coreset supporting Single-Block, Multi-Block, & PP."""

    def __init__(self, *, layer_id, config, quant_config=None, prefix="", **kwargs):
        coreset = config.moe_block_coreset_enabled
        super().__init__(
            layer_id=layer_id,
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            **kwargs,
        )
        self.clover_coreset = coreset
        self.default_block_size = int(getattr(config, "block_size", 32))
        if coreset:
            self.gate = CloverRouterGate(
                config.hidden_size,
                config.num_experts,
                bias=False,
                quant_config=None,
                prefix=add_prefix("gate", prefix),
                top_k=config.num_experts_per_tok,
                top_p=config.moe_block_coreset_top_p,
            )

    @property
    def supports_deferred_finalize(self) -> bool:
        return False

    def forward(self, hidden_states, forward_batch=None, defer_finalize=False):
        if not (
            self.clover_coreset
            and forward_batch is not None
            and forward_batch.forward_mode.is_dllm_extend()
            and not getattr(forward_batch, "dllm_is_pure_prefill", False)
        ):
            return super().forward(hidden_states, forward_batch, defer_finalize)
        # Under Clover AR-Verify preview, CloverPreviewInput carries the exact
        # per-request draft width (e.g. 4/8/16/32) so sub-block widths never
        # coalesce across adjacent requests. Under Multi-Block MBD and Horizontal
        # Async Block-PP, every token sequence is a multiple of dllm_block_size;
        # apply coreset only to ACTIVE preview blocks (never to TO_CACHE blocks).
        spec_info = getattr(forward_batch, "spec_info", None)
        raw_spec_width = getattr(spec_info, "num_tokens_per_req", None)
        spec_width = (
            int(raw_spec_width)
            if isinstance(raw_spec_width, int) and raw_spec_width > 0
            else 0
        )
        if spec_width > 0:
            blk_sz = spec_width
        else:
            blk_sz = int(
                getattr(forward_batch, "dllm_block_size", 0) or self.default_block_size
            )
        if blk_sz <= 0 or hidden_states.shape[0] % blk_sz != 0:
            blk_sz = hidden_states.shape[0] // max(1, forward_batch.batch_size)
        # Clover AR-Verify preview or CUDA-Graph-captured pure-ACTIVE path:
        # every block is ACTIVE preview.
        if spec_width > 0 or getattr(forward_batch, "can_run_decode_cuda_graph", False):
            self.gate.preview_block_size = blk_sz
            self.gate.preview_block_mask = None
            try:
                return super().forward(hidden_states, forward_batch, defer_finalize)
            finally:
                self.gate.preview_block_size = None
                self.gate.preview_block_mask = None
        to_cache_lens = getattr(forward_batch, "dllm_to_cache_lens_cpu", None)
        ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        preview_mask: Optional[list[bool]] = None
        if (
            to_cache_lens is not None
            and ext_lens is not None
            and any(tc > 0 for tc in to_cache_lens)
        ):
            preview_mask = []
            for el, tc in zip(ext_lens, to_cache_lens):
                n_blks = int(el) // blk_sz
                n_tc = min(n_blks, int(tc) // blk_sz)
                preview_mask.extend([False] * n_tc)
                preview_mask.extend([True] * (n_blks - n_tc))
            if not any(preview_mask):
                return super().forward(hidden_states, forward_batch, defer_finalize)
        self.gate.preview_block_size = blk_sz
        self.gate.preview_block_mask = preview_mask
        try:
            return super().forward(hidden_states, forward_batch, defer_finalize)
        finally:
            self.gate.preview_block_size = None
            self.gate.preview_block_mask = None


class CloverRadixLinearAttention(RadixLinearAttention):
    """Linear attention mixer supporting:
    - Clean causal prefill & TO_CACHE commit (via inherited GDN backend)
    - Multi-Block Zero-Write BD-GDN (Vertical fused in-register & Horizontal PP ring)
    """

    def _causal_commit_subset(
        self,
        backend,
        forward_batch: ForwardBatch,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        mixed_qkv_sub: torch.Tensor,
        a_sub: torch.Tensor,
        b_sub: torch.Tensor,
        commit_req_indices: list[int],
        commit_lens: list[int],
    ) -> torch.Tensor:
        """Causal Conv1D + Causal GDN commit for TO_CACHE blocks (updates states in-place)."""
        from sglang.srt.layers.attention.linear.gdn_backend import (
            causal_conv1d_fn,
            causal_conv1d_fn_triton,
        )

        device = mixed_qkv_sub.device
        req_idx_t = torch.tensor(commit_req_indices, dtype=torch.long, device=device)
        sub_cache_indices = cache_indices.index_select(0, req_idx_t)
        cu_list = [0]
        for ln in commit_lens:
            cu_list.append(cu_list[-1] + ln)
        sub_query_start_loc = torch.tensor(cu_list, dtype=torch.int32, device=device)

        if forward_batch.extend_prefix_lens is not None:
            sub_prefix_lens = forward_batch.extend_prefix_lens.index_select(0, req_idx_t)
            has_init = sub_prefix_lens > 0
        else:
            sub_prefix_lens = None
            has_init = torch.ones(len(commit_req_indices), dtype=torch.bool, device=device)
        retained = getattr(forward_batch, "retained_recurrent_state", None)
        if retained is not None:
            has_init = has_init | retained.index_select(0, req_idx_t)

        conv_fn = (
            causal_conv1d_fn_triton
            if not conv_states.is_contiguous()
            else causal_conv1d_fn
        )
        conv_out = conv_fn(
            mixed_qkv_sub.transpose(0, 1).contiguous(),
            self.conv_weights,
            self.bias,
            activation=self.activation,
            conv_states=conv_states,
            has_initial_state=has_init,
            cache_indices=sub_cache_indices,
            query_start_loc=sub_query_start_loc,
            seq_lens_cpu=commit_lens,
        ).transpose(0, 1)[: mixed_qkv_sub.shape[0]]

        query_c, key_c, value_c = backend._split_eager_qkv(self, conv_out)
        if backend.kernel_dispatcher.extend_kernel.defers_prefill_gates:
            g_c = beta_c = None
        else:
            g_c, beta_c = backend._prefill_gates(self, a_sub, b_sub)
        result = backend.kernel_dispatcher.extend(
            q=query_c,
            k=key_c,
            v=value_c,
            g=g_c,
            beta=beta_c,
            ssm_states=ssm_states,
            cache_indices=sub_cache_indices,
            query_start_loc=sub_query_start_loc,
            a=a_sub,
            b=b_sub,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            layer_id=self.layer_id,
            extend_prefix_lens=sub_prefix_lens,
        )
        return result[0]

    def _run_zero_write_preview(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        block_size: int,
        valid_mask: torch.Tensor,
        block_to_req: torch.Tensor,
        block_prev_blk: torch.Tensor,
        cu_blocks: Optional[torch.Tensor],
        frontier_conv_ring: Optional[torch.Tensor],
        frontier_ssm_ring: Optional[torch.Tensor],
        f_read_slot: Optional[torch.Tensor],
        f_write_slot: Optional[torch.Tensor],
        unmasked_roll_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = mixed_qkv.shape[0]
        if not supports_clover_multiblock_conv(
            mixed_qkv,
            conv_weights=self.conv_weights,
            block_size=block_size,
            activation=self.activation,
        ):
            raise RuntimeError(
                "Clover Multi-Block BD-GDN conv has no compatible kernel for this "
                "device/dtype/block_size."
            )

        total_blocks = seq_len // block_size
        roll_mbd = (
            os.environ.get("SGLANG_CLOVER_MBD_ROLL_STATE", "0") == "1"
            and cu_blocks is not None
            and total_blocks > cache_indices.numel()
        )
        need_causal_state_conv = frontier_ssm_ring is not None or roll_mbd

        # Official BD-GDN preview uses independent symmetric conv from clean conv state
        # so masked tokens in leading blocks never leak into trailing blocks' conv window.
        preview_prev_blk = (
            torch.full_like(block_prev_blk, -1)
            if (roll_mbd and frontier_conv_ring is None)
            else block_prev_blk
        )

        # Prefix-Contiguous Causal State Rolling (PCSR):
        # Official Clover commits causal SSM states using left-only causal conv
        # (never symmetric conv_right!). When rolling transient SSM state across
        # concurrent ACTIVE blocks, fuse BOTH symmetric preview conv and causal
        # state conv into ONE dual-output Conv1D kernel launch and roll ONLY the
        # contiguous unmasked prefix of each block (cumprod).
        state_key: Optional[torch.Tensor] = None
        state_value: Optional[torch.Tensor] = None
        if need_causal_state_conv:
            if unmasked_roll_mask is not None:
                blk_unmasked = unmasked_roll_mask.view(total_blocks, block_size)
                prefix_unmasked = (
                    torch.cumprod(blk_unmasked.to(torch.int32), dim=1)
                    .to(torch.bool)
                    .view(seq_len)
                )
                blk_all_clean = blk_unmasked.all(dim=1)
                safe_prev = torch.where(
                    (block_prev_blk >= 0)
                    & blk_all_clean[block_prev_blk.clamp_min(0)],
                    block_prev_blk,
                    torch.full_like(block_prev_blk, -1),
                )
            else:
                prefix_unmasked = None
                safe_prev = block_prev_blk

            conv_out, state_conv_out = clover_multiblock_conv_triton(
                mixed_qkv,
                clean_conv_states=conv_states,
                cache_indices=cache_indices,
                conv_weights=self.conv_weights,
                bias=self.bias,
                activation=self.activation,
                block_size=block_size,
                active_valid_mask=valid_mask,
                block_to_req=block_to_req,
                block_prev_blk=preview_prev_blk,
                frontier_conv_ring=frontier_conv_ring,
                frontier_read_slot=f_read_slot,
                frontier_write_slot=f_write_slot,
                conv_mode="independent_symmetric",
                conv_right_weight=self.conv_right_weight,
                return_causal_out=True,
                causal_block_prev_blk=safe_prev,
            )
            _, state_key, state_value = torch.split(
                state_conv_out, [self.q_dim, self.k_dim, self.v_dim], dim=-1
            )
            state_key = state_key.view(1, seq_len, self.num_k_heads, self.head_k_dim)
            state_value = state_value.view(
                1, seq_len, self.num_v_heads, self.head_v_dim
            )

            g, beta = fused_gdn_gating(self.A_log, a, b, self.dt_bias)
            if prefix_unmasked is not None:
                m_f = prefix_unmasked.to(g.dtype)[:, None]
                g = g * m_f
                beta = beta * m_f
        else:
            conv_out = clover_multiblock_conv_triton(
                mixed_qkv,
                clean_conv_states=conv_states,
                cache_indices=cache_indices,
                conv_weights=self.conv_weights,
                bias=self.bias,
                activation=self.activation,
                block_size=block_size,
                active_valid_mask=valid_mask,
                block_to_req=block_to_req,
                block_prev_blk=preview_prev_blk,
                frontier_conv_ring=frontier_conv_ring,
                frontier_read_slot=f_read_slot,
                frontier_write_slot=f_write_slot,
                conv_mode="independent_symmetric",
                conv_right_weight=self.conv_right_weight,
            )
            g, beta = None, None

        query, key, value = torch.split(
            conv_out, [self.q_dim, self.k_dim, self.v_dim], dim=-1
        )
        query = query.view(1, seq_len, self.num_q_heads, self.head_q_dim)
        key = key.view(1, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(1, seq_len, self.num_v_heads, self.head_v_dim)

        if not supports_clover_multiblock_gdn_triton(
            query, key, value, block_size=block_size
        ):
            raise RuntimeError(
                "Clover Multi-Block BD-GDN has no compatible kernel for this "
                "device/dtype/shape."
            )

        return clover_multiblock_gdn_triton(
            query,
            key,
            value,
            state_key=state_key,
            state_value=state_value,
            g=g,
            beta=beta,
            clean_ssm_states=ssm_states,
            cache_indices=cache_indices,
            active_valid_mask=valid_mask,
            block_size=block_size,
            scale=self.head_k_dim**-0.5,
            softmax_logit_scale=self.bd_softmax_logit_scale,
            softmax_history_bias=self.bd_softmax_history_bias,
            softmax_history_c=self.bd_softmax_history_c,
            softmax_reference_block_size=32.0,
            cu_blocks=cu_blocks,
            frontier_ssm_ring=frontier_ssm_ring,
            block_to_req=block_to_req,
            frontier_read_slot=f_read_slot,
            frontier_write_slot=f_write_slot,
        )

    def forward(self, forward_batch: ForwardBatch, mixed_qkv, a, b):
        # Pure prefill or non-dLLM forward commits cleanly via standard causal GDN.
        if not forward_batch.forward_mode.is_dllm_extend() or getattr(
            forward_batch, "dllm_is_pure_prefill", False
        ):
            return super().forward(forward_batch, mixed_qkv, a, b)

        backend = get_attn_backend().linear_attn_backend
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]
        device = mixed_qkv.device
        cache_indices = backend.forward_metadata.mamba_cache_indices
        cache = backend.state_layer_cache(self.layer_id)
        conv_states = cache.conv[0]
        ssm_states = cache.temporal

        # CUDA-Graph-captured zero-write pure-ACTIVE BD-GDN preview fast path:
        # uses static backend-owned metadata tensors (zero .tolist() syncs, zero H2D).
        cg_b2r = getattr(backend.forward_metadata, "clover_cg_block_to_req", None)
        if (
            getattr(forward_batch, "can_run_decode_cuda_graph", False)
            and cg_b2r is not None
        ):
            cg_blk = int(getattr(backend.forward_metadata, "clover_cg_block_size", 32))
            return self._run_zero_write_preview(
                mixed_qkv,
                a,
                b,
                conv_states,
                ssm_states,
                cache_indices,
                cg_blk,
                backend.forward_metadata.clover_cg_valid_mask,
                cg_b2r,
                backend.forward_metadata.clover_cg_block_prev_blk,
                backend.forward_metadata.clover_cg_cu_blocks,
                None,
                None,
                None,
                None,
                unmasked_roll_mask=None,
            )

        # Clover AR-Verify eager R=1 preview fast path (CloverPreviewInput, no
        # server_args.dllm_algorithm): zero .tolist() syncs, directly routes R=1
        # to our SM80+ clover_multiblock_conv_triton + clover_multiblock_gdn_triton.
        spec_info = getattr(forward_batch, "spec_info", None)
        raw_spec_width = getattr(spec_info, "num_tokens_per_req", None)
        spec_width = (
            int(raw_spec_width)
            if isinstance(raw_spec_width, int) and raw_spec_width > 0
            else 0
        )
        if spec_width > 0:
            num_reqs = seq_len // spec_width
            cache_key = ("clover_spec", seq_len, spec_width)
            cached = getattr(forward_batch, "_clover_preview_meta_cache", None)
            if cached is not None and cached[0] == cache_key:
                cu_blocks, block_to_req, block_prev_blk, valid_mask = cached[1]
            else:
                cu_blocks = torch.arange(
                    num_reqs + 1, dtype=torch.int32, device=device
                )
                block_to_req = torch.arange(
                    num_reqs, dtype=torch.int32, device=device
                )
                block_prev_blk = torch.full(
                    (num_reqs,), -1, dtype=torch.int32, device=device
                )
                valid_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
                forward_batch._clover_preview_meta_cache = (
                    cache_key,
                    (cu_blocks, block_to_req, block_prev_blk, valid_mask),
                )
            return self._run_zero_write_preview(
                mixed_qkv,
                a,
                b,
                conv_states,
                ssm_states,
                cache_indices[:num_reqs],
                spec_width,
                valid_mask,
                block_to_req,
                block_prev_blk,
                cu_blocks,
                None,
                None,
                None,
                None,
                unmasked_roll_mask=None,
            )

        block_size = int(getattr(forward_batch, "dllm_block_size", 0) or 0)
        if block_size <= 0:
            block_size = seq_len // max(1, forward_batch.batch_size)

        extend_lens = forward_batch.extend_seq_lens_cpu
        if extend_lens is None:
            extend_lens = forward_batch.extend_seq_lens.tolist()
        extend_lens = [int(el) for el in extend_lens]

        to_cache_lens = getattr(forward_batch, "dllm_to_cache_lens_cpu", None)
        if to_cache_lens is not None:
            to_cache_lens = [min(int(tc), el) for tc, el in zip(to_cache_lens, extend_lens)]
            total_to_cache = sum(to_cache_lens)
            # Fast path 1: 100% TO_CACHE commit step (e.g. buf=1 commit step) ->
            # exact standard causal Conv1D + GDN commit!
            if total_to_cache == seq_len and seq_len > 0:
                return super().forward(forward_batch, mixed_qkv, a, b)
            # Mixed path: split leading TO_CACHE causal commit from trailing ACTIVE preview
            # so preview immediately sees the newly committed clean_conv/clean_ssm states.
            if total_to_cache > 0:
                out_full = torch.empty(
                    (1, seq_len, self.num_v_heads, self.head_v_dim),
                    dtype=mixed_qkv.dtype,
                    device=device,
                )
                commit_slices: list[tuple[int, int]] = []
                commit_req_indices: list[int] = []
                commit_lens_nonzero: list[int] = []

                preview_slices: list[tuple[int, int]] = []
                preview_req_indices: list[int] = []
                preview_blk_counts: list[int] = []
                preview_valid_toks: list[int] = []

                valid_lens_t = getattr(forward_batch, "dllm_valid_extend_lens", None)
                valid_lens_list = (
                    [int(x) for x in valid_lens_t.tolist()]
                    if valid_lens_t is not None
                    else extend_lens
                )

                offset = 0
                for req_i, (el, tc, vl) in enumerate(
                    zip(extend_lens, to_cache_lens, valid_lens_list)
                ):
                    if tc > 0:
                        commit_slices.append((offset, offset + tc))
                        commit_req_indices.append(req_i)
                        commit_lens_nonzero.append(tc)
                    rem = el - tc
                    if rem > 0:
                        preview_slices.append((offset + tc, offset + el))
                        preview_req_indices.append(req_i)
                        preview_blk_counts.append(rem // block_size)
                        preview_valid_toks.append(max(0, min(rem, vl - tc)))
                    offset += el

                # Phase 1: Causal commit of TO_CACHE blocks -> updates conv_states & ssm_states in-place
                commit_qkv = torch.cat([mixed_qkv[s:e] for s, e in commit_slices], dim=0)
                commit_a = torch.cat([a[s:e] for s, e in commit_slices], dim=0)
                commit_b = torch.cat([b[s:e] for s, e in commit_slices], dim=0)
                commit_out = self._causal_commit_subset(
                    backend,
                    forward_batch,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    commit_qkv,
                    commit_a,
                    commit_b,
                    commit_req_indices,
                    commit_lens_nonzero,
                )
                c_pos = 0
                for s, e in commit_slices:
                    ln = e - s
                    out_full[:, s:e] = commit_out[:, c_pos : c_pos + ln]
                    c_pos += ln

                # Phase 2: Zero-Write preview of remaining ACTIVE/DUMMY blocks
                if preview_slices:
                    p_qkv = torch.cat([mixed_qkv[s:e] for s, e in preview_slices], dim=0)
                    p_a = torch.cat([a[s:e] for s, e in preview_slices], dim=0)
                    p_b = torch.cat([b[s:e] for s, e in preview_slices], dim=0)
                    p_req_t = torch.tensor(
                        preview_req_indices, dtype=torch.long, device=device
                    )
                    p_cache_idx = cache_indices.index_select(0, p_req_t)
                    cu_list = [0]
                    b2r: list[int] = []
                    prev_list: list[int] = []
                    roll_conv = os.environ.get("SGLANG_CLOVER_MBD_ROLL_STATE", "0") == "1"
                    for local_req_i, cnt in enumerate(preview_blk_counts):
                        base = cu_list[-1]
                        for lb in range(cnt):
                            b2r.append(local_req_i)
                            prev_list.append(base + lb - 1 if (roll_conv and lb > 0) else -1)
                        cu_list.append(base + cnt)
                    p_valid = torch.zeros(
                        p_qkv.shape[0], dtype=torch.bool, device=device
                    )
                    pt = 0
                    for cnt, vtok in zip(preview_blk_counts, preview_valid_toks):
                        ln = cnt * block_size
                        if vtok > 0:
                            p_valid[pt : pt + min(ln, vtok)] = True
                        pt += ln
                    mask_id = getattr(self, "mask_token_id", 151669)
                    p_ids = torch.cat(
                        [forward_batch.input_ids[s:e] for s, e in preview_slices], dim=0
                    )
                    p_unmasked = p_valid & (p_ids != mask_id)
                    p_out = self._run_zero_write_preview(
                        p_qkv,
                        p_a,
                        p_b,
                        conv_states,
                        ssm_states,
                        p_cache_idx,
                        block_size,
                        p_valid,
                        torch.tensor(b2r, dtype=torch.int32, device=device),
                        torch.tensor(prev_list, dtype=torch.int32, device=device),
                        torch.tensor(cu_list, dtype=torch.int32, device=device),
                        None,
                        None,
                        None,
                        None,
                        unmasked_roll_mask=p_unmasked,
                    )
                    p_pos = 0
                    for s, e in preview_slices:
                        ln = e - s
                        out_full[:, s:e] = p_out[:, p_pos : p_pos + ln]
                        p_pos += ln
                return out_full

        # Fast path 2: Pure ACTIVE preview (or Horizontal Async Block-PP)
        pp_meta = getattr(forward_batch, "dllm_pp_block_meta", None)
        frontier_ssm_ring = None
        frontier_conv_ring = None
        if pp_meta is not None and hasattr(backend, "get_frontier_ring_tensors"):
            frontier_ssm_ring, frontier_conv_ring = backend.get_frontier_ring_tensors(
                self.layer_id
            )

        if pp_meta is not None and frontier_ssm_ring is not None:
            block_to_req = pp_meta.block_to_req
            block_prev_blk = pp_meta.block_prev_blk
            f_read_slot = pp_meta.frontier_read_slot
            f_write_slot = pp_meta.frontier_write_slot
            cu_blocks = None
            valid_mask = (
                pp_meta.active_valid_mask
                if pp_meta.active_valid_mask is not None
                else torch.ones(seq_len, dtype=torch.bool, device=device)
            )
            mask_id = getattr(self, "mask_token_id", 151669)
            unmasked_roll = valid_mask & (forward_batch.input_ids[:seq_len] != mask_id)
        else:
            # Cache non-CG preview metadata ONCE per ForwardBatch and reuse across
            # all 30 linear layers (eliminates 90 H2D copies + 30 .tolist() syncs/step).
            cache_key = (seq_len, block_size)
            cached = getattr(forward_batch, "_clover_preview_meta_cache", None)
            if cached is not None and cached[0] == cache_key:
                cu_blocks, block_to_req, block_prev_blk, valid_mask, unmasked_roll = cached[1]
            else:
                blk_counts = [el // block_size for el in extend_lens]
                cu_list = [0]
                b2r = []
                prev_list = []
                roll_conv = os.environ.get("SGLANG_CLOVER_MBD_ROLL_STATE", "0") == "1"
                for req_i, cnt in enumerate(blk_counts):
                    base = cu_list[-1]
                    for lb in range(cnt):
                        b2r.append(req_i)
                        prev_list.append(base + lb - 1 if (roll_conv and lb > 0) else -1)
                    cu_list.append(base + cnt)
                cu_blocks = torch.tensor(cu_list, dtype=torch.int32, device=device)
                block_to_req = torch.tensor(b2r, dtype=torch.int32, device=device)
                block_prev_blk = torch.tensor(prev_list, dtype=torch.int32, device=device)
                valid_lens = getattr(forward_batch, "dllm_valid_extend_lens", None)
                if valid_lens is not None:
                    valid_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
                    pt = 0
                    for el, vl in zip(extend_lens, valid_lens.tolist()):
                        valid_mask[pt : pt + min(int(el), int(vl))] = True
                        pt += int(el)
                else:
                    valid_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
                mask_id = getattr(self, "mask_token_id", 151669)
                unmasked_roll = valid_mask & (forward_batch.input_ids[:seq_len] != mask_id)
                forward_batch._clover_preview_meta_cache = (
                    cache_key,
                    (cu_blocks, block_to_req, block_prev_blk, valid_mask, unmasked_roll),
                )
            f_read_slot = None
            f_write_slot = None

        return self._run_zero_write_preview(
            mixed_qkv,
            a,
            b,
            conv_states,
            ssm_states,
            cache_indices,
            block_size,
            valid_mask,
            block_to_req,
            block_prev_blk,
            cu_blocks,
            frontier_conv_ring,
            frontier_ssm_ring,
            f_read_slot,
            f_write_slot,
            unmasked_roll_mask=unmasked_roll,
        )


class CloverGatedDeltaNet(Qwen3_5GatedDeltaNet):
    def __init__(self, config, layer_id, quant_config=None, alt_stream=None, prefix=""):
        super().__init__(config, layer_id, quant_config, alt_stream, prefix)
        causal_attn = self.attn
        self.attn = CloverRadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=causal_attn.num_q_heads,
            num_k_heads=causal_attn.num_k_heads,
            num_v_heads=causal_attn.num_v_heads,
            head_q_dim=causal_attn.head_q_dim,
            head_k_dim=causal_attn.head_k_dim,
            head_v_dim=causal_attn.head_v_dim,
            conv_weights=causal_attn.conv_weights,
            bias=causal_attn.bias,
            activation=causal_attn.activation,
            A_log=causal_attn.A_log,
            dt_bias=causal_attn.dt_bias,
        )
        parallel_group = linear_attn_parallel_group()
        self.conv_right_weight = nn.Parameter(
            torch.empty(
                self.conv_dim // self.attn_tp_size, 1, self.conv_kernel_size - 1
            )
        )
        self._override_weight_loader(
            self.conv_right_weight, self.conv1d.weight.weight_loader
        )
        for name, value in (
            ("bd_softmax_logit_scale", 10.0),
            ("bd_softmax_history_bias", 5.0),
            ("bd_softmax_history_c", 1.0),
        ):
            param = nn.Parameter(
                torch.full((self.num_v_heads // self.attn_tp_size,), value)
            )
            set_weight_attrs(
                param,
                {
                    "weight_loader": sharded_weight_loader(
                        0, parallel_group=parallel_group
                    )
                },
            )
            setattr(self, name, param)
            object.__setattr__(self.attn, name, param)
        object.__setattr__(self.attn, "conv_right_weight", self.conv_right_weight)


def _build_moe(config, layer_id, quant_config, prefix, alt_stream):
    return CloverSparseMoeBlock(
        layer_id=layer_id,
        config=config,
        quant_config=quant_config,
        alt_stream=(
            alt_stream if (_is_cuda or is_shared_experts_fusion_disabled()) else None
        ),
        prefix=add_prefix("mlp", prefix),
        reduce_results=False,
    )


def _build_stages(config, layer_id, input_layernorm, post_attention_layernorm):
    attn, ffn = _clover_stage_facts(config, layer_id)
    return append_stages(
        (attn, input_layernorm, {"fusions": None}),
        (ffn, post_attention_layernorm, {"fusions": None}),
    )


class CloverLinearDecoderLayer(nn.Module):
    """GatedDeltaNet mixer plus sparse MoE."""

    stage_facts = staticmethod(_clover_stage_facts)

    def __init__(
        self,
        config: CloverMoeConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.linear_attn = CloverGatedDeltaNet(
            config, layer_id, quant_config, alt_stream, prefix
        )
        self.mlp = _build_moe(
            config,
            layer_id,
            quant_config,
            prefix.replace(".linear_attn", ""),
            alt_stream,
        )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attn_boundary, self.ffn_boundary = _build_stages(
            config, layer_id, self.input_layernorm, self.post_attention_layernorm
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        captured_last_layer_outputs=None,
    ) -> torch.Tensor:
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture_gathered=captured_last_layer_outputs
        )
        if not forward_batch.forward_mode.is_idle() and hidden_states.shape[0] > 0:
            hidden_states = self.linear_attn(hidden_states, forward_batch)
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states, forward_batch)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class CloverAttentionDecoderLayer(nn.Module):
    """Gated full attention plus sparse MoE.

    In dLLM extend mode, routes through ``self.attn_preview`` (``ENCODER_ONLY``),
    engaging our Milestone A native Block-Causal + GQA-Grouped Triton attention
    and Zero-Write Active KV automatically.
    """

    stage_facts = staticmethod(_clover_stage_facts)

    def __init__(
        self,
        config: CloverMoeConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        attn_tp_size = get_parallel().attn_tp_size
        kv_parallel_group = ReplicatedParallelGroup(
            "attn_tp", get_parallel().attn_dcp_size
        )
        _, kv_tp_size = resolve_linear_parallel_group(kv_parallel_group)
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        assert total_num_heads % attn_tp_size == 0
        self.num_heads = total_num_heads // attn_tp_size
        self.num_kv_heads = max(1, total_num_kv_heads // kv_tp_size)
        self.head_dim = config.head_dim or (config.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.attn_output_gate = config.attn_output_gate

        rope_theta, rope_scaling = get_rope_config(config)
        if rope_scaling and not ("rope_type" in rope_scaling or "type" in rope_scaling):
            rope_scaling = None
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_scaling=rope_scaling,
            base=rope_theta,
            partial_rotary_factor=config.partial_rotary_factor,
            is_neox_style=True,
            dtype=torch.get_default_dtype(),
        )
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            total_num_heads * (1 + self.attn_output_gate),
            total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            kv_parallel_group=kv_parallel_group,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            parallel_group="attn_tp",
            prefix=add_prefix("o_proj", prefix),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        attn_kwargs = dict(
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=f"{prefix}.attn",
            quant_config=quant_config,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            attn_type=AttentionType.DECODER,
            **attn_kwargs,
        )
        self.attn_preview = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            attn_type=AttentionType.ENCODER_ONLY,
            **attn_kwargs,
        )

        self.mlp = _build_moe(
            config,
            layer_id,
            quant_config,
            prefix.replace(".self_attn", ""),
            alt_stream,
        )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attn_boundary, self.ffn_boundary = _build_stages(
            config, layer_id, self.input_layernorm, self.post_attention_layernorm
        )

    def _prepare_qkv_gate(self, *, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q_width = self.q_size * (1 + self.attn_output_gate)
        q_gate, k, v = qkv.split([q_width, self.kv_size, self.kv_size], dim=-1)
        if _is_cuda:
            q, k, gate = fused_qk_gemma_rmsnorm_rope_gate(
                q_gate,
                k,
                self.q_norm.weight.data,
                self.k_norm.weight.data,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.q_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_emb.rotary_dim,
                has_gate=self.attn_output_gate,
                mrope_axis_map=(
                    self.rotary_emb.axis_map if positions.dim() == 2 else None
                ),
            )
            seq_len = hidden_states.shape[0]
            q, k = q.view(seq_len, -1), k.view(seq_len, -1)
            gate = gate.view(seq_len, -1) if gate is not None else None
            return q, k, v, gate

        gate = None
        if self.attn_output_gate:
            q_gate = q_gate.view(*q_gate.shape[:-1], self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(*q.shape[:-2], -1)
        else:
            q = q_gate
        q = self.q_norm(q.reshape(-1, self.head_dim)).view(q.shape)
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate

    def self_attention(self, positions, hidden_states, forward_batch):
        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions, hidden_states=hidden_states
        )
        if getattr(forward_batch, "can_run_decode_cuda_graph", False) and (
            forward_batch.forward_mode.is_dllm_extend()
        ):
            is_preview = True
        else:
            is_preview = (
                forward_batch.forward_mode.is_dllm_extend()
                and not getattr(forward_batch, "dllm_is_pure_prefill", False)
            )
            if is_preview:
                to_cache_lens = getattr(forward_batch, "dllm_to_cache_lens_cpu", None)
                ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                if (
                    to_cache_lens is not None
                    and ext_lens is not None
                    and len(to_cache_lens) == len(ext_lens)
                    and all(int(tc) >= int(el) for tc, el in zip(to_cache_lens, ext_lens))
                ):
                    # Pure TO_CACHE commit step (e.g. buf=1) -> exact causal full-attention!
                    is_preview = False
        attn = self.attn_preview if is_preview else self.attn
        attn_output = attn(q, k, v, forward_batch)
        if self.attn_output_gate:
            if _fp8_tuple_input(self.o_proj, attn_output.shape[0]):
                attn_output = fused_sigmoid_mul(attn_output, gate, quant=True)
            else:
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        captured_last_layer_outputs=None,
    ) -> torch.Tensor:
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture_gathered=captured_last_layer_outputs
        )
        if not forward_batch.forward_mode.is_idle() and hidden_states.shape[0] > 0:
            hidden_states = self.self_attention(positions, hidden_states, forward_batch)
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states, forward_batch)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class CloverMoeModel(Qwen3_5MoeForCausalLM):
    decoder_layer_types = {
        "linear_attention": CloverLinearDecoderLayer,
        "attention": CloverAttentionDecoderLayer,
    }


class CloverMoeModelLM(nn.Module):
    fall_back_to_pt_during_load = False
    shared_experts_appended_by_layer = True

    @staticmethod
    def shared_experts_fusion_disable_reason(
        hf_config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
    ) -> Optional[str]:
        if use_aiter() and hf_config.moe_block_coreset_enabled:
            return "Clover MoE: AITER fused router skips CloverRouterGate coreset."
        return qwen_shared_experts_fusion_disable_reason(
            hf_config, quant_config, fuses_on_cuda=False
        )

    @staticmethod
    def num_fusable_shared_experts(hf_config: PretrainedConfig) -> int:
        if use_aiter() and hf_config.moe_block_coreset_enabled:
            return 0
        return num_fusable_qwen_shared_experts(hf_config, fuses_on_cuda=False)

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        text_config = config
        self.config = text_config
        self.pp_group = get_parallel().pp_group

        self.model = CloverMoeModel(
            text_config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        if self.pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                text_config.vocab_size,
                text_config.hidden_size,
                quant_config=quant_config,
                org_num_embeddings=text_config.vocab_size,
                prefix=add_prefix("lm_head", prefix),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
            self.logits_processor = LogitsProcessor(text_config, return_full_logits=True)
        else:
            self.lm_head = None
            self.logits_processor = None
        self.num_fused_shared_experts = self.model.num_fused_shared_experts
        self.enable_shared_expert_fusion = self.model.enable_shared_expert_fusion

    @property
    def start_layer(self) -> int:
        return self.model.start_layer

    @property
    def end_layer(self) -> int:
        return self.model.end_layer

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if not self.pp_group.is_last_rank:
            return hidden_states
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_mapping = (
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("in_proj_qkvz", "in_proj_qkv", (0, 1, 2)),
            ("in_proj_qkvz", "in_proj_z", 3),
            ("in_proj_ba", "in_proj_b", 0),
            ("in_proj_ba", "in_proj_a", 1),
        )
        expert_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts + self.num_fused_shared_experts,
        )
        params = dict(self.named_parameters())
        loaded = set()
        loaded_shards = {}
        pp_group = getattr(self, "pp_group", None)
        is_pp = pp_group is not None and not (
            pp_group.is_first_rank and pp_group.is_last_rank
        )

        def load_expert(name, weight, expert_id, shard_id):
            if name not in params:
                if is_pp:
                    return
                raise ValueError(f"Unexpected Clover expert weight: {name}")
            param = params[name]
            param.weight_loader(
                param, weight, name, shard_id=shard_id, expert_id=expert_id
            )
            loaded.add(name)
            loaded_shards.setdefault(name, set()).add((expert_id, shard_id))

        for source_name, weight in weights:
            if source_name.endswith(".rotary_emb.inv_freq"):
                continue
            name = source_name.replace("model.language_model.", "model.")
            name = name.replace(".self_attn.", ".")
            if self.enable_shared_expert_fusion and "mlp.shared_expert." in name:
                name = name.replace(
                    "mlp.shared_expert.",
                    f"mlp.experts.{self.config.num_experts}.",
                )
            if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                if weight.shape[0] != self.config.num_experts:
                    raise ValueError(
                        f"Wrong expert count in Clover weight {source_name}"
                    )
                if name.endswith(".gate_up_proj"):
                    name = name.replace("experts.gate_up_proj", "experts.w13_weight")
                    gate, up = weight.chunk(2, dim=-2)
                    shards = (("w1", gate), ("w3", up))
                else:
                    name = name.replace("experts.down_proj", "experts.w2_weight")
                    shards = (("w2", weight),)
                if is_pp and name not in params:
                    continue
                for shard_id, shard in shards:
                    for expert_id in range(self.config.num_experts):
                        load_expert(name, shard[expert_id], expert_id, shard_id)
                continue

            if ".experts." in name:
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name in name:
                        name = name.replace(weight_name, param_name)
                        load_expert(name, weight, expert_id, shard_id)
                        break
                else:
                    if not is_pp:
                        raise ValueError(f"Unexpected Clover expert weight: {source_name}")
                continue

            for param_name, weight_name, shard_id in stacked_mapping:
                if f".{weight_name}." in name:
                    name = name.replace(f".{weight_name}.", f".{param_name}.")
                    if name not in params:
                        if is_pp:
                            break
                        raise ValueError(f"Unexpected Clover weight: {source_name}")
                    param = params[name]
                    param.weight_loader(param, weight, shard_id)
                    loaded.add(name)
                    shards = shard_id if isinstance(shard_id, tuple) else (shard_id,)
                    loaded_shards.setdefault(name, set()).update(shards)
                    break
            else:
                if name not in params:
                    if is_pp:
                        continue
                    raise ValueError(f"Unexpected Clover weight: {source_name}")
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)

        missing = sorted(params.keys() - loaded)
        for name, shards in loaded_shards.items():
            if name.endswith(".experts.w13_weight"):
                expected = {
                    (i, s)
                    for i in range(
                        self.config.num_experts + self.num_fused_shared_experts
                    )
                    for s in ("w1", "w3")
                }
            elif name.endswith(".experts.w2_weight"):
                expected = {
                    (i, "w2")
                    for i in range(
                        self.config.num_experts + self.num_fused_shared_experts
                    )
                }
            else:
                projection = name.rsplit(".", 2)[-2]
                expected = {
                    "qkv_proj": {"q", "k", "v"},
                    "gate_up_proj": {0, 1},
                    "in_proj_qkvz": {0, 1, 2, 3},
                    "in_proj_ba": {0, 1},
                }[projection]
            if shards != expected:
                missing.append(f"{name} (missing shards: {expected - shards})")
        if missing:
            raise ValueError("Missing Clover weights: " + ", ".join(missing))

        for module in self.modules():
            if isinstance(module, CloverGatedDeltaNet):
                module.finalize_fused_in_proj()
        return loaded

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_embed_and_head(self):
        return (
            self.model.embed_tokens.weight if self.pp_group.is_first_rank else None,
            self.lm_head.weight if self.pp_group.is_last_rank else None,
        )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return Qwen3_5MoeForConditionalGeneration.get_model_config_for_expert_location(
            config
        )


EntryClass = CloverMoeModelLM
