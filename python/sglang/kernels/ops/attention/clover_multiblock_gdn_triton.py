# SPDX-License-Identifier: Apache-2.0
"""Multi-Block BD-GDN (Block-Diffusion Gated DeltaNet) Triton Kernel Suite.

Implements two complementary Zero-Write Triton kernels for Clover-35B-A3B:
1. ``_clover_multiblock_gdn_vertical_kernel`` (Vertical Multi-Block MBD):
   Loads ``clean_ssm_states[slot]`` ONCE into registers per (req, v_head, v_tile)
   and loops over all R active blocks [b0, b1, ..., b_{R-1}], computing BD-GDN
   block-local softmax + calibrated history readout and rolling the transient
   SSM state forward in-register via exact B x B WY Delta-Rule nilpotent doubling
   ``(I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)(I + M^{16})``.
   Zero HBM state writes during ACTIVE denoising!
2. ``_clover_block_pp_gdn_kernel`` (Horizontal Async Block-PP):
   Each scheduled block reads either ``clean_ssm_states`` (leading block b0) or
   the stage-local transient ``frontier_ssm_ring`` (trailing blocks b1..),
   computes BD-GDN readout, and optionally rolls the transient SSM state into
   ``frontier_ssm_ring[write_slot]`` for the next micro-step — never mutating
   ``clean_ssm_states`` and transferring zero SSM state across GPUs.

Supports SM80 (A100), SM86/89 (RTX 3090/4090), SM90 (H100/H200), SM100 (B200).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _wy_delta_rule_step(
    state_kv,  # [BLOCK_K, BLOCK_V] fp32 (transposed S^T)
    k_norm,  # [BLOCK_T, BLOCK_K] fp32 (L2-normalized keys)
    v_mat,  # [BLOCK_T, BLOCK_V] fp32
    g_vec,  # [BLOCK_T] fp32 (log-decay <= 0, 0 for inactive tokens)
    beta_vec,  # [BLOCK_T] fp32 (in [0, 1], 0 for inactive tokens)
    BLOCK_T: tl.constexpr,
):
    """Exact in-register WY Delta-Rule chunk update for B <= 32 tokens.

    Computes the exact final state after sequentially applying:
        H_t = exp(g_t) H_{t-1} + beta_t k_t (v_t^T - exp(g_t) k_t^T H_{t-1})
    for t = 0 .. BLOCK_T - 1, where inactive tokens have g_t = 0, beta_t = 0.
    """
    offs_t = tl.arange(0, BLOCK_T)
    # Inclusive prefix sum of log-decay g: G[t] = sum_{j=0..t} g[j]
    g_cum = tl.cumsum(g_vec, axis=0)
    # G_last = G[BLOCK_T - 1] = sum of all g_vec in block
    g_last = tl.sum(g_vec, axis=0)

    # Strictly lower-triangular mask: t > s
    strict_lower = offs_t[:, None] > offs_t[None, :]
    g_diff = tl.where(strict_lower, g_cum[:, None] - g_cum[None, :], 0.0)
    decay_mat = tl.where(strict_lower, tl.exp(g_diff), 0.0)

    # K @ K^T and WY doubling use TF32 Tensor Cores on SM80+ (4-6x faster than
    # scalar FP32 while remaining >10x more accurate than BF16 activations).
    kkt = tl.dot(k_norm, tl.trans(k_norm), out_dtype=tl.float32)
    M = tl.where(strict_lower, (beta_vec[:, None] * decay_mat) * kkt, 0.0)

    # Exact inverse A = (I + M)^{-1} via nilpotent doubling:
    # Since M is strictly lower triangular of size BLOCK_T <= 32, M^{BLOCK_T} == 0.
    eye = (offs_t[:, None] == offs_t[None, :]).to(tl.float32)
    A = eye - M
    P = tl.dot(M, M, out_dtype=tl.float32)
    A = tl.dot(A, eye + P, out_dtype=tl.float32)
    P = tl.dot(P, P, out_dtype=tl.float32)
    A = tl.dot(A, eye + P, out_dtype=tl.float32)
    P = tl.dot(P, P, out_dtype=tl.float32)
    A = tl.dot(A, eye + P, out_dtype=tl.float32)
    if BLOCK_T > 16:
        P = tl.dot(P, P, out_dtype=tl.float32)
        A = tl.dot(A, eye + P, out_dtype=tl.float32)

    # U = A @ (beta * V), W = A @ (beta * exp(G) * K)
    beta_v = beta_vec[:, None] * v_mat
    u_mat = tl.dot(A, beta_v, out_dtype=tl.float32)
    exp_g_cum = tl.exp(g_cum)
    beta_exp_k = (beta_vec * exp_g_cum)[:, None] * k_norm
    w_mat = tl.dot(A, beta_exp_k, out_dtype=tl.float32)

    # V_new = U - W @ H_in
    v_new = u_mat - tl.dot(w_mat, state_kv, out_dtype=tl.float32)

    # H_out = exp(G_last) * H_in + (K * exp(G_last - G))^T @ V_new
    k_scaled = k_norm * tl.exp(g_last - g_cum)[:, None]
    state_out = tl.exp(g_last) * state_kv + tl.dot(
        tl.trans(k_scaled), v_new, out_dtype=tl.float32
    )
    return state_out


@triton.jit
def _bd_gdn_block_readout(
    q_norm,  # [BLOCK_T, BLOCK_K] bf16/fp16
    k_norm_t,  # [BLOCK_K, BLOCK_T] bf16/fp16
    v_mat,  # [BLOCK_T, BLOCK_V] bf16/fp16
    state_kv,  # [BLOCK_K, BLOCK_V] fp32
    active,  # [BLOCK_T] bool
    scale,
    logit_scale,
    history_bias,
    history_c,
    softmax_reference_block_size,
):
    """BD-GDN block-local softmax readout competing with clean/rolled state bucket."""
    history = tl.dot(q_norm, state_kv.to(q_norm.dtype), out_dtype=tl.float32)
    scores = tl.dot(q_norm, k_norm_t, out_dtype=tl.float32)

    valid_block_size = tl.maximum(tl.sum(active.to(tl.float32), axis=0), 1.0)
    eff_hist_bias = history_bias + history_c * tl.log(
        valid_block_size / softmax_reference_block_size
    )
    logits = scores * logit_scale
    logits = tl.where(active[None, :], logits, float("-inf"))
    row_max = tl.maximum(tl.max(logits, axis=1), eff_hist_bias)
    exp_local = tl.exp(logits - row_max[:, None])
    exp_history = tl.exp(eff_hist_bias - row_max)
    denom = tl.sum(exp_local, axis=1) + exp_history
    local_weights = exp_local / denom[:, None]
    history_weight = exp_history / denom
    local_out = tl.dot(local_weights.to(v_mat.dtype), v_mat, out_dtype=tl.float32)
    output = history * (scale * history_weight)[:, None] + local_out
    return tl.where(active[:, None], output, 0.0)


@triton.jit
def _clover_multiblock_gdn_vertical_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    state_key_ptr,
    state_value_ptr,
    g_ptr,
    beta_ptr,
    clean_state_ptr,
    cu_blocks_ptr,
    cache_indices_ptr,
    active_valid_ptr,
    softmax_logit_scale_ptr,
    softmax_history_bias_ptr,
    softmax_history_c_ptr,
    output_ptr,
    query_stride_t,
    query_stride_h,
    query_stride_k,
    key_stride_t,
    key_stride_h,
    key_stride_k,
    value_stride_t,
    value_stride_h,
    value_stride_v,
    skey_stride_t,
    skey_stride_h,
    skey_stride_k,
    sval_stride_t,
    sval_stride_h,
    sval_stride_v,
    g_stride_t,
    g_stride_h,
    beta_stride_t,
    beta_stride_h,
    state_stride_slot,
    state_stride_h,
    state_stride_v,
    state_stride_k,
    output_stride_t,
    output_stride_h,
    output_stride_v,
    scale,
    softmax_reference_block_size,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_SEPARATE_STATE_KV: tl.constexpr,
    ROLL_STATE: tl.constexpr = True,
):
    """Fused in-register Multi-Block BD-GDN kernel (Zero-Write on clean_state_ptr)."""
    value_tile = tl.program_id(0)
    req_idx = tl.program_id(1)
    value_head = tl.program_id(2)

    blk_start = tl.load(cu_blocks_ptr + req_idx)
    blk_end = tl.load(cu_blocks_ptr + req_idx + 1)
    if blk_start >= blk_end:
        return

    cache_index = tl.load(cache_indices_ptr + req_idx)
    request_active = cache_index >= 0
    safe_cache_index = tl.maximum(cache_index, 0)

    query_head = value_head // (NUM_V_HEADS // NUM_Q_HEADS)
    key_head = value_head // (NUM_V_HEADS // NUM_K_HEADS)

    token_offsets = tl.arange(0, BLOCK_T)
    key_offsets = tl.arange(0, BLOCK_K)
    value_offsets = value_tile * BLOCK_V + tl.arange(0, BLOCK_V)
    token_mask = token_offsets < BLOCK_SIZE
    key_mask = key_offsets < KEY_DIM
    value_mask = value_offsets < VALUE_DIM

    # Load clean SSM state ONCE in its native contiguous [BLOCK_V, BLOCK_K] layout
    # (128-bit coalesced HBM loads) and transpose to [BLOCK_K, BLOCK_V] in registers.
    state_offsets = (
        safe_cache_index * state_stride_slot
        + value_head * state_stride_h
        + value_offsets[:, None] * state_stride_v
        + key_offsets[None, :] * state_stride_k
    )
    state_vk = tl.load(
        clean_state_ptr + state_offsets,
        mask=value_mask[:, None] & key_mask[None, :] & request_active,
        other=0.0,
    ).to(tl.float32)
    state_kv = tl.trans(state_vk)

    logit_scale = tl.load(softmax_logit_scale_ptr + value_head).to(tl.float32)
    history_bias = tl.load(softmax_history_bias_ptr + value_head).to(tl.float32)
    history_c = tl.load(softmax_history_c_ptr + value_head).to(tl.float32)

    for blk_idx in range(blk_start, blk_end):
        tok_ids = blk_idx * BLOCK_SIZE + token_offsets
        active = (
            tl.load(active_valid_ptr + tok_ids, mask=token_mask, other=0) != 0
        ) & request_active

        q_offs = (
            tok_ids[:, None] * query_stride_t
            + query_head * query_stride_h
            + key_offsets[None, :] * query_stride_k
        )
        k_offs = (
            tok_ids[:, None] * key_stride_t
            + key_head * key_stride_h
            + key_offsets[None, :] * key_stride_k
        )
        v_offs = (
            tok_ids[:, None] * value_stride_t
            + value_head * value_stride_h
            + value_offsets[None, :] * value_stride_v
        )

        q_raw = tl.load(
            query_ptr + q_offs,
            mask=token_mask[:, None] & key_mask[None, :] & request_active,
            other=0.0,
        )
        k_raw = tl.load(
            key_ptr + k_offs,
            mask=token_mask[:, None] & key_mask[None, :] & request_active,
            other=0.0,
        )
        v_raw = tl.load(
            value_ptr + v_offs,
            mask=token_mask[:, None] & value_mask[None, :] & request_active,
            other=0.0,
        )

        # GDN L2 normalization (eps = 1e-6)
        q_f32 = q_raw.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1) + 1.0e-6)
        q_norm = (q_f32 * q_inv[:, None]).to(q_raw.dtype)

        k_f32 = k_raw.to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k_f32 * k_f32, axis=1) + 1.0e-6)
        k_norm_f32 = k_f32 * k_inv[:, None]
        k_norm_t = tl.trans(k_norm_f32.to(k_raw.dtype))

        out = _bd_gdn_block_readout(
            q_norm,
            k_norm_t,
            v_raw,
            state_kv,
            active,
            scale,
            logit_scale,
            history_bias,
            history_c,
            softmax_reference_block_size,
        )

        o_offs = (
            tok_ids[:, None] * output_stride_t
            + value_head * output_stride_h
            + value_offsets[None, :] * output_stride_v
        )
        tl.store(
            output_ptr + o_offs,
            out,
            mask=token_mask[:, None] & value_mask[None, :],
        )

        # Roll transient state forward in registers ONLY if ROLL_STATE and another block follows
        if ROLL_STATE and (blk_idx + 1 < blk_end):
            g_vec = tl.load(
                g_ptr + tok_ids * g_stride_t + value_head * g_stride_h,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            beta_vec = tl.load(
                beta_ptr + tok_ids * beta_stride_t + value_head * beta_stride_h,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            g_vec = tl.where(active, g_vec, 0.0)
            beta_vec = tl.where(active, beta_vec, 0.0)

            if HAS_SEPARATE_STATE_KV:
                sk_offs = (
                    tok_ids[:, None] * skey_stride_t
                    + key_head * skey_stride_h
                    + key_offsets[None, :] * skey_stride_k
                )
                sv_offs = (
                    tok_ids[:, None] * sval_stride_t
                    + value_head * sval_stride_h
                    + value_offsets[None, :] * sval_stride_v
                )
                sk_raw = tl.load(
                    state_key_ptr + sk_offs,
                    mask=active[:, None] & key_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sk_inv = tl.rsqrt(tl.sum(sk_raw * sk_raw, axis=1) + 1.0e-6)
                sk_norm = tl.where(active[:, None], sk_raw * sk_inv[:, None], 0.0)
                sv_f32 = tl.load(
                    state_value_ptr + sv_offs,
                    mask=active[:, None] & value_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                sk_norm = tl.where(active[:, None], k_norm_f32, 0.0)
                sv_f32 = tl.where(active[:, None], v_raw.to(tl.float32), 0.0)

            state_kv = _wy_delta_rule_step(
                state_kv, sk_norm, sv_f32, g_vec, beta_vec, BLOCK_T=BLOCK_T
            )


@triton.jit
def _clover_block_pp_gdn_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    state_key_ptr,
    state_value_ptr,
    g_ptr,
    beta_ptr,
    clean_state_ptr,
    frontier_ssm_ring_ptr,
    block_to_req_ptr,
    cache_indices_ptr,
    frontier_read_slot_ptr,
    frontier_write_slot_ptr,
    active_valid_ptr,
    softmax_logit_scale_ptr,
    softmax_history_bias_ptr,
    softmax_history_c_ptr,
    output_ptr,
    query_stride_t,
    query_stride_h,
    query_stride_k,
    key_stride_t,
    key_stride_h,
    key_stride_k,
    value_stride_t,
    value_stride_h,
    value_stride_v,
    skey_stride_t,
    skey_stride_h,
    skey_stride_k,
    sval_stride_t,
    sval_stride_h,
    sval_stride_v,
    g_stride_t,
    g_stride_h,
    beta_stride_t,
    beta_stride_h,
    state_stride_slot,
    state_stride_h,
    state_stride_v,
    state_stride_k,
    ring_stride_slot,
    ring_stride_h,
    ring_stride_v,
    ring_stride_k,
    output_stride_t,
    output_stride_h,
    output_stride_v,
    scale,
    softmax_reference_block_size,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_SEPARATE_STATE_KV: tl.constexpr,
    ROLL_STATE: tl.constexpr = True,
):
    """Horizontal Async Block-PP BD-GDN kernel with stage-local transient SSM ring."""
    value_tile = tl.program_id(0)
    blk_idx = tl.program_id(1)
    value_head = tl.program_id(2)

    req_idx = tl.load(block_to_req_ptr + blk_idx)
    cache_index = tl.load(cache_indices_ptr + req_idx)
    request_active = cache_index >= 0
    safe_cache_index = tl.maximum(cache_index, 0)

    f_read_slot = tl.load(frontier_read_slot_ptr + blk_idx)
    f_write_slot = tl.load(frontier_write_slot_ptr + blk_idx)

    query_head = value_head // (NUM_V_HEADS // NUM_Q_HEADS)
    key_head = value_head // (NUM_V_HEADS // NUM_K_HEADS)

    token_offsets = tl.arange(0, BLOCK_T)
    key_offsets = tl.arange(0, BLOCK_K)
    value_offsets = value_tile * BLOCK_V + tl.arange(0, BLOCK_V)
    token_mask = token_offsets < BLOCK_SIZE
    key_mask = key_offsets < KEY_DIM
    value_mask = value_offsets < VALUE_DIM
    tok_ids = blk_idx * BLOCK_SIZE + token_offsets

    active = (
        tl.load(active_valid_ptr + tok_ids, mask=token_mask, other=0) != 0
    ) & request_active

    if f_read_slot >= 0:
        r_offs = (
            f_read_slot * ring_stride_slot
            + value_head * ring_stride_h
            + value_offsets[None, :] * ring_stride_v
            + key_offsets[:, None] * ring_stride_k
        )
        state_kv = tl.load(
            frontier_ssm_ring_ptr + r_offs,
            mask=key_mask[:, None] & value_mask[None, :] & request_active,
            other=0.0,
        ).to(tl.float32)
    else:
        s_offs = (
            safe_cache_index * state_stride_slot
            + value_head * state_stride_h
            + value_offsets[None, :] * state_stride_v
            + key_offsets[:, None] * state_stride_k
        )
        state_kv = tl.load(
            clean_state_ptr + s_offs,
            mask=key_mask[:, None] & value_mask[None, :] & request_active,
            other=0.0,
        ).to(tl.float32)

    q_offs = (
        tok_ids[:, None] * query_stride_t
        + query_head * query_stride_h
        + key_offsets[None, :] * query_stride_k
    )
    k_offs = (
        tok_ids[:, None] * key_stride_t
        + key_head * key_stride_h
        + key_offsets[None, :] * key_stride_k
    )
    v_offs = (
        tok_ids[:, None] * value_stride_t
        + value_head * value_stride_h
        + value_offsets[None, :] * value_stride_v
    )

    q_raw = tl.load(
        query_ptr + q_offs,
        mask=token_mask[:, None] & key_mask[None, :] & request_active,
        other=0.0,
    )
    k_raw = tl.load(
        key_ptr + k_offs,
        mask=token_mask[:, None] & key_mask[None, :] & request_active,
        other=0.0,
    )
    v_raw = tl.load(
        value_ptr + v_offs,
        mask=token_mask[:, None] & value_mask[None, :] & request_active,
        other=0.0,
    )

    q_f32 = q_raw.to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1) + 1.0e-6)
    q_norm = (q_f32 * q_inv[:, None]).to(q_raw.dtype)

    k_f32 = k_raw.to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k_f32 * k_f32, axis=1) + 1.0e-6)
    k_norm_f32 = k_f32 * k_inv[:, None]
    k_norm_t = tl.trans(k_norm_f32.to(k_raw.dtype))

    logit_scale = tl.load(softmax_logit_scale_ptr + value_head).to(tl.float32)
    history_bias = tl.load(softmax_history_bias_ptr + value_head).to(tl.float32)
    history_c = tl.load(softmax_history_c_ptr + value_head).to(tl.float32)

    out = _bd_gdn_block_readout(
        q_norm,
        k_norm_t,
        v_raw,
        state_kv,
        active,
        scale,
        logit_scale,
        history_bias,
        history_c,
        softmax_reference_block_size,
    )

    o_offs = (
        tok_ids[:, None] * output_stride_t
        + value_head * output_stride_h
        + value_offsets[None, :] * output_stride_v
    )
    tl.store(
        output_ptr + o_offs,
        out,
        mask=token_mask[:, None] & value_mask[None, :],
    )

    if f_write_slot >= 0:
        g_vec = tl.load(
            g_ptr + tok_ids * g_stride_t + value_head * g_stride_h,
            mask=active,
            other=0.0,
        ).to(tl.float32)
        beta_vec = tl.load(
            beta_ptr + tok_ids * beta_stride_t + value_head * beta_stride_h,
            mask=active,
            other=0.0,
        ).to(tl.float32)
        g_vec = tl.where(active, g_vec, 0.0)
        beta_vec = tl.where(active, beta_vec, 0.0)

        if HAS_SEPARATE_STATE_KV:
            sk_offs = (
                tok_ids[:, None] * skey_stride_t
                + key_head * skey_stride_h
                + key_offsets[None, :] * skey_stride_k
            )
            sv_offs = (
                tok_ids[:, None] * sval_stride_t
                + value_head * sval_stride_h
                + value_offsets[None, :] * sval_stride_v
            )
            sk_raw = tl.load(
                state_key_ptr + sk_offs,
                mask=active[:, None] & key_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sk_inv = tl.rsqrt(tl.sum(sk_raw * sk_raw, axis=1) + 1.0e-6)
            sk_norm = tl.where(active[:, None], sk_raw * sk_inv[:, None], 0.0)
            sv_f32 = tl.load(
                state_value_ptr + sv_offs,
                mask=active[:, None] & value_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            sk_norm = tl.where(active[:, None], k_norm_f32, 0.0)
            sv_f32 = tl.where(active[:, None], v_raw.to(tl.float32), 0.0)

        next_state_kv = _wy_delta_rule_step(
            state_kv, sk_norm, sv_f32, g_vec, beta_vec, BLOCK_T=BLOCK_T
        )
        w_offs = (
            f_write_slot * ring_stride_slot
            + value_head * ring_stride_h
            + value_offsets[None, :] * ring_stride_v
            + key_offsets[:, None] * ring_stride_k
        )
        tl.store(
            frontier_ssm_ring_ptr + w_offs,
            next_state_kv,
            mask=key_mask[:, None] & value_mask[None, :],
        )


def supports_clover_multiblock_gdn_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    block_size: int,
) -> bool:
    return (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.ndim == key.ndim == value.ndim == 4
        and query.shape[0] == key.shape[0] == value.shape[0] == 1
        and block_size in (1, 2, 4, 8, 16, 32)
        and query.shape[1] > 0
        and query.shape[1] % block_size == 0
        and query.shape[-1] == key.shape[-1] == 128
        and value.shape[-1] == 128
        and value.shape[2] % query.shape[2] == 0
        and value.shape[2] % key.shape[2] == 0
        and torch.cuda.get_device_capability(query.device)[0] >= 8
    )


def _validate_softmax_params(
    logit_scale: Optional[torch.Tensor],
    history_bias: Optional[torch.Tensor],
    history_c: Optional[torch.Tensor],
    reference_block_size: float,
    num_v_heads: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logit_scale is None or history_bias is None or history_c is None:
        raise ValueError(
            "BD-GDN requires bd_softmax_logit_scale, bd_softmax_history_bias, "
            "and bd_softmax_history_c"
        )
    if (
        logit_scale.numel() != num_v_heads
        or history_bias.numel() != num_v_heads
        or history_c.numel() != num_v_heads
    ):
        raise ValueError(
            f"BD-GDN softmax scalars must match num_v_heads={num_v_heads}"
        )
    if reference_block_size <= 0.0:
        raise ValueError(f"reference_block_size must be positive, got {reference_block_size}")
    return (
        logit_scale.reshape(-1).contiguous().to(device),
        history_bias.reshape(-1).contiguous().to(device),
        history_c.reshape(-1).contiguous().to(device),
    )


def clover_multiblock_gdn_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    *,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    active_valid_mask: torch.Tensor,
    block_size: int,
    scale: float,
    softmax_logit_scale: Optional[torch.Tensor] = None,
    softmax_history_bias: Optional[torch.Tensor] = None,
    softmax_history_c: Optional[torch.Tensor] = None,
    softmax_reference_block_size: float = 32.0,
    cu_blocks: Optional[torch.Tensor] = None,
    # Horizontal Async PP frontier ring parameters (mutually exclusive with cu_blocks)
    frontier_ssm_ring: Optional[torch.Tensor] = None,
    block_to_req: Optional[torch.Tensor] = None,
    frontier_read_slot: Optional[torch.Tensor] = None,
    frontier_write_slot: Optional[torch.Tensor] = None,
    # Optional causal-conv K/V override for state roll-forward ablation
    state_key: Optional[torch.Tensor] = None,
    state_value: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Zero-Write Multi-Block BD-GDN (Vertical fused or Horizontal Async PP).

    Shapes:
        query: [1, total_tokens, H_q, K]
        key:   [1, total_tokens, H_k, K]
        value: [1, total_tokens, H_v, V]
        g, beta: [total_tokens, H_v] or [1, total_tokens, H_v] (required whenever
                 multi-block state roll-forward is needed)
        clean_ssm_states: [num_slots, H_v, V, K] (fp32, strictly read-only)
    """
    if not supports_clover_multiblock_gdn_triton(
        query, key, value, block_size=block_size
    ):
        raise NotImplementedError(
            "Clover Multi-Block BD-GDN Triton requires CUDA SM80+, BF16/FP16, "
            "block_size in {1, 2, 4, 8, 16, 32}, and K=V=128"
        )
    num_tokens = query.shape[1]
    total_blocks = num_tokens // block_size
    num_q_heads = query.shape[2]
    num_k_heads = key.shape[2]
    num_v_heads = value.shape[2]
    key_dim = query.shape[-1]
    value_dim = value.shape[-1]
    device = value.device

    if clean_ssm_states.ndim != 4 or clean_ssm_states.shape[1:] != (
        num_v_heads,
        value_dim,
        key_dim,
    ):
        raise ValueError(
            f"clean_ssm_states must be [slot, {num_v_heads}, {value_dim}, {key_dim}], "
            f"got {tuple(clean_ssm_states.shape)}"
        )

    logit_scale, history_bias, history_c = _validate_softmax_params(
        softmax_logit_scale,
        softmax_history_bias,
        softmax_history_c,
        softmax_reference_block_size,
        num_v_heads,
        device,
    )

    if g is not None and g.ndim == 3:
        g = g.squeeze(0)
    if beta is not None and beta.ndim == 3:
        beta = beta.squeeze(0)

    # Provide dummy 2D tensors if single-block / clean-preview mode doesn't pass g/beta
    roll_state = (g is not None) and (beta is not None)
    if g is None:
        g = torch.zeros((num_tokens, num_v_heads), dtype=torch.float32, device=device)
    if beta is None:
        beta = torch.zeros((num_tokens, num_v_heads), dtype=torch.float32, device=device)

    has_sep_skv = state_key is not None and state_value is not None
    sk_tensor = state_key if has_sep_skv else key
    sv_tensor = state_value if has_sep_skv else value

    output = torch.empty(
        (1, num_tokens, num_v_heads, value_dim),
        dtype=value.dtype,
        device=device,
    )
    block_t = max(16, triton.next_power_of_2(block_size))
    block_k = triton.next_power_of_2(key_dim)
    # BLOCK_V=64 keeps register pressure & SRAM safe on SM80 (A100) and SM86 (3090)
    # even with the fused WY Delta-Rule state roll-forward.
    block_v = 64

    if frontier_ssm_ring is not None:
        if block_to_req is None:
            block_to_req = torch.arange(total_blocks, dtype=torch.int32, device=device)
        if frontier_read_slot is None:
            frontier_read_slot = torch.full(
                (total_blocks,), -1, dtype=torch.int32, device=device
            )
        if frontier_write_slot is None:
            frontier_write_slot = torch.full(
                (total_blocks,), -1, dtype=torch.int32, device=device
            )
        grid = (triton.cdiv(value_dim, block_v), total_blocks, num_v_heads)
        _clover_block_pp_gdn_kernel[grid](
            query,
            key,
            value,
            sk_tensor,
            sv_tensor,
            g,
            beta,
            clean_ssm_states,
            frontier_ssm_ring,
            block_to_req,
            cache_indices,
            frontier_read_slot,
            frontier_write_slot,
            active_valid_mask,
            logit_scale,
            history_bias,
            history_c,
            output,
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            sk_tensor.stride(1),
            sk_tensor.stride(2),
            sk_tensor.stride(3),
            sv_tensor.stride(1),
            sv_tensor.stride(2),
            sv_tensor.stride(3),
            g.stride(0),
            g.stride(1),
            beta.stride(0),
            beta.stride(1),
            clean_ssm_states.stride(0),
            clean_ssm_states.stride(1),
            clean_ssm_states.stride(2),
            clean_ssm_states.stride(3),
            frontier_ssm_ring.stride(0),
            frontier_ssm_ring.stride(1),
            frontier_ssm_ring.stride(2),
            frontier_ssm_ring.stride(3),
            output.stride(1),
            output.stride(2),
            output.stride(3),
            float(scale),
            float(softmax_reference_block_size),
            NUM_Q_HEADS=num_q_heads,
            NUM_K_HEADS=num_k_heads,
            NUM_V_HEADS=num_v_heads,
            BLOCK_SIZE=block_size,
            KEY_DIM=key_dim,
            VALUE_DIM=value_dim,
            BLOCK_T=block_t,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            HAS_SEPARATE_STATE_KV=has_sep_skv,
            num_warps=4,
            num_stages=2,
        )
        return output

    # Vertical Multi-Block fused in-register path
    num_reqs = cache_indices.numel()
    if cu_blocks is None:
        assert total_blocks == num_reqs, (
            f"When cu_blocks is omitted, total_blocks ({total_blocks}) must equal "
            f"batch_size ({num_reqs})"
        )
        cu_blocks = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)

    grid = (triton.cdiv(value_dim, block_v), num_reqs, num_v_heads)
    _clover_multiblock_gdn_vertical_kernel[grid](
        query,
        key,
        value,
        sk_tensor,
        sv_tensor,
        g,
        beta,
        clean_ssm_states,
        cu_blocks,
        cache_indices,
        active_valid_mask,
        logit_scale,
        history_bias,
        history_c,
        output,
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        sk_tensor.stride(1),
        sk_tensor.stride(2),
        sk_tensor.stride(3),
        sv_tensor.stride(1),
        sv_tensor.stride(2),
        sv_tensor.stride(3),
        g.stride(0),
        g.stride(1),
        beta.stride(0),
        beta.stride(1),
        clean_ssm_states.stride(0),
        clean_ssm_states.stride(1),
        clean_ssm_states.stride(2),
        clean_ssm_states.stride(3),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        float(scale),
        float(softmax_reference_block_size),
        NUM_Q_HEADS=num_q_heads,
        NUM_K_HEADS=num_k_heads,
        NUM_V_HEADS=num_v_heads,
        BLOCK_SIZE=block_size,
        KEY_DIM=key_dim,
        VALUE_DIM=value_dim,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        HAS_SEPARATE_STATE_KV=has_sep_skv,
        ROLL_STATE=roll_state,
        num_warps=4,
        num_stages=2,
    )
    return output


# Backward-compatible single-block aliases (SM80-100 enabled)
supports_clover_local_memory_triton = supports_clover_multiblock_gdn_triton


def clover_local_memory_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    *,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    active_valid_mask: torch.Tensor,
    scale: float,
    softmax_logit_scale: Optional[torch.Tensor] = None,
    softmax_history_bias: Optional[torch.Tensor] = None,
    softmax_history_c: Optional[torch.Tensor] = None,
    softmax_reference_block_size: float = 32.0,
) -> torch.Tensor:
    batch_size = cache_indices.numel()
    block_size = query.shape[1] // batch_size
    return clover_multiblock_gdn_triton(
        query,
        key,
        value,
        g,
        clean_ssm_states=clean_ssm_states,
        cache_indices=cache_indices,
        active_valid_mask=active_valid_mask,
        block_size=block_size,
        scale=scale,
        softmax_logit_scale=softmax_logit_scale,
        softmax_history_bias=softmax_history_bias,
        softmax_history_c=softmax_history_c,
        softmax_reference_block_size=softmax_reference_block_size,
    )
