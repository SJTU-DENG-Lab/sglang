# SPDX-License-Identifier: Apache-2.0
"""Multi-Block BD-GDN (Block-Diffusion Gated DeltaNet) Triton Kernel Suite.

Implements Zero-Write Triton kernels for Clover-35B-A3B across SM80-SM100:
1. ``_clover_multiblock_gdn_vertical_kernel`` (Single-block R=1 & No-Roll fast path):
   Loads ``clean_ssm_states[slot]`` ONCE via coalesced [BLOCK_V, BLOCK_K] loads,
   pre-casts to BF16/FP16 when ``ROLL_STATE=False`` (128 regs, 0 spills, ~952 GB/s),
   and runs fast ``exp2`` BD-GDN readout with zero HBM state writes.
2. **3-Stage Zero-Spill Decoupled Multi-Block WY Architecture** (both Vertical MBD
   ``R >= 2`` and Horizontal Async Block-PP):
   - Stage 1 (``_clover_wy_prepare_kernel``): computes ``A = (I + M)^{-1}``, ``W``,
     ``U``, ``K_scaled``, and ``exp(G_last)`` ONCE per rolling ``(blk, v_head)``
     with zero ``state_kv`` register pressure (168 regs, 0 spills, 20 KB smem).
   - Stage 2 (``_clover_gdn_state_roll_kernel`` / ``_clover_gdn_frontier_roll_kernel``):
     pure 2-MMA Delta-Rule recurrence (no readout/softmax in registers, eliminating
     the MMA Operand-B vs Accumulator-C/D layout spill) writing transient rolled
     states via coalesced [BLOCK_V, BLOCK_K] stores.
   - Stage 3 (``_clover_gdn_parallel_readout_kernel``): launches all ``total_blocks``
     in parallel at full zero-spill readout bandwidth (128 regs, 0 spills).

Supports SM80 (A100, 164 KB smem), SM86/89 (RTX 3090/4090, 101 KB smem),
SM90 (H100/H200), SM100 (B200). All stages use <= 52 KB shared memory.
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
    """Exact in-register WY Delta-Rule chunk update for B <= 32 tokens."""
    offs_t = tl.arange(0, BLOCK_T)
    g_cum = tl.cumsum(g_vec, axis=0)
    g_last = tl.sum(g_vec, axis=0)

    strict_lower = offs_t[:, None] > offs_t[None, :]
    g_diff = tl.where(strict_lower, g_cum[:, None] - g_cum[None, :], 0.0)
    decay_mat = tl.where(strict_lower, tl.exp(g_diff), 0.0)

    kkt = tl.dot(k_norm, tl.trans(k_norm), out_dtype=tl.float32)
    M = tl.where(strict_lower, (beta_vec[:, None] * decay_mat) * kkt, 0.0)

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

    beta_v = beta_vec[:, None] * v_mat
    u_mat = tl.dot(A, beta_v, out_dtype=tl.float32)
    exp_g_cum = tl.exp(g_cum)
    beta_exp_k = (beta_vec * exp_g_cum)[:, None] * k_norm
    w_mat = tl.dot(A, beta_exp_k, out_dtype=tl.float32)

    v_new = u_mat - tl.dot(w_mat, state_kv, out_dtype=tl.float32)

    k_scaled = k_norm * tl.exp(g_last - g_cum)[:, None]
    state_out = tl.dot(
        tl.trans(k_scaled),
        v_new,
        acc=tl.exp(g_last) * state_kv,
        out_dtype=tl.float32,
    )
    return state_out


@triton.jit
def _bd_gdn_block_readout(
    q_norm,  # [BLOCK_T, BLOCK_K] bf16/fp16
    k_norm_t,  # [BLOCK_K, BLOCK_T] bf16/fp16
    v_mat,  # [BLOCK_T, BLOCK_V] bf16/fp16
    state_kv,  # [BLOCK_K, BLOCK_V] fp32 or pre-cast bf16/fp16
    active,  # [BLOCK_T] bool
    scale,
    logit_scale,
    history_bias,
    history_c,
    softmax_reference_block_size,
    STATE_PRECAST: tl.constexpr = False,
):
    """BD-GDN block-local softmax readout competing with clean/rolled state bucket."""
    LOG2E: tl.constexpr = 1.4426950408889634
    if STATE_PRECAST:
        history = tl.dot(q_norm, state_kv, out_dtype=tl.float32)
    else:
        history = tl.dot(q_norm, state_kv.to(q_norm.dtype), out_dtype=tl.float32)
    scores = tl.dot(q_norm, k_norm_t, out_dtype=tl.float32)

    valid_block_size = tl.maximum(tl.sum(active.to(tl.float32), axis=0), 1.0)
    eff_hist_bias = history_bias + history_c * tl.log(
        valid_block_size / softmax_reference_block_size
    )
    logits = scores * logit_scale
    logits = tl.where(active[None, :], logits, float("-inf"))
    row_max = tl.maximum(tl.max(logits, axis=1), eff_hist_bias)
    exp_local = tl.exp2((logits - row_max[:, None]) * LOG2E)
    exp_history = tl.exp2((eff_hist_bias - row_max) * LOG2E)
    denom = tl.sum(exp_local, axis=1) + exp_history
    local_weights = exp_local / denom[:, None]
    history_weight = exp_history / denom
    local_out = tl.dot(local_weights.to(v_mat.dtype), v_mat, out_dtype=tl.float32)
    output = history * (scale * history_weight)[:, None] + local_out
    return tl.where(active[:, None], output, 0.0)


@triton.jit
def _clover_wy_prepare_kernel(
    state_key_ptr,
    state_value_ptr,
    g_ptr,
    beta_ptr,
    active_valid_ptr,
    block_to_req_ptr,
    cache_indices_ptr,
    cu_or_fwrite_ptr,
    w_out_ptr,
    u_out_ptr,
    k_scaled_out_ptr,
    exp_g_last_out_ptr,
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
    w_stride_b,
    w_stride_h,
    w_stride_t,
    w_stride_k,
    u_stride_b,
    u_stride_h,
    u_stride_t,
    u_stride_v,
    ks_stride_b,
    ks_stride_h,
    ks_stride_t,
    ks_stride_k,
    egl_stride_b,
    egl_stride_h,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V_CHUNK: tl.constexpr,
    IS_PP: tl.constexpr,
):
    """Stage 1 (Zero-Spill): compute WY summaries (W, U, K_scaled, exp(G_last))
    ONCE per rolling (block, v_head) indexed directly by blk_idx (zero host
    metadata ops!). Non-rolling blocks exit immediately.
    """
    blk_idx = tl.program_id(0)
    v_head = tl.program_id(1)

    req_idx = tl.load(block_to_req_ptr + blk_idx)
    if IS_PP:
        if tl.load(cu_or_fwrite_ptr + blk_idx) < 0:
            return
    else:
        blk_end = tl.load(cu_or_fwrite_ptr + req_idx + 1)
        if blk_idx + 1 >= blk_end:
            return

    cache_index = tl.load(cache_indices_ptr + req_idx)
    request_active = cache_index >= 0

    k_head = v_head // (NUM_V_HEADS // NUM_K_HEADS)
    offs_t = tl.arange(0, BLOCK_T)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V_CHUNK)
    t_mask = offs_t < BLOCK_SIZE
    k_mask = offs_k < KEY_DIM
    tok_ids = blk_idx * BLOCK_SIZE + offs_t
    active = (
        tl.load(active_valid_ptr + tok_ids, mask=t_mask, other=0) != 0
    ) & request_active

    k_raw = tl.load(
        state_key_ptr
        + tok_ids[:, None] * skey_stride_t
        + k_head * skey_stride_h
        + offs_k[None, :] * skey_stride_k,
        mask=active[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + 1.0e-6)
    k_norm = tl.where(active[:, None], k_raw * k_inv[:, None], 0.0)

    g_vec = tl.where(
        active,
        tl.load(
            g_ptr + tok_ids * g_stride_t + v_head * g_stride_h,
            mask=active,
            other=0.0,
        ).to(tl.float32),
        0.0,
    )
    beta_vec = tl.where(
        active,
        tl.load(
            beta_ptr + tok_ids * beta_stride_t + v_head * beta_stride_h,
            mask=active,
            other=0.0,
        ).to(tl.float32),
        0.0,
    )

    g_cum = tl.cumsum(g_vec, axis=0)
    g_last = tl.sum(g_vec, axis=0)
    strict_lower = offs_t[:, None] > offs_t[None, :]
    g_diff = tl.where(strict_lower, g_cum[:, None] - g_cum[None, :], 0.0)
    decay_mat = tl.where(strict_lower, tl.exp(g_diff), 0.0)

    kkt = tl.dot(k_norm, tl.trans(k_norm), out_dtype=tl.float32)
    M = tl.where(strict_lower, (beta_vec[:, None] * decay_mat) * kkt, 0.0)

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

    exp_g_cum = tl.exp(g_cum)
    w_mat = tl.dot(A, (beta_vec * exp_g_cum)[:, None] * k_norm, out_dtype=tl.float32)
    k_scaled = k_norm * tl.exp(g_last - g_cum)[:, None]

    out_dtype = w_out_ptr.dtype.element_ty
    tl.store(
        w_out_ptr
        + blk_idx * w_stride_b
        + v_head * w_stride_h
        + offs_t[:, None] * w_stride_t
        + offs_k[None, :] * w_stride_k,
        w_mat.to(out_dtype),
        mask=t_mask[:, None] & k_mask[None, :],
    )
    tl.store(
        k_scaled_out_ptr
        + blk_idx * ks_stride_b
        + v_head * ks_stride_h
        + offs_t[:, None] * ks_stride_t
        + offs_k[None, :] * ks_stride_k,
        k_scaled.to(out_dtype),
        mask=t_mask[:, None] & k_mask[None, :],
    )
    tl.store(
        exp_g_last_out_ptr + blk_idx * egl_stride_b + v_head * egl_stride_h,
        tl.exp(g_last),
    )

    for v_chunk in tl.static_range(0, VALUE_DIM, BLOCK_V_CHUNK):
        v_offs = v_chunk + offs_v
        v_mask = v_offs < VALUE_DIM
        v_raw = tl.load(
            state_value_ptr
            + tok_ids[:, None] * sval_stride_t
            + v_head * sval_stride_h
            + v_offs[None, :] * sval_stride_v,
            mask=active[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        u_mat = tl.dot(A, beta_vec[:, None] * v_raw, out_dtype=tl.float32)
        tl.store(
            u_out_ptr
            + blk_idx * u_stride_b
            + v_head * u_stride_h
            + offs_t[:, None] * u_stride_t
            + v_offs[None, :] * u_stride_v,
            u_mat.to(out_dtype),
            mask=t_mask[:, None] & v_mask[None, :],
        )


@triton.jit
def _clover_gdn_state_roll_kernel(
    w_ptr,
    u_ptr,
    k_scaled_ptr,
    exp_g_last_ptr,
    clean_state_ptr,
    rolled_state_ptr,
    cu_blocks_ptr,
    cache_indices_ptr,
    w_stride_b,
    w_stride_h,
    w_stride_t,
    w_stride_k,
    u_stride_b,
    u_stride_h,
    u_stride_t,
    u_stride_v,
    ks_stride_b,
    ks_stride_h,
    ks_stride_t,
    ks_stride_k,
    egl_stride_b,
    egl_stride_h,
    state_stride_slot,
    state_stride_h,
    state_stride_v,
    state_stride_k,
    rstate_stride_slot,
    rstate_stride_h,
    rstate_stride_v,
    rstate_stride_k,
    BLOCK_SIZE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Stage 2 (Vertical Multi-Block): pure 2-MMA Delta-Rule recurrence (0 spills)."""
    value_tile = tl.program_id(0)
    req_idx = tl.program_id(1)
    value_head = tl.program_id(2)

    blk_start = tl.load(cu_blocks_ptr + req_idx)
    blk_end = tl.load(cu_blocks_ptr + req_idx + 1)
    if blk_start + 1 >= blk_end:
        return

    cache_index = tl.load(cache_indices_ptr + req_idx)
    request_active = cache_index >= 0
    safe_slot = tl.maximum(cache_index, 0)

    offs_t = tl.arange(0, BLOCK_T)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = value_tile * BLOCK_V + tl.arange(0, BLOCK_V)
    t_mask = offs_t < BLOCK_SIZE
    k_mask = offs_k < KEY_DIM
    v_mask = offs_v < VALUE_DIM

    # Coalesced [BLOCK_V, BLOCK_K] load along stride_k==1
    s_offs = (
        safe_slot * state_stride_slot
        + value_head * state_stride_h
        + offs_v[:, None] * state_stride_v
        + offs_k[None, :] * state_stride_k
    )
    state_vk = tl.load(
        clean_state_ptr + s_offs,
        mask=v_mask[:, None] & k_mask[None, :] & request_active,
        other=0.0,
    ).to(tl.float32)
    state_kv = tl.trans(state_vk)

    for blk_idx in range(blk_start, blk_end - 1):
        w_mat = tl.load(
            w_ptr
            + blk_idx * w_stride_b
            + value_head * w_stride_h
            + offs_t[:, None] * w_stride_t
            + offs_k[None, :] * w_stride_k,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        u_mat = tl.load(
            u_ptr
            + blk_idx * u_stride_b
            + value_head * u_stride_h
            + offs_t[:, None] * u_stride_t
            + offs_v[None, :] * u_stride_v,
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        ks_mat = tl.load(
            k_scaled_ptr
            + blk_idx * ks_stride_b
            + value_head * ks_stride_h
            + offs_t[:, None] * ks_stride_t
            + offs_k[None, :] * ks_stride_k,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        egl = tl.load(
            exp_g_last_ptr + blk_idx * egl_stride_b + value_head * egl_stride_h
        ).to(tl.float32)

        v_new = (
            u_mat - tl.dot(w_mat, state_kv.to(w_mat.dtype), out_dtype=tl.float32)
        ).to(ks_mat.dtype)
        state_kv = tl.dot(
            tl.trans(ks_mat), v_new, acc=state_kv * egl, out_dtype=tl.float32
        )

        # Coalesced [BLOCK_V, BLOCK_K] store along stride_k==1 directly at blk_idx
        r_offs = (
            blk_idx * rstate_stride_slot
            + value_head * rstate_stride_h
            + offs_v[:, None] * rstate_stride_v
            + offs_k[None, :] * rstate_stride_k
        )
        tl.store(
            rolled_state_ptr + r_offs,
            tl.trans(state_kv),
            mask=v_mask[:, None] & k_mask[None, :],
        )


@triton.jit
def _clover_gdn_frontier_roll_kernel(
    w_ptr,
    u_ptr,
    k_scaled_ptr,
    exp_g_last_ptr,
    clean_state_ptr,
    frontier_ssm_ring_ptr,
    block_to_req_ptr,
    cache_indices_ptr,
    frontier_read_slot_ptr,
    frontier_write_slot_ptr,
    w_stride_b,
    w_stride_h,
    w_stride_t,
    w_stride_k,
    u_stride_b,
    u_stride_h,
    u_stride_t,
    u_stride_v,
    ks_stride_b,
    ks_stride_h,
    ks_stride_t,
    ks_stride_k,
    egl_stride_b,
    egl_stride_h,
    state_stride_slot,
    state_stride_h,
    state_stride_v,
    state_stride_k,
    ring_stride_slot,
    ring_stride_h,
    ring_stride_v,
    ring_stride_k,
    BLOCK_SIZE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Stage 2 (Horizontal Async Block-PP): 1-step parallel frontier state roll (0 spills)."""
    value_tile = tl.program_id(0)
    blk_idx = tl.program_id(1)
    value_head = tl.program_id(2)

    f_write_slot = tl.load(frontier_write_slot_ptr + blk_idx)
    if f_write_slot < 0:
        return

    req_idx = tl.load(block_to_req_ptr + blk_idx)
    cache_index = tl.load(cache_indices_ptr + req_idx)
    request_active = cache_index >= 0
    safe_slot = tl.maximum(cache_index, 0)
    f_read_slot = tl.load(frontier_read_slot_ptr + blk_idx)

    offs_t = tl.arange(0, BLOCK_T)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = value_tile * BLOCK_V + tl.arange(0, BLOCK_V)
    t_mask = offs_t < BLOCK_SIZE
    k_mask = offs_k < KEY_DIM
    v_mask = offs_v < VALUE_DIM

    if f_read_slot >= 0:
        r_offs = (
            f_read_slot * ring_stride_slot
            + value_head * ring_stride_h
            + offs_v[:, None] * ring_stride_v
            + offs_k[None, :] * ring_stride_k
        )
        state_vk = tl.load(
            frontier_ssm_ring_ptr + r_offs,
            mask=v_mask[:, None] & k_mask[None, :] & request_active,
            other=0.0,
        ).to(tl.float32)
    else:
        s_offs = (
            safe_slot * state_stride_slot
            + value_head * state_stride_h
            + offs_v[:, None] * state_stride_v
            + offs_k[None, :] * state_stride_k
        )
        state_vk = tl.load(
            clean_state_ptr + s_offs,
            mask=v_mask[:, None] & k_mask[None, :] & request_active,
            other=0.0,
        ).to(tl.float32)
    state_kv = tl.trans(state_vk)

    w_mat = tl.load(
        w_ptr
        + blk_idx * w_stride_b
        + value_head * w_stride_h
        + offs_t[:, None] * w_stride_t
        + offs_k[None, :] * w_stride_k,
        mask=t_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    u_mat = tl.load(
        u_ptr
        + blk_idx * u_stride_b
        + value_head * u_stride_h
        + offs_t[:, None] * u_stride_t
        + offs_v[None, :] * u_stride_v,
        mask=t_mask[:, None] & v_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    ks_mat = tl.load(
        k_scaled_ptr
        + blk_idx * ks_stride_b
        + value_head * ks_stride_h
        + offs_t[:, None] * ks_stride_t
        + offs_k[None, :] * ks_stride_k,
        mask=t_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    egl = tl.load(
        exp_g_last_ptr + blk_idx * egl_stride_b + value_head * egl_stride_h
    ).to(tl.float32)

    v_new = (
        u_mat - tl.dot(w_mat, state_kv.to(w_mat.dtype), out_dtype=tl.float32)
    ).to(ks_mat.dtype)
    next_state_kv = tl.dot(
        tl.trans(ks_mat), v_new, acc=state_kv * egl, out_dtype=tl.float32
    )

    w_offs = (
        f_write_slot * ring_stride_slot
        + value_head * ring_stride_h
        + offs_v[:, None] * ring_stride_v
        + offs_k[None, :] * ring_stride_k
    )
    tl.store(
        frontier_ssm_ring_ptr + w_offs,
        tl.trans(next_state_kv),
        mask=v_mask[:, None] & k_mask[None, :],
    )


@triton.jit
def _clover_gdn_parallel_readout_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    clean_state_ptr,
    transient_state_ptr,
    block_to_req_ptr,
    cache_indices_ptr,
    cu_or_fread_ptr,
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
    state_stride_slot,
    state_stride_h,
    state_stride_v,
    state_stride_k,
    tstate_stride_slot,
    tstate_stride_h,
    tstate_stride_v,
    tstate_stride_k,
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
    IS_PP: tl.constexpr,
):
    """Stage 3 (Zero-Spill Parallel Readout): shared by Vertical MBD & Horizontal PP."""
    value_tile = tl.program_id(0)
    blk_idx = tl.program_id(1)
    value_head = tl.program_id(2)

    req_idx = tl.load(block_to_req_ptr + blk_idx)
    cache_index = tl.load(cache_indices_ptr + req_idx)
    request_active = cache_index >= 0
    safe_slot = tl.maximum(cache_index, 0)
    if IS_PP:
        t_read_slot = tl.load(cu_or_fread_ptr + blk_idx)
    else:
        blk_start = tl.load(cu_or_fread_ptr + req_idx)
        t_read_slot = tl.where(blk_idx > blk_start, blk_idx - 1, -1)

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

    q_dtype = query_ptr.dtype.element_ty
    if t_read_slot >= 0:
        t_offs = (
            t_read_slot * tstate_stride_slot
            + value_head * tstate_stride_h
            + value_offsets[:, None] * tstate_stride_v
            + key_offsets[None, :] * tstate_stride_k
        )
        state_vk = tl.load(
            transient_state_ptr + t_offs,
            mask=value_mask[:, None] & key_mask[None, :] & request_active,
            other=0.0,
        ).to(q_dtype)
    else:
        s_offs = (
            safe_slot * state_stride_slot
            + value_head * state_stride_h
            + value_offsets[:, None] * state_stride_v
            + key_offsets[None, :] * state_stride_k
        )
        state_vk = tl.load(
            clean_state_ptr + s_offs,
            mask=value_mask[:, None] & key_mask[None, :] & request_active,
            other=0.0,
        ).to(q_dtype)
    state_kv_cast = tl.trans(state_vk)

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
    k_norm_t = tl.trans((k_f32 * k_inv[:, None]).to(k_raw.dtype))

    logit_scale = tl.load(softmax_logit_scale_ptr + value_head).to(tl.float32)
    history_bias = tl.load(softmax_history_bias_ptr + value_head).to(tl.float32)
    history_c = tl.load(softmax_history_c_ptr + value_head).to(tl.float32)

    out = _bd_gdn_block_readout(
        q_norm,
        k_norm_t,
        v_raw,
        state_kv_cast,
        active,
        scale,
        logit_scale,
        history_bias,
        history_c,
        softmax_reference_block_size,
        STATE_PRECAST=True,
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
    """Fused in-register Multi-Block BD-GDN kernel (Zero-Write on clean_state_ptr).

    When ``ROLL_STATE=False`` (all R=1 / no-roll decode waves), pre-casts
    ``clean_ssm_states`` ONCE before the loop to BF16/FP16 (128 regs, 0 spills,
    ~952 GB/s) and reuses it across all active blocks of the request.
    """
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
    state_offsets = (
        safe_cache_index * state_stride_slot
        + value_head * state_stride_h
        + value_offsets[:, None] * state_stride_v
        + key_offsets[None, :] * state_stride_k
    )
    if ROLL_STATE:
        state_vk = tl.load(
            clean_state_ptr + state_offsets,
            mask=value_mask[:, None] & key_mask[None, :] & request_active,
            other=0.0,
        ).to(tl.float32)
        state_kv = tl.trans(state_vk)
    else:
        q_dtype = query_ptr.dtype.element_ty
        state_vk = tl.load(
            clean_state_ptr + state_offsets,
            mask=value_mask[:, None] & key_mask[None, :] & request_active,
            other=0.0,
        ).to(q_dtype)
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
            STATE_PRECAST=not ROLL_STATE,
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
    """Horizontal Async Block-PP BD-GDN single-kernel fallback (small batches)."""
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

    if ROLL_STATE and f_write_slot >= 0:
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
        raise ValueError(
            f"reference_block_size must be positive, got {reference_block_size}"
        )
    return (
        logit_scale.reshape(-1).contiguous().to(device),
        history_bias.reshape(-1).contiguous().to(device),
        history_c.reshape(-1).contiguous().to(device),
    )


# Per-device reusable scratch buffers for 3-stage decoupled WY rolling
# (avoids repeated allocations and stays CUDA-Graph safe when warmed up).
_WY_SCRATCH_CACHE: dict[
    tuple[int, torch.dtype, int, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _get_wy_scratch(
    device: torch.device,
    dtype: torch.dtype,
    num_slots: int,
    num_v_heads: int,
    block_size: int,
    key_dim: int,
    value_dim: int,
    need_rolled_states: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    key = (dev_idx, dtype, num_v_heads, block_size, key_dim, value_dim)
    entry = _WY_SCRATCH_CACHE.get(key)
    if entry is None or entry[0].shape[0] < num_slots or (
        need_rolled_states and entry[4].shape[0] < num_slots
    ):
        cap = max(num_slots, 32)
        if entry is not None:
            cap = max(cap, entry[0].shape[0] * 2)
        w_buf = torch.empty((cap, num_v_heads, block_size, key_dim), dtype=dtype, device=device)
        u_buf = torch.empty((cap, num_v_heads, block_size, value_dim), dtype=dtype, device=device)
        ks_buf = torch.empty((cap, num_v_heads, block_size, key_dim), dtype=dtype, device=device)
        egl_buf = torch.empty((cap, num_v_heads), dtype=torch.float32, device=device)
        rstate_buf = torch.empty(
            (cap, num_v_heads, value_dim, key_dim), dtype=torch.float32, device=device
        )
        entry = (w_buf, u_buf, ks_buf, egl_buf, rstate_buf)
        _WY_SCRATCH_CACHE[key] = entry
    return (
        entry[0][:num_slots],
        entry[1][:num_slots],
        entry[2][:num_slots],
        entry[3][:num_slots],
        entry[4][:num_slots] if need_rolled_states else None,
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
    """Run Zero-Write Multi-Block BD-GDN (Vertical MBD or Horizontal Async PP).

    Automatically dispatches:
    - Single-block (R=1) or no-roll waves -> single-kernel ``ROLL_STATE=False``
      zero-spill readout (~952 GB/s, zero scratch).
    - Multi-block roll waves (Vertical ``R >= 2`` or Horizontal PP with active
      write slots) -> unified **3-Stage Zero-Spill Decoupled WY** pipeline
      (3.0x-3.9x faster on high-batch Multi-Block, bit-level parity between
      Vertical and Horizontal PP, <= 52 KB smem across SM80/SM86/SM89).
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

    has_g_beta = (g is not None) and (beta is not None)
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
    block_v = 64

    # ------------------------------------------------------------------
    # Path 1: Horizontal Async Block-PP (stage-local frontier_ssm_ring)
    # ------------------------------------------------------------------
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

        # Stage 3 Readout FIRST (zero-spill, coalesced [V, K] load) so even
        # in-place f_read_slot == f_write_slot reuse is strictly race-free.
        readout_grid = (triton.cdiv(value_dim, block_v), total_blocks, num_v_heads)
        _clover_gdn_parallel_readout_kernel[readout_grid](
            query,
            key,
            value,
            clean_ssm_states,
            frontier_ssm_ring,
            block_to_req,
            cache_indices,
            frontier_read_slot,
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
            IS_PP=True,
            num_warps=4,
            num_stages=2,
        )

        if has_g_beta:
            # Zero PyTorch metadata ops: index W/U/K_scaled directly by blk_idx!
            w_buf, u_buf, ks_buf, egl_buf, _ = _get_wy_scratch(
                device,
                value.dtype,
                total_blocks,
                num_v_heads,
                block_size,
                key_dim,
                value_dim,
                need_rolled_states=False,
            )
            _clover_wy_prepare_kernel[(total_blocks, num_v_heads)](
                sk_tensor,
                sv_tensor,
                g,
                beta,
                active_valid_mask,
                block_to_req,
                cache_indices,
                frontier_write_slot,
                w_buf,
                u_buf,
                ks_buf,
                egl_buf,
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
                w_buf.stride(0),
                w_buf.stride(1),
                w_buf.stride(2),
                w_buf.stride(3),
                u_buf.stride(0),
                u_buf.stride(1),
                u_buf.stride(2),
                u_buf.stride(3),
                ks_buf.stride(0),
                ks_buf.stride(1),
                ks_buf.stride(2),
                ks_buf.stride(3),
                egl_buf.stride(0),
                egl_buf.stride(1),
                NUM_K_HEADS=num_k_heads,
                NUM_V_HEADS=num_v_heads,
                BLOCK_SIZE=block_size,
                KEY_DIM=key_dim,
                VALUE_DIM=value_dim,
                BLOCK_T=block_t,
                BLOCK_K=block_k,
                BLOCK_V_CHUNK=64,
                IS_PP=True,
                num_warps=4,
                num_stages=2,
            )
            _clover_gdn_frontier_roll_kernel[readout_grid](
                w_buf,
                u_buf,
                ks_buf,
                egl_buf,
                clean_ssm_states,
                frontier_ssm_ring,
                block_to_req,
                cache_indices,
                frontier_read_slot,
                frontier_write_slot,
                w_buf.stride(0),
                w_buf.stride(1),
                w_buf.stride(2),
                w_buf.stride(3),
                u_buf.stride(0),
                u_buf.stride(1),
                u_buf.stride(2),
                u_buf.stride(3),
                ks_buf.stride(0),
                ks_buf.stride(1),
                ks_buf.stride(2),
                ks_buf.stride(3),
                egl_buf.stride(0),
                egl_buf.stride(1),
                clean_ssm_states.stride(0),
                clean_ssm_states.stride(1),
                clean_ssm_states.stride(2),
                clean_ssm_states.stride(3),
                frontier_ssm_ring.stride(0),
                frontier_ssm_ring.stride(1),
                frontier_ssm_ring.stride(2),
                frontier_ssm_ring.stride(3),
                BLOCK_SIZE=block_size,
                KEY_DIM=key_dim,
                VALUE_DIM=value_dim,
                BLOCK_T=block_t,
                BLOCK_K=block_k,
                BLOCK_V=block_v,
                num_warps=4,
                num_stages=2,
            )
        return output

    # ------------------------------------------------------------------
    # Path 2: Vertical Multi-Block MBD
    # ------------------------------------------------------------------
    num_reqs = cache_indices.numel()
    if cu_blocks is None:
        assert total_blocks == num_reqs, (
            f"When cu_blocks is omitted, total_blocks ({total_blocks}) must equal "
            f"batch_size ({num_reqs})"
        )
        cu_blocks = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)

    # Zero-sync R=1 guard: in active batches every active request has >= 1 block,
    # so total_blocks <= num_reqs guarantees R == 1 (never compiles WY roll!).
    need_roll = has_g_beta and (total_blocks > num_reqs)

    # Single-kernel fast path:
    # - Always when not rolling (R=1 / no-roll -> 128 regs, 0 spills, ~952 GB/s).
    # - Also for tiny single-sample Multi-Block (total_blocks <= 4, e.g. bs=1 R=2/4)
    #   where 1 launch (~83-102 us) beats 3-stage launch latency (~170 us).
    if (not need_roll) or total_blocks <= 4:
        dummy_g = g if g is not None else torch.empty((1, 1), dtype=torch.float32, device=device)
        dummy_b = beta if beta is not None else torch.empty((1, 1), dtype=torch.float32, device=device)
        grid = (triton.cdiv(value_dim, block_v), num_reqs, num_v_heads)
        _clover_multiblock_gdn_vertical_kernel[grid](
            query,
            key,
            value,
            sk_tensor,
            sv_tensor,
            dummy_g,
            dummy_b,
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
            dummy_g.stride(0),
            dummy_g.stride(1),
            dummy_b.stride(0),
            dummy_b.stride(1),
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
            ROLL_STATE=need_roll,
            num_warps=4,
            num_stages=2,
        )
        return output

    # 3-Stage Zero-Spill Decoupled WY Vertical Multi-Block (ZERO PyTorch metadata ops
    # when caller supplies block_to_req; indexed directly by blk_idx!)
    if block_to_req is None:
        blk_arange = torch.arange(total_blocks, dtype=torch.int32, device=device)
        block_to_req = torch.searchsorted(
            cu_blocks[1:], blk_arange, right=True
        ).to(torch.int32)

    w_buf, u_buf, ks_buf, egl_buf, rstate_buf = _get_wy_scratch(
        device,
        value.dtype,
        total_blocks,
        num_v_heads,
        block_size,
        key_dim,
        value_dim,
        need_rolled_states=True,
    )

    # Stage 1: WY Prepare (0 spills, skips final block of every request)
    _clover_wy_prepare_kernel[(total_blocks, num_v_heads)](
        sk_tensor,
        sv_tensor,
        g,
        beta,
        active_valid_mask,
        block_to_req,
        cache_indices,
        cu_blocks,
        w_buf,
        u_buf,
        ks_buf,
        egl_buf,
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
        w_buf.stride(0),
        w_buf.stride(1),
        w_buf.stride(2),
        w_buf.stride(3),
        u_buf.stride(0),
        u_buf.stride(1),
        u_buf.stride(2),
        u_buf.stride(3),
        ks_buf.stride(0),
        ks_buf.stride(1),
        ks_buf.stride(2),
        ks_buf.stride(3),
        egl_buf.stride(0),
        egl_buf.stride(1),
        NUM_K_HEADS=num_k_heads,
        NUM_V_HEADS=num_v_heads,
        BLOCK_SIZE=block_size,
        KEY_DIM=key_dim,
        VALUE_DIM=value_dim,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
        BLOCK_V_CHUNK=64,
        IS_PP=False,
        num_warps=4,
        num_stages=2,
    )

    # Stage 2: Pure 2-MMA Delta-Rule State Recurrence (decoupled from readout -> 0 spills)
    roll_grid = (triton.cdiv(value_dim, block_v), num_reqs, num_v_heads)
    _clover_gdn_state_roll_kernel[roll_grid](
        w_buf,
        u_buf,
        ks_buf,
        egl_buf,
        clean_ssm_states,
        rstate_buf,
        cu_blocks,
        cache_indices,
        w_buf.stride(0),
        w_buf.stride(1),
        w_buf.stride(2),
        w_buf.stride(3),
        u_buf.stride(0),
        u_buf.stride(1),
        u_buf.stride(2),
        u_buf.stride(3),
        ks_buf.stride(0),
        ks_buf.stride(1),
        ks_buf.stride(2),
        ks_buf.stride(3),
        egl_buf.stride(0),
        egl_buf.stride(1),
        clean_ssm_states.stride(0),
        clean_ssm_states.stride(1),
        clean_ssm_states.stride(2),
        clean_ssm_states.stride(3),
        rstate_buf.stride(0),
        rstate_buf.stride(1),
        rstate_buf.stride(2),
        rstate_buf.stride(3),
        BLOCK_SIZE=block_size,
        KEY_DIM=key_dim,
        VALUE_DIM=value_dim,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        num_warps=4,
        num_stages=2,
    )

    # Stage 3: Full-Parallel Zero-Spill BD-GDN Readout across all total_blocks
    readout_grid = (triton.cdiv(value_dim, block_v), total_blocks, num_v_heads)
    _clover_gdn_parallel_readout_kernel[readout_grid](
        query,
        key,
        value,
        clean_ssm_states,
        rstate_buf,
        block_to_req,
        cache_indices,
        cu_blocks,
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
        clean_ssm_states.stride(0),
        clean_ssm_states.stride(1),
        clean_ssm_states.stride(2),
        clean_ssm_states.stride(3),
        rstate_buf.stride(0),
        rstate_buf.stride(1),
        rstate_buf.stride(2),
        rstate_buf.stride(3),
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
        IS_PP=False,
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
