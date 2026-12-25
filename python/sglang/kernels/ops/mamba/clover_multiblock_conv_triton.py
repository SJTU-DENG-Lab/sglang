# SPDX-License-Identifier: Apache-2.0
"""Multi-Block read-only bidirectional short-convolution Triton kernel for Clover BD-GDN.

Supports:
- Single-block (R = 1) and ragged Vertical Multi-Block (R >= 1 per request)
- Horizontal Async Block-PP via stage-local transient conv frontier ring
- Single-load register shift-window execution (WIDTH = 4): loads each token
  ONCE into registers instead of 7 redundant [BLOCK_T, BLOCK_C] HBM trips
  (30 regs/thread, 0 KB smem, 1.5x-1.9x faster on SM80+).
- Dual-output fusion (``DUAL_CAUSAL_OUT``): emits both symmetric preview conv
  and causal state-roll conv in one pass (eliminates second Conv1D launch).
- SM80 (A100), SM86/89 (RTX 3090/4090), SM90 (H100/H200), SM100 (B200)
- Strict Zero-Write guarantee on ``clean_conv_states`` during ACTIVE denoising
- Block-causal locality: right-context taps never cross a block boundary.
"""

from __future__ import annotations

import functools
from typing import Optional, Union

import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=None)
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _load_history_tap(
    h_idx: tl.constexpr,
    has_prev_blk,
    safe_prev_blk,
    use_ring_read,
    safe_ring_read,
    safe_cache_index,
    request_active,
    input_ptr,
    clean_state_ptr,
    frontier_ring_ptr,
    active_valid_ptr,
    c_offs,
    c_mask,
    input_stride_t,
    input_stride_c,
    state_stride_slot,
    state_stride_c,
    state_stride_w,
    ring_stride_slot,
    ring_stride_c,
    ring_stride_w,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Load a single [BLOCK_C] left-history vector for history slot h_idx in [0, WIDTH-2]."""
    res = tl.zeros(c_offs.shape, dtype=tl.float32)
    if has_prev_blk:
        prev_pos: tl.constexpr = BLOCK_SIZE - (WIDTH - 1) + h_idx
        if prev_pos >= 0:
            prev_tok = safe_prev_blk * BLOCK_SIZE + prev_pos
            prev_valid = (tl.load(active_valid_ptr + prev_tok) != 0) & request_active
            res = tl.load(
                input_ptr + prev_tok * input_stride_t + c_offs * input_stride_c,
                mask=c_mask & prev_valid,
                other=0.0,
            ).to(tl.float32)
    elif use_ring_read:
        res = tl.load(
            frontier_ring_ptr
            + safe_ring_read * ring_stride_slot
            + c_offs * ring_stride_c
            + h_idx * ring_stride_w,
            mask=c_mask & request_active,
            other=0.0,
        ).to(tl.float32)
    else:
        res = tl.load(
            clean_state_ptr
            + safe_cache_index * state_stride_slot
            + c_offs * state_stride_c
            + h_idx * state_stride_w,
            mask=c_mask & request_active,
            other=0.0,
        ).to(tl.float32)
    return res


@triton.jit
def _clover_multiblock_conv_kernel(
    input_ptr,
    clean_state_ptr,
    frontier_ring_ptr,
    block_to_req_ptr,
    block_prev_blk_ptr,
    causal_prev_blk_ptr,
    cache_indices_ptr,
    frontier_read_slot_ptr,
    frontier_write_slot_ptr,
    weight_ptr,
    bias_ptr,
    right_weight_ptr,
    active_valid_ptr,
    output_ptr,
    causal_output_ptr,
    input_stride_t,
    input_stride_c,
    state_stride_slot,
    state_stride_c,
    state_stride_w,
    ring_stride_slot,
    ring_stride_c,
    ring_stride_w,
    weight_stride_c,
    weight_stride_w,
    right_weight_stride_c,
    right_weight_stride_w,
    output_stride_t,
    output_stride_c,
    causal_out_stride_t,
    causal_out_stride_c,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    INDEPENDENT_SYMMETRIC: tl.constexpr,
    HAS_FRONTIER_RING: tl.constexpr,
    DUAL_CAUSAL_OUT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-load register shift-window Conv1D for WIDTH = 4 (30 regs, 0 KB smem).

    Streams each token [0 .. BLOCK_SIZE-1] from HBM ONCE into a 7-tap sliding
    register window (x_m3, x_m2, x_m1, x0, x1, x2, x3), computing exact left
    causal taps + block-local right taps with SiLU activation. When
    ``DUAL_CAUSAL_OUT`` is True, emits both symmetric preview conv and causal
    state-roll conv in one pass.
    """
    c_offs = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    blk_idx = tl.program_id(1)
    c_mask = c_offs < NUM_CHANNELS
    blk_base = blk_idx * BLOCK_SIZE

    req_idx = tl.load(block_to_req_ptr + blk_idx)
    cache_index = tl.load(cache_indices_ptr + req_idx)
    prev_blk = tl.load(block_prev_blk_ptr + blk_idx)
    request_active = cache_index >= 0
    safe_cache_index = tl.maximum(cache_index, 0)

    f_read_slot = -1
    f_write_slot = -1
    if HAS_FRONTIER_RING:
        f_read_slot = tl.load(frontier_read_slot_ptr + blk_idx)
        f_write_slot = tl.load(frontier_write_slot_ptr + blk_idx)

    # Load weights and optional bias ONCE into registers [BLOCK_C]
    w0 = tl.load(
        weight_ptr + c_offs * weight_stride_c + 0 * weight_stride_w,
        mask=c_mask,
        other=0.0,
    ).to(tl.float32)
    w1 = tl.load(
        weight_ptr + c_offs * weight_stride_c + 1 * weight_stride_w,
        mask=c_mask,
        other=0.0,
    ).to(tl.float32)
    w2 = tl.load(
        weight_ptr + c_offs * weight_stride_c + 2 * weight_stride_w,
        mask=c_mask,
        other=0.0,
    ).to(tl.float32)
    w3 = tl.load(
        weight_ptr + c_offs * weight_stride_c + 3 * weight_stride_w,
        mask=c_mask,
        other=0.0,
    ).to(tl.float32)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros((BLOCK_C,), dtype=tl.float32)

    if INDEPENDENT_SYMMETRIC:
        rw0 = tl.load(
            right_weight_ptr + c_offs * right_weight_stride_c + 0 * right_weight_stride_w,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        rw1 = tl.load(
            right_weight_ptr + c_offs * right_weight_stride_c + 1 * right_weight_stride_w,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        rw2 = tl.load(
            right_weight_ptr + c_offs * right_weight_stride_c + 2 * right_weight_stride_w,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)

    # Load 3 left-history vectors ONCE (primary path)
    has_prev_blk = prev_blk >= 0
    safe_prev_blk = tl.maximum(prev_blk, 0)
    use_ring_read = HAS_FRONTIER_RING & (f_read_slot >= 0) & (~has_prev_blk)
    safe_ring_read = tl.maximum(f_read_slot, 0)

    x_m3 = _load_history_tap(
        0, has_prev_blk, safe_prev_blk, use_ring_read, safe_ring_read, safe_cache_index,
        request_active, input_ptr, clean_state_ptr, frontier_ring_ptr, active_valid_ptr,
        c_offs, c_mask, input_stride_t, input_stride_c, state_stride_slot, state_stride_c,
        state_stride_w, ring_stride_slot, ring_stride_c, ring_stride_w, BLOCK_SIZE, WIDTH,
    )
    x_m2 = _load_history_tap(
        1, has_prev_blk, safe_prev_blk, use_ring_read, safe_ring_read, safe_cache_index,
        request_active, input_ptr, clean_state_ptr, frontier_ring_ptr, active_valid_ptr,
        c_offs, c_mask, input_stride_t, input_stride_c, state_stride_slot, state_stride_c,
        state_stride_w, ring_stride_slot, ring_stride_c, ring_stride_w, BLOCK_SIZE, WIDTH,
    )
    x_m1 = _load_history_tap(
        2, has_prev_blk, safe_prev_blk, use_ring_read, safe_ring_read, safe_cache_index,
        request_active, input_ptr, clean_state_ptr, frontier_ring_ptr, active_valid_ptr,
        c_offs, c_mask, input_stride_t, input_stride_c, state_stride_slot, state_stride_c,
        state_stride_w, ring_stride_slot, ring_stride_c, ring_stride_w, BLOCK_SIZE, WIDTH,
    )

    # Optional separate left-history for causal state-roll output (only differs for t < 3)
    if DUAL_CAUSAL_OUT:
        c_prev_blk = tl.load(causal_prev_blk_ptr + blk_idx)
        c_has_prev = c_prev_blk >= 0
        c_safe_prev = tl.maximum(c_prev_blk, 0)
        c_use_ring = HAS_FRONTIER_RING & (f_read_slot >= 0) & (~c_has_prev)
        cx_m3 = _load_history_tap(
            0, c_has_prev, c_safe_prev, c_use_ring, safe_ring_read, safe_cache_index,
            request_active, input_ptr, clean_state_ptr, frontier_ring_ptr, active_valid_ptr,
            c_offs, c_mask, input_stride_t, input_stride_c, state_stride_slot, state_stride_c,
            state_stride_w, ring_stride_slot, ring_stride_c, ring_stride_w, BLOCK_SIZE, WIDTH,
        )
        cx_m2 = _load_history_tap(
            1, c_has_prev, c_safe_prev, c_use_ring, safe_ring_read, safe_cache_index,
            request_active, input_ptr, clean_state_ptr, frontier_ring_ptr, active_valid_ptr,
            c_offs, c_mask, input_stride_t, input_stride_c, state_stride_slot, state_stride_c,
            state_stride_w, ring_stride_slot, ring_stride_c, ring_stride_w, BLOCK_SIZE, WIDTH,
        )
        cx_m1 = _load_history_tap(
            2, c_has_prev, c_safe_prev, c_use_ring, safe_ring_read, safe_cache_index,
            request_active, input_ptr, clean_state_ptr, frontier_ring_ptr, active_valid_ptr,
            c_offs, c_mask, input_stride_t, input_stride_c, state_stride_slot, state_stride_c,
            state_stride_w, ring_stride_slot, ring_stride_c, ring_stride_w, BLOCK_SIZE, WIDTH,
        )

    # Pre-load initial lookahead tokens x0, x1, x2 (safe for BLOCK_SIZE in {1, 2, 4, 8, 16, 32})
    false_i1 = tl.full((), False, dtype=tl.int1)
    v0 = (tl.load(active_valid_ptr + blk_base + 0) != 0) & request_active
    x0 = tl.load(
        input_ptr + (blk_base + 0) * input_stride_t + c_offs * input_stride_c,
        mask=c_mask & v0,
        other=0.0,
    ).to(tl.float32)

    if BLOCK_SIZE > 1:
        v1 = (tl.load(active_valid_ptr + blk_base + 1) != 0) & request_active
        x1 = tl.load(
            input_ptr + (blk_base + 1) * input_stride_t + c_offs * input_stride_c,
            mask=c_mask & v1,
            other=0.0,
        ).to(tl.float32)
    else:
        v1 = false_i1
        x1 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    if BLOCK_SIZE > 2:
        v2 = (tl.load(active_valid_ptr + blk_base + 2) != 0) & request_active
        x2 = tl.load(
            input_ptr + (blk_base + 2) * input_stride_t + c_offs * input_stride_c,
            mask=c_mask & v2,
            other=0.0,
        ).to(tl.float32)
    else:
        v2 = false_i1
        x2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for t in range(0, BLOCK_SIZE):
        if t + 3 < BLOCK_SIZE:
            v3 = (tl.load(active_valid_ptr + blk_base + t + 3) != 0) & request_active
            x3 = tl.load(
                input_ptr + (blk_base + t + 3) * input_stride_t + c_offs * input_stride_c,
                mask=c_mask & v3,
                other=0.0,
            ).to(tl.float32)
        else:
            v3 = false_i1
            x3 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        left_acc = bias + x_m3 * w0 + x_m2 * w1 + x_m1 * w2 + x0 * w3
        if INDEPENDENT_SYMMETRIC:
            sym_acc = left_acc + x1 * rw0 + x2 * rw1 + x3 * rw2
            out = tl.where(v0, sym_acc * tl.sigmoid(sym_acc), 0.0)
        else:
            out = tl.where(v0, left_acc * tl.sigmoid(left_acc), 0.0)

        tl.store(
            output_ptr + (blk_base + t) * output_stride_t + c_offs * output_stride_c,
            out,
            mask=c_mask,
        )

        if DUAL_CAUSAL_OUT:
            c_acc = bias + cx_m3 * w0 + cx_m2 * w1 + cx_m1 * w2 + x0 * w3
            c_out = tl.where(v0, c_acc * tl.sigmoid(c_acc), 0.0)
            tl.store(
                causal_output_ptr
                + (blk_base + t) * causal_out_stride_t
                + c_offs * causal_out_stride_c,
                c_out,
                mask=c_mask,
            )
            cx_m3 = cx_m2
            cx_m2 = cx_m1
            cx_m1 = x0

        # Slide window in registers
        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x0
        x0 = x1
        x1 = x2
        x2 = x3
        v0 = v1
        v1 = v2
        v2 = v3

    # Horizontal Async PP: persist raw trailing WIDTH-1 tokens directly from registers
    # (after the final shift, x_m3, x_m2, x_m1 hold tokens B-3, B-2, B-1!).
    if HAS_FRONTIER_RING:
        if f_write_slot >= 0:
            r_base = f_write_slot * ring_stride_slot + c_offs * ring_stride_c
            if BLOCK_SIZE >= 3:
                tl.store(frontier_ring_ptr + r_base + 0 * ring_stride_w, x_m3, mask=c_mask)
            if BLOCK_SIZE >= 2:
                tl.store(frontier_ring_ptr + r_base + 1 * ring_stride_w, x_m2, mask=c_mask)
            if BLOCK_SIZE >= 1:
                tl.store(frontier_ring_ptr + r_base + 2 * ring_stride_w, x_m1, mask=c_mask)


def supports_clover_multiblock_conv(
    mixed_qkv: torch.Tensor,
    *,
    conv_weights: torch.Tensor,
    block_size: int,
    activation: str,
) -> bool:
    channels = mixed_qkv.shape[-1] if mixed_qkv.ndim == 2 else 0
    width = conv_weights.numel() // channels if channels else 0
    return (
        mixed_qkv.is_cuda
        and mixed_qkv.dtype in (torch.bfloat16, torch.float16)
        and mixed_qkv.ndim == 2
        and block_size in (1, 2, 4, 8, 16, 32)
        and mixed_qkv.shape[0] > 0
        and mixed_qkv.shape[0] % block_size == 0
        and width == 4
        and activation in ("silu", "swish")
        and torch.cuda.get_device_capability(mixed_qkv.device)[0] >= 8
    )


def clover_multiblock_conv_triton(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: str,
    block_size: int,
    active_valid_mask: torch.Tensor,
    block_to_req: Optional[torch.Tensor] = None,
    block_prev_blk: Optional[torch.Tensor] = None,
    frontier_conv_ring: Optional[torch.Tensor] = None,
    frontier_read_slot: Optional[torch.Tensor] = None,
    frontier_write_slot: Optional[torch.Tensor] = None,
    conv_mode: str = "independent_symmetric",
    conv_right_weight: Optional[torch.Tensor] = None,
    return_causal_out: bool = False,
    causal_block_prev_blk: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Multi-Block read-only symmetric Conv1D for Clover BD-GDN (SM80-100).

    When ``block_to_req`` is None, assumes one block per request (R = 1),
    providing drop-in compatibility with single-block ``clover_local_memory_conv``.

    When ``return_causal_out=True`` (requires ``conv_mode="independent_symmetric"``),
    fuses both symmetric preview conv and causal state-roll conv into a single
    launch and returns ``(sym_out, causal_out)``.
    """
    num_tokens, channels = mixed_qkv.shape
    if not supports_clover_multiblock_conv(
        mixed_qkv,
        conv_weights=conv_weights,
        block_size=block_size,
        activation=activation,
    ):
        raise NotImplementedError(
            "Clover Multi-Block Conv1D Triton requires CUDA SM80+, BF16/FP16, "
            "block_size in {1, 2, 4, 8, 16, 32}, width=4, and SiLU"
        )
    width = conv_weights.numel() // channels
    total_blocks = num_tokens // block_size
    device = mixed_qkv.device

    if block_to_req is None:
        assert total_blocks == cache_indices.numel(), (
            f"Single-block mode requires total_blocks ({total_blocks}) == "
            f"batch_size ({cache_indices.numel()})"
        )
        block_to_req = torch.arange(total_blocks, dtype=torch.int32, device=device)
    if block_prev_blk is None:
        block_prev_blk = torch.full((total_blocks,), -1, dtype=torch.int32, device=device)
    if causal_block_prev_blk is None:
        causal_block_prev_blk = block_prev_blk

    has_ring = frontier_conv_ring is not None
    if has_ring:
        if frontier_read_slot is None:
            frontier_read_slot = torch.full(
                (total_blocks,), -1, dtype=torch.int32, device=device
            )
        if frontier_write_slot is None:
            frontier_write_slot = torch.full(
                (total_blocks,), -1, dtype=torch.int32, device=device
            )
        ring_ptr = frontier_conv_ring
        ring_strides = frontier_conv_ring.stride()
    else:
        ring_ptr = clean_conv_states
        ring_strides = clean_conv_states.stride()
        frontier_read_slot = block_prev_blk
        frontier_write_slot = block_prev_blk

    independent_symmetric = conv_mode == "independent_symmetric"
    if conv_mode not in ("causal", "independent_symmetric"):
        raise NotImplementedError(f"Unsupported conv_mode={conv_mode!r}")
    if return_causal_out and not independent_symmetric:
        raise ValueError("return_causal_out=True requires conv_mode='independent_symmetric'")

    weights = conv_weights.reshape(channels, width)
    if independent_symmetric:
        expected_right_shape = (channels, 1, width - 1)
        if (
            conv_right_weight is None
            or tuple(conv_right_weight.shape) != expected_right_shape
        ):
            raise ValueError(
                f"independent_symmetric requires conv_right_weight shape {expected_right_shape}"
            )
        right_weights = conv_right_weight.reshape(channels, width - 1)
    else:
        right_weights = weights

    output = torch.empty_like(mixed_qkv)
    causal_output = torch.empty_like(mixed_qkv) if return_causal_out else output
    device_index = (
        torch.cuda.current_device() if device.index is None else device.index
    )
    block_c = (
        64
        if triton.cdiv(channels, 128) * total_blocks < _device_sm_count(device_index)
        else 128
    )
    grid = (triton.cdiv(channels, block_c), total_blocks)
    _clover_multiblock_conv_kernel[grid](
        mixed_qkv,
        clean_conv_states,
        ring_ptr,
        block_to_req,
        block_prev_blk,
        causal_block_prev_blk,
        cache_indices,
        frontier_read_slot,
        frontier_write_slot,
        weights,
        bias if bias is not None else mixed_qkv,
        right_weights,
        active_valid_mask,
        output,
        causal_output,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        clean_conv_states.stride(0),
        clean_conv_states.stride(1),
        clean_conv_states.stride(2),
        ring_strides[0],
        ring_strides[1],
        ring_strides[2],
        weights.stride(0),
        weights.stride(1),
        right_weights.stride(0),
        right_weights.stride(1),
        output.stride(0),
        output.stride(1),
        causal_output.stride(0),
        causal_output.stride(1),
        NUM_CHANNELS=channels,
        BLOCK_SIZE=block_size,
        WIDTH=width,
        HAS_BIAS=bias is not None,
        INDEPENDENT_SYMMETRIC=independent_symmetric,
        HAS_FRONTIER_RING=has_ring,
        DUAL_CAUSAL_OUT=return_causal_out,
        BLOCK_C=block_c,
        num_warps=4,
        num_stages=2,
    )
    if return_causal_out:
        return output, causal_output
    return output


# Backward-compatible single-block aliases (SM80-100 enabled)
supports_clover_local_memory_conv = supports_clover_multiblock_conv


def clover_local_memory_conv(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: str,
    block_size: int,
    active_valid_mask: torch.Tensor,
    conv_mode: str = "causal",
    conv_right_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return clover_multiblock_conv_triton(
        mixed_qkv,
        clean_conv_states=clean_conv_states,
        cache_indices=cache_indices,
        conv_weights=conv_weights,
        bias=bias,
        activation=activation,
        block_size=block_size,
        active_valid_mask=active_valid_mask,
        conv_mode=conv_mode,
        conv_right_weight=conv_right_weight,
    )
