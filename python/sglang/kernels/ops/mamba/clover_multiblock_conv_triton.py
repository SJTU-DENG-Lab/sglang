# SPDX-License-Identifier: Apache-2.0
"""Multi-Block read-only bidirectional short-convolution Triton kernel for Clover BD-GDN.

Supports:
- Single-block (R = 1) and ragged Vertical Multi-Block (R >= 1 per request)
- Horizontal Async Block-PP via stage-local transient conv frontier ring
- SM80 (A100), SM86/89 (RTX 3090/4090), SM90 (H100/H200), SM100 (B200)
- Strict Zero-Write guarantee on ``clean_conv_states`` during ACTIVE denoising
- Block-causal locality: right-context taps never cross a block boundary.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=None)
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _clover_multiblock_conv_kernel(
    input_ptr,
    clean_state_ptr,
    frontier_ring_ptr,
    block_to_req_ptr,
    block_prev_blk_ptr,
    cache_indices_ptr,
    frontier_read_slot_ptr,
    frontier_write_slot_ptr,
    weight_ptr,
    bias_ptr,
    right_weight_ptr,
    active_valid_ptr,
    output_ptr,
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
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    INDEPENDENT_SYMMETRIC: tl.constexpr,
    HAS_FRONTIER_RING: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Convolve one diffusion block [blk * B, (blk + 1) * B) for a channel tile.

    Left causal taps (relative_source < 0) come from:
      1. ``block_prev_blk[blk]`` tail in ``input_ptr`` (Vertical Multi-Block, r >= 1)
      2. ``frontier_ring_ptr[frontier_read_slot[blk]]`` (Horizontal Async PP, r >= 1)
      3. ``clean_state_ptr[cache_indices[req]]`` (Leading block b0, read-only)

    Right-context taps (``right_weight_ptr``) are strictly clamped to
    ``token_offsets + distance < BLOCK_SIZE`` (block-causal locality).

    If ``HAS_FRONTIER_RING`` and ``frontier_write_slot[blk] >= 0``, also writes
    this block's trailing ``WIDTH - 1`` raw input tokens into the stage-local
    transient conv frontier ring for the next micro-step's trailing block.
    """
    channel_offsets = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    blk_idx = tl.program_id(1)

    token_offsets = tl.arange(0, BLOCK_T)
    channel_mask = channel_offsets < NUM_CHANNELS
    token_mask = token_offsets < BLOCK_SIZE
    blk_base = blk_idx * BLOCK_SIZE
    token_indices = blk_base + token_offsets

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

    output_active = (
        tl.load(active_valid_ptr + token_indices, mask=token_mask, other=0) != 0
    ) & request_active

    if HAS_BIAS:
        bias = tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(
            tl.float32
        )
    else:
        bias = tl.zeros((BLOCK_C,), dtype=tl.float32)
    accumulator = tl.broadcast_to(bias[None, :], (BLOCK_T, BLOCK_C))

    has_prev_blk = prev_blk >= 0
    safe_prev_blk = tl.maximum(prev_blk, 0)
    use_ring_read = HAS_FRONTIER_RING & (f_read_slot >= 0) & (~has_prev_blk)
    safe_ring_read = tl.maximum(f_read_slot, 0)

    for tap in tl.static_range(WIDTH):
        relative_source = token_offsets + tap - (WIDTH - 1)
        from_current = relative_source >= 0

        # Source A: inside current block
        cur_tok = blk_base + tl.maximum(relative_source, 0)
        cur_valid = (
            tl.load(
                active_valid_ptr + cur_tok,
                mask=token_mask & from_current,
                other=0,
            )
            != 0
        ) & request_active
        cur_val = tl.load(
            input_ptr
            + cur_tok[:, None] * input_stride_t
            + channel_offsets[None, :] * input_stride_c,
            mask=(token_mask & from_current & cur_valid)[:, None]
            & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        # Source B: history from previous block / frontier ring / clean conv state
        # history_offset in [0, WIDTH - 2] corresponds to tail index
        # BLOCK_SIZE - (WIDTH - 1) + history_offset of the preceding block.
        history_offset = relative_source + (WIDTH - 1)
        safe_hist_off = tl.maximum(history_offset, 0)
        need_hist = token_mask & (~from_current) & request_active

        if has_prev_blk:
            prev_tok = safe_prev_blk * BLOCK_SIZE + (
                BLOCK_SIZE - (WIDTH - 1) + safe_hist_off
            )
            prev_valid = (
                tl.load(active_valid_ptr + prev_tok, mask=need_hist, other=0) != 0
            )
            hist_val = tl.load(
                input_ptr
                + prev_tok[:, None] * input_stride_t
                + channel_offsets[None, :] * input_stride_c,
                mask=(need_hist & prev_valid)[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        elif use_ring_read:
            hist_val = tl.load(
                frontier_ring_ptr
                + safe_ring_read * ring_stride_slot
                + channel_offsets[None, :] * ring_stride_c
                + safe_hist_off[:, None] * ring_stride_w,
                mask=need_hist[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            hist_val = tl.load(
                clean_state_ptr
                + safe_cache_index * state_stride_slot
                + channel_offsets[None, :] * state_stride_c
                + safe_hist_off[:, None] * state_stride_w,
                mask=need_hist[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(tl.float32)

        source_val = tl.where(from_current[:, None], cur_val, hist_val)
        weight = tl.load(
            weight_ptr + channel_offsets * weight_stride_c + tap * weight_stride_w,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += source_val * weight[None, :]

    if INDEPENDENT_SYMMETRIC:
        right_acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        for tap in tl.static_range(WIDTH - 1):
            distance = WIDTH - 1 - tap
            right_off = token_offsets + distance
            in_block = token_mask & (right_off < BLOCK_SIZE)
            right_tok = blk_base + tl.minimum(right_off, BLOCK_SIZE - 1)
            right_valid = (
                tl.load(active_valid_ptr + right_tok, mask=in_block, other=0) != 0
            ) & request_active
            right_val = tl.load(
                input_ptr
                + right_tok[:, None] * input_stride_t
                + channel_offsets[None, :] * input_stride_c,
                mask=(in_block & right_valid)[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            r_weight = tl.load(
                right_weight_ptr
                + channel_offsets * right_weight_stride_c
                + (distance - 1) * right_weight_stride_w,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            right_acc += right_val * r_weight[None, :]
        accumulator += right_acc

    output = accumulator * tl.sigmoid(accumulator)
    output = tl.where(output_active[:, None], output, 0.0)
    tl.store(
        output_ptr
        + token_indices[:, None] * output_stride_t
        + channel_offsets[None, :] * output_stride_c,
        output,
        mask=token_mask[:, None] & channel_mask[None, :],
    )

    # Horizontal Async PP: persist raw trailing WIDTH-1 tokens into stage-local
    # transient frontier conv ring without touching clean_conv_states.
    if HAS_FRONTIER_RING:
        if f_write_slot >= 0:
            for hist_idx in tl.static_range(WIDTH - 1):
                src_pos = BLOCK_SIZE - (WIDTH - 1) + hist_idx
                if src_pos >= 0:
                    src_tok = blk_base + src_pos
                    src_valid = (tl.load(active_valid_ptr + src_tok) != 0) & request_active
                    tail_val = tl.load(
                        input_ptr
                        + src_tok * input_stride_t
                        + channel_offsets * input_stride_c,
                        mask=channel_mask & src_valid,
                        other=0.0,
                    )
                    tl.store(
                        frontier_ring_ptr
                        + f_write_slot * ring_stride_slot
                        + channel_offsets * ring_stride_c
                        + hist_idx * ring_stride_w,
                        tail_val,
                        mask=channel_mask,
                    )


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
) -> torch.Tensor:
    """Multi-Block read-only symmetric Conv1D for Clover BD-GDN (SM80-100).

    When ``block_to_req`` is None, assumes one block per request (R = 1),
    providing drop-in compatibility with single-block ``clover_local_memory_conv``.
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
    block_t = triton.next_power_of_2(block_size)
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
        cache_indices,
        frontier_read_slot,
        frontier_write_slot,
        weights,
        bias if bias is not None else mixed_qkv,
        right_weights,
        active_valid_mask,
        output,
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
        NUM_CHANNELS=channels,
        BLOCK_SIZE=block_size,
        WIDTH=width,
        HAS_BIAS=bias is not None,
        INDEPENDENT_SYMMETRIC=independent_symmetric,
        HAS_FRONTIER_RING=has_ring,
        BLOCK_T=block_t,
        BLOCK_C=block_c,
        num_warps=4,
        num_stages=2,
    )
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
