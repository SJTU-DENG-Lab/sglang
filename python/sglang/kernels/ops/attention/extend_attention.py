# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""
Memory-efficient attention for prefill.
It supports page size = 1 and prefill with KV cache (i.e. extend).
"""

import functools
import logging
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.decode_attention import _extract_kv_strides
from sglang.kernels.ops.attention.dflash_block_splitkv import dflash_block_splitkv
from sglang.kernels.ops.attention.score_mod import unpack_aux_tensors
from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip

_is_hip = is_hip()
_is_gfx95 = _is_hip and is_gfx95_supported()
_is_gfx1250 = _is_hip and is_gfx1250_supported()

logger = logging.getLogger(__name__)


# DFlash draft blocks (Muse Spark DFlash2 at TP8) on gfx950 take the split-KV kernel.
def _gfx1250_try_gfx95():
    import os as _os

    if _os.environ.get("SGLANG_ROCM_MUSE_GFX1250_TRY_GFX95", "1") != "1":
        return False
    try:
        import torch as _t

        return "gfx1250" in _t.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False


_use_dflash_block_splitkv = (
    _is_gfx95 or _gfx1250_try_gfx95()
) and envs.SGLANG_ROCM_MUSE_DFLASH_SPLITKV.get()
_dflash_block_splitkv_logged: set = set()


@functools.lru_cache(maxsize=None)
def _dllm_device_props(device_index: int) -> tuple[int, int]:
    """Return cached (multi_processor_count, shared_memory_per_block_optin)."""
    props = torch.cuda.get_device_properties(device_index)
    return int(props.multi_processor_count), int(props.shared_memory_per_block_optin)

try:
    _triton_version_parts = tuple(
        int(part) for part in triton.__version__.split(".")[:2]
    )
except (AttributeError, ValueError):
    _triton_version_parts = (0, 0)
_is_triton_ge_37 = _triton_version_parts >= (3, 7)


def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):
    """
    Get block sizes and configuration for extend attention kernels.

    Args:
        Lq: Query head dimension
        Lv: Value head dimension

    Returns:
        tuple: (BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps)
    """
    # Determine BLOCK_DMODEL and BLOCK_DPE based on head dimension
    if Lq == 576:
        BLOCK_DMODEL = 512
        BLOCK_DPE = 64
    elif Lq == 288:
        BLOCK_DMODEL = 256
        BLOCK_DPE = 32
    elif Lq == 192:
        BLOCK_DMODEL = 128
        BLOCK_DPE = 64
    else:
        BLOCK_DMODEL = triton.next_power_of_2(Lq)
        BLOCK_DPE = 0

    BLOCK_DV = triton.next_power_of_2(Lv)

    # Determine BLOCK_M, BLOCK_N, and num_warps based on hardware
    if _is_hip:
        if _is_gfx95 and _is_triton_ge_37 and Lq == 576 and Lv == 512:
            # Triton 3.7's N64 codegen reaches 512 VGPRs and spills 472 bytes
            # of scratch on gfx950. N32 keeps BLOCK_M/launch work unchanged,
            # uses <=433 VGPRs without scratch, and restores the isolated
            # late-prefill kernel from ~12.57 ms to ~5.24 ms.
            BLOCK_M, BLOCK_N = (64, 32)
            num_warps = 4
        elif _is_gfx95 and Lq <= 256:
            # gfx950 (CDNA4), head_dim <= 256: every workgroup streams the whole
            # prefix, so a larger query tile halves the KV bytes read per call;
            # BLOCK_M / num_warps = 16 rows per warp is exactly one MFMA tile at
            # matrix_instr_nonkdim=16. Measured on MI350X at head_dim 64, 128, 256.
            BLOCK_M, BLOCK_N = (128, 64)
            num_warps = 8
        else:
            BLOCK_M, BLOCK_N = (64, 64)
            num_warps = 4
    else:
        arch = current_arch()
        if arch.is_sm(12):
            # sm120 workstation Blackwell architecture (RTX Pro 6000) has a much smaller shared memory size (100K)
            if Lq <= 128:
                BLOCK_M, BLOCK_N = (64, 128)
            elif Lq <= 256:
                BLOCK_M, BLOCK_N = (64, 64)
            else:
                BLOCK_M, BLOCK_N = (32, 32)
        elif arch.is_sm(10):
            # Blackwell data-center architecture (GB200, B200, sm_100a)
            # sm_100a has different register constraints from Hopper; Hopper block sizes
            # cause PTX register exhaustion (>255 regs) for large head dims (Lq=512).
            if Lq <= 256:
                BLOCK_M, BLOCK_N = (64, 64)
            else:
                BLOCK_M, BLOCK_N = (16, 64)
        elif arch.is_sm_at_least(9):
            # Hopper architecture (H100, etc.)
            if Lq <= 128:
                BLOCK_M, BLOCK_N = (128, 64)
            elif Lq <= 256:
                BLOCK_M, BLOCK_N = (64, 64)
            else:
                BLOCK_M, BLOCK_N = (32, 64)
        elif arch.is_sm_at_least(8):
            # Ampere architecture (A100, etc.)
            # sm86/sm89 has a much smaller shared memory size (100K) than sm80 (160K)
            if arch.is_sm(8, 9) or arch.is_sm(8, 6):
                if Lq <= 128:
                    BLOCK_M, BLOCK_N = (64, 128)
                elif Lq <= 256:
                    BLOCK_M, BLOCK_N = (64, 64)
                else:
                    BLOCK_M, BLOCK_N = (32, 32)
            else:
                if Lq <= 128:
                    BLOCK_M, BLOCK_N = (128, 128)
                elif Lq <= 256:
                    BLOCK_M, BLOCK_N = (64, 64)
                else:
                    BLOCK_M, BLOCK_N = (32, 64)
        else:
            # Older architectures
            BLOCK_M, BLOCK_N = (64, 64) if Lq <= 128 else (32, 32)

        num_warps = 4 if Lq <= 64 else 8

    return BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps


def _get_num_stages_for_extend_attention(
    Lq: int, Lv: int, block_n: int | None = None
) -> int:
    if _is_gfx95 and Lq == 192 and Lv == 128:
        return 2
    if (
        _is_gfx95
        and Lq == 576
        and Lv == 512
        and (block_n == 32 or (block_n is None and _is_triton_ge_37))
    ):
        return 2
    return 1


def _compact_extend_q_tiles_per_head(
    *,
    batch_size: int,
    max_len_extend: int,
    total_extend_tokens: int,
    block_m: int,
    extend_seq_lens_cpu=None,
) -> int | None:
    """Return compact query tiles per head when it reduces launch work.

    The legacy extend grid is rectangular -- ``batch_size * cdiv(max_len_extend,
    BLOCK_M)`` -- so in a ragged mixed-prefill batch every short row pays tile
    work sized by the longest row. This computes the *compact* tile count
    (``sum_i cdiv(extend_len_i, BLOCK_M)``), i.e. work proportional to the real
    per-request lengths. That is the same ragged-aware launch the flash-attn
    varlen kernels (used by the aiter backend via ``flash_attn_varlen_func`` /
    ``mha_batch_prefill_func``) already get from their cu_seqlens scheduler --
    this closes that triton-vs-flash-attn gap rather than inventing a new
    technique. Returns ``None`` (keep the legacy grid) when compacting would not
    reduce launch work, e.g. a uniform batch.
    """
    if batch_size <= 1 or max_len_extend <= 0:
        return None

    legacy_tiles = batch_size * triton.cdiv(max_len_extend, block_m)
    if legacy_tiles <= 0:
        return None

    if extend_seq_lens_cpu is not None:
        if isinstance(extend_seq_lens_cpu, torch.Tensor):
            extend_seq_lens_cpu = extend_seq_lens_cpu.tolist()
        if len(extend_seq_lens_cpu) < batch_size:
            return None
        compact_tiles = sum(
            triton.cdiv(max(0, int(extend_seq_lens_cpu[i])), block_m)
            for i in range(batch_size)
        )
    else:
        if total_extend_tokens == batch_size * max_len_extend:
            return None
        compact_tiles = (total_extend_tokens + batch_size * (block_m - 1)) // block_m

    if compact_tiles <= 0 or compact_tiles >= legacy_tiles:
        return None
    return int(compact_tiles)


@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _copy_unified_indices_kernel(
    # Input buffers
    prefix_kv_indptr,
    prefix_kv_indices,
    extend_start_loc,
    extend_seq_lens,
    extend_kv_indices,
    unified_kv_indptr,
    # Output buffer
    unified_kv_indices,
    # Size
    bs,
):
    """
    Triton kernel to copy indices to unified buffer (parallel per sequence).
    Each thread block processes one sequence with vectorized loads/stores.
    """
    pid = tl.program_id(0)

    if pid >= bs:
        return

    # Load sequence info
    prefix_start = tl.load(prefix_kv_indptr + pid)
    prefix_end = tl.load(prefix_kv_indptr + pid + 1)
    extend_start = tl.load(extend_start_loc + pid)
    extend_len = tl.load(extend_seq_lens + pid)

    prefix_len = prefix_end - prefix_start
    unified_start = tl.load(unified_kv_indptr + pid)

    # Copy indices in vectorized chunks
    BLOCK_SIZE: tl.constexpr = 128

    # Process prefix indices
    for block_start in range(0, prefix_len, BLOCK_SIZE):
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < prefix_len

        src_idx = prefix_start + offs
        dst_idx = unified_start + offs

        vals = tl.load(prefix_kv_indices + src_idx, mask=mask, other=0)
        tl.store(unified_kv_indices + dst_idx, vals, mask=mask)

    # Process extend indices
    for block_start in range(0, extend_len, BLOCK_SIZE):
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < extend_len

        src_idx = extend_start + offs
        dst_idx = unified_start + prefix_len + offs

        vals = tl.load(extend_kv_indices + src_idx, mask=mask, other=0)
        tl.store(unified_kv_indices + dst_idx, vals, mask=mask)


@triton.jit
def _align_window_kv_kernel(
    window_kv_indptr,
    window_kv_indices,
    aligned_kv_indptr,
    pad,
    aligned_kv_indices,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    src_start = tl.load(window_kv_indptr + pid)
    num_keys = tl.load(window_kv_indptr + pid + 1) - src_start
    dst_start = tl.load(aligned_kv_indptr + pid)
    cur_pad = tl.load(pad + pid)
    for off in range(0, num_keys + cur_pad, BLOCK):
        j = off + tl.arange(0, BLOCK)
        mask = j < num_keys + cur_pad
        val = tl.load(
            window_kv_indices + src_start + tl.maximum(j - cur_pad, 0), mask=mask
        )
        tl.store(aligned_kv_indices + dst_start + j, val, mask=mask)


def align_window_kv_to_tiles(
    window_kv_indptr: torch.Tensor,
    window_kv_indices: torch.Tensor,
    window_start_pos: torch.Tensor,
    bs: int,
    tile: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad each request's window KV list with copies of its first key so the list
    starts on an absolute multiple of ``tile`` (a multiple of every BLOCK_N). The
    unified kernel then sums a chunked prefill's keys in the same tiles as an
    unchunked one; the copies sit before the window and are masked out."""
    pad = window_start_pos[:bs] % tile
    lens = window_kv_indptr[1 : bs + 1] - window_kv_indptr[:bs] + pad
    aligned_kv_indptr = torch.zeros_like(window_kv_indptr[: bs + 1])
    aligned_kv_indptr[1:] = torch.cumsum(lens, dim=0)
    # Upper bound on the padded length, so no device-to-host sync is needed.
    aligned_kv_indices = torch.empty(
        window_kv_indices.numel() + bs * (tile - 1),
        dtype=window_kv_indices.dtype,
        device=window_kv_indices.device,
    )
    _align_window_kv_kernel[(bs,)](
        window_kv_indptr,
        window_kv_indices,
        aligned_kv_indptr,
        pad,
        aligned_kv_indices,
        BLOCK=128,
    )
    return aligned_kv_indptr, aligned_kv_indices


def build_unified_kv_indices(
    prefix_kv_indptr: torch.Tensor,
    prefix_kv_indices: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_kv_indices: torch.Tensor,
    bs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build unified KV indices efficiently:
    - Use PyTorch's optimized cumsum (NVIDIA CUB) for indptr
    - Use Triton kernel for parallel index copying

    Returns:
        (unified_kv_indptr, unified_kv_indices, prefix_lens)
    """
    device = prefix_kv_indptr.device

    prefix_lens = prefix_kv_indptr[1 : bs + 1] - prefix_kv_indptr[:bs]

    # Create unified_kv_indptr avoiding direct assignment (for CUDA graph compatibility)
    unified_lens = prefix_lens + extend_seq_lens[:bs]
    unified_kv_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(unified_lens, dim=0),
        ]
    )

    max_unified_len = len(prefix_kv_indices) + len(extend_kv_indices)

    unified_kv_indices = torch.empty(max_unified_len, dtype=torch.int64, device=device)

    # Launch Triton kernel for parallel index copying
    _copy_unified_indices_kernel[(bs,)](
        prefix_kv_indptr,
        prefix_kv_indices,
        extend_start_loc,
        extend_seq_lens,
        extend_kv_indices,
        unified_kv_indptr,
        unified_kv_indices,
        bs,
    )

    return unified_kv_indptr, unified_kv_indices, prefix_lens


@triton.jit
def _fwd_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    O_Extend,
    LSE_Extend,
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    mask_ptr,
    mask_indptr,
    sink_ptr,
    window_kv_offset_ptr,
    block_boundary_ptr,
    sm_scale,
    k_scale,
    v_scale,
    kv_group_num,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_obs,
    stride_oh,
    stride_lse_bs,
    stride_lse_h,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    # Page-aware strides (used when PAGE_SIZE > 1).
    stride_buf_kpage,
    stride_buf_ktok,
    stride_buf_vpage,
    stride_buf_vtok,
    compact_batch_size,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_N_PREFIX: tl.constexpr,
    USE_CUSTOM_MASK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    USE_BLOCK_MASK: tl.constexpr,
    SKIP_PREFIX_CUSTOM_MASK: tl.constexpr,
    STORE_LSE: tl.constexpr,
    SKIP_PREFIX: tl.constexpr,
    SKIP_EXTEND: tl.constexpr,
    STORE_TRANSPOSE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    USE_COMPACT_TILE_GRID: tl.constexpr,
    USE_EXP2: tl.constexpr,
    USE_FP8_PREFIX: tl.constexpr,
    USE_FP8_EXTEND: tl.constexpr,
    FP8_MAX: tl.constexpr,
    IS_GFX1250: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 1,
    IDENTITY_KV_INDICES: tl.constexpr = False,
    BF16_DOT: tl.constexpr = False,
    SCORE_MOD: tl.constexpr = None,
    Aux0=None,
    aux0_stride_t=0,
    aux0_stride_h=0,
    aux0_len=0,
    valid_extend_lens_ptr=None,
    causal_prefix_lens_ptr=None,
    IS_BLOCK_CAUSAL: tl.constexpr = False,
    DLLM_BLOCK_SIZE: tl.constexpr = 0,
    HAS_VALID_EXTEND_LENS: tl.constexpr = False,
    HAS_CAUSAL_PREFIX_LENS: tl.constexpr = False,
):
    if USE_COMPACT_TILE_GRID:
        output_tile = tl.program_id(0)
        cur_head = tl.program_id(1)

        cur_seq = tl.full((), 0, tl.int64)
        cum_tiles = tl.full((), 0, tl.int64)
        found = tl.full((), 0, tl.int32)
        while (cur_seq < compact_batch_size) & (found == 0):
            seq_q_start = tl.load(qo_indptr + cur_seq)
            seq_q_end = tl.load(qo_indptr + cur_seq + 1)
            seq_q_len = seq_q_end - seq_q_start
            seq_tiles = (seq_q_len + BLOCK_M - 1) // BLOCK_M
            next_cum_tiles = cum_tiles + seq_tiles
            if next_cum_tiles > output_tile:
                found = 1
            else:
                cum_tiles = next_cum_tiles
                cur_seq = cur_seq + 1

        if found == 0:
            return

        cur_block_m = output_tile - cum_tiles
    else:
        cur_seq = tl.program_id(0)
        cur_head = tl.program_id(1)
        cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx
    cur_seq_len = cur_seq_len_prefix + cur_seq_len_extend

    # Grid axis 2 spans the batch-max extend length; all stores are masked by mask_m.
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    cur_seq_valid_extend = cur_seq_len_extend
    if HAS_VALID_EXTEND_LENS:
        cur_seq_valid_extend = tl.minimum(
            cur_seq_len_extend, tl.load(valid_extend_lens_ptr + cur_seq)
        )
        if cur_block_m * BLOCK_M >= cur_seq_valid_extend:
            offs_m_zero = tl.arange(0, BLOCK_M)
            offs_dv_zero = tl.arange(0, BLOCK_DV)
            mask_m_zero = (cur_block_m * BLOCK_M + offs_m_zero) < cur_seq_len_extend
            mask_dv_zero = offs_dv_zero < Lv
            offs_o_zero = (
                (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m_zero[:, None])
                * stride_obs
                + cur_head * stride_oh
                + offs_dv_zero[None, :]
            )
            zeros = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
            if STORE_TRANSPOSE:
                tl.store(
                    O_Extend + offs_o_zero.T,
                    zeros.T,
                    mask=(mask_m_zero[:, None] & mask_dv_zero[None, :]).T,
                )
            else:
                tl.store(
                    O_Extend + offs_o_zero,
                    zeros,
                    mask=mask_m_zero[:, None] & mask_dv_zero[None, :],
                )
            return

    if USE_CUSTOM_MASK:
        cur_seq_mask_start_idx = tl.load(mask_indptr + cur_seq)
    block_boundary = -1
    block_end = -1
    if USE_BLOCK_MASK:
        block_boundary = tl.load(block_boundary_ptr + 2 * cur_seq)
        block_end = tl.load(block_boundary_ptr + 2 * cur_seq + 1)

    # For SWA, we should only load the mask in the sliding window
    window_kv_offset = 0
    if USE_CUSTOM_MASK and SLIDING_WINDOW_SIZE > 0:
        window_kv_offset = tl.load(window_kv_offset_ptr + cur_seq)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    valid_m = (
        (cur_block_m * BLOCK_M + offs_m) < cur_seq_valid_extend
        if HAS_VALID_EXTEND_LENS
        else mask_m
    )

    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    if xai_temperature_len > 0:
        offs_qidx = cur_seq_len_prefix + cur_block_m * BLOCK_M + offs_m
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        xai_temperature_reg = tl.where(
            offs_qidx > xai_temperature_len,
            tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale,
            1.0,
        )

    offs_q = (
        (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
        * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(
        Q_Extend + offs_q, mask=(mask_m[:, None]) & (mask_d[None, :]), other=0.0
    )

    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        offs_qpe = (
            (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
            * stride_qbs
            + cur_head * stride_qh
            + offs_dpe[None, :]
        )
        qpe = tl.load(Q_Extend + offs_qpe, mask=mask_m[:, None], other=0.0)

    # stage 1: compute scores with prefix
    offs_n = tl.arange(0, BLOCK_N)
    # The FP8 prefix sweep can use a wider tile than the current-token sweep.
    offs_n_prefix = tl.arange(0, BLOCK_N_PREFIX)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    prefix_end = 0 if SKIP_PREFIX else cur_seq_len_prefix
    for start_n in range(0, prefix_end, BLOCK_N_PREFIX):
        start_n = tl.multiple_of(start_n, BLOCK_N_PREFIX)
        mask_n = (start_n + offs_n_prefix) < cur_seq_len_prefix

        final_mask = valid_m[:, None] & mask_n[None, :]
        if USE_CUSTOM_MASK and not SKIP_PREFIX_CUSTOM_MASK:
            custom_mask = tl.load(
                mask_ptr
                + cur_seq_mask_start_idx
                + (cur_block_m * BLOCK_M + offs_m[:, None])
                * (cur_seq_len + window_kv_offset)
                + window_kv_offset
                + start_n
                + offs_n_prefix[None, :],
                mask=(mask_m[:, None] & mask_n[None, :]),
                other=0,
            )
            # The mask buffer is int8; narrow it to i1, since a score_mod hands
            # final_mask to tl.load, which rejects an i8 mask.
            final_mask &= custom_mask != 0
        if SLIDING_WINDOW_SIZE > 0:
            # Add mask where q_id <= kv_id + sliding_window_size
            # q_id = prefix_len + cur_m, kv_id = cur_n
            window_mask = (
                cur_seq_len_prefix + cur_block_m * BLOCK_M + offs_m[:, None]
            ) <= (start_n + offs_n_prefix[None, :] + SLIDING_WINDOW_SIZE)
            final_mask &= window_mask

        SKIP_TILE = False
        if (USE_CUSTOM_MASK and not SKIP_PREFIX_CUSTOM_MASK) or SLIDING_WINDOW_SIZE > 0:
            SKIP_TILE = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0

        if not SKIP_TILE:
            if IDENTITY_KV_INDICES:
                offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n_prefix
            else:
                offs_kv_loc = tl.load(
                    kv_indices + cur_seq_kv_start_idx + start_n + offs_n_prefix,
                    mask=mask_n,
                    other=0,
                )
            # Callers may pass int32 kv_indices; slot * stride overflows int32
            # once slot >= 2^31 / stride (2M tokens at 8 heads x 128 dim).
            offs_kv_loc = offs_kv_loc.to(tl.int64)

            # Page-aware KV address math. At PAGE_SIZE==1
            # (legacy / non-shared / shared-at-ps=1), Triton specializes
            # the else-branch away — byte-identical SASS to today.
            if PAGE_SIZE == 1:
                # load k in transposed way
                offs_buf_k = (
                    offs_kv_loc[None, :] * stride_buf_kbs
                    + cur_kv_head * stride_buf_kh
                    + offs_d[:, None]
                )
            else:
                page_id = offs_kv_loc // PAGE_SIZE
                tok_in_p = offs_kv_loc % PAGE_SIZE
                offs_buf_k = (
                    page_id[None, :] * stride_buf_kpage
                    + tok_in_p[None, :] * stride_buf_ktok
                    + cur_kv_head * stride_buf_kh
                    + offs_d[:, None]
                )
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(mask_n[None, :]) & (mask_d[:, None]),
                other=0.0,
            )
            # gfx1250: triton tl.dot(fp8, fp8) returns garbage (~1e34+) for contraction
            # dim K>=128 (K=64 ok). This prefix read fires when a radix-cache prefix is
            # reused (prefill reads the cached fp8 KV), and the MLA nope dot has K=512,
            # so we must upcast the fp8 K to q's dtype and dot in bf16 rather than
            # downcasting q to fp8. No-op for a bf16 cache. (Do NOT revert to q.to(fp8).)
            # On all other platforms keep the original q.to(k.dtype) downcast, unless
            # BF16_DOT asks for the same upcast so that q and the dots stay BF16.
            # TODO: drop IS_GFX1250 here once the gfx1250 fp8 tl.dot issue is resolved.
            if IS_GFX1250 or BF16_DOT:
                qk = tl.dot(q, k.to(q.dtype))
            else:
                qk = tl.dot(q.to(k.dtype), k)
            if BLOCK_DPE > 0:
                if PAGE_SIZE == 1:
                    offs_kpe = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_dpe[:, None]
                    )
                else:
                    offs_kpe = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_dpe[:, None]
                    )
                kpe = tl.load(
                    K_Buffer + offs_kpe,
                    mask=mask_n[None, :],
                    other=0.0,
                )
                if IS_GFX1250 or BF16_DOT:
                    qk += tl.dot(qpe, kpe.to(qpe.dtype))
                else:
                    qk += tl.dot(qpe.to(kpe.dtype), kpe)
            if USE_EXP2:
                qk *= sm_scale * k_scale * LOG2E
            else:
                qk *= sm_scale * k_scale

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            if xai_temperature_len > 0:
                qk *= xai_temperature_reg[:, None]

            if SCORE_MOD is not None:
                qk = SCORE_MOD(
                    qk,
                    (cur_seq_len_prefix + cur_block_m * BLOCK_M + offs_m)[:, None],
                    start_n + offs_n_prefix[None, :],
                    (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m)[
                        :, None
                    ],
                    cur_head,
                    final_mask,
                    Aux0,
                    aux0_stride_t,
                    aux0_stride_h,
                    aux0_len,
                )

            qk = tl.where(final_mask, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)

            if USE_EXP2:
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
            else:
                re_scale = tl.exp(e_max - n_e_max)
                p = tl.exp(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            if PAGE_SIZE == 1:
                offs_buf_v = (
                    offs_kv_loc[:, None] * stride_buf_vbs
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
            else:
                offs_buf_v = (
                    page_id[:, None] * stride_buf_vpage
                    + tok_in_p[:, None] * stride_buf_vtok
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            if USE_FP8_PREFIX:
                p_dot = (p * FP8_MAX).to(v.dtype)
                acc = acc * re_scale[:, None] + tl.dot(p_dot, v) * (v_scale / FP8_MAX)
            else:
                # keep softmax weights p in fp32 for the P·V dot (do not downcast to bf16)
                # on gfx1250; on other platforms restore the original p.to(v.dtype) cast.
                # TODO: remove this branch once the gfx1250 bf16 P·V issue is resolved.
                if IS_GFX1250:
                    dot = tl.dot(p, v.to(tl.float32), out_dtype=tl.float32)
                elif BF16_DOT:
                    dot = tl.dot(p.to(q.dtype), v.to(q.dtype))
                else:
                    dot = tl.dot(p.to(v.dtype), v)
                acc = acc * re_scale[:, None] + dot * v_scale

            e_max = n_e_max

    # stage 2: compute the triangle / block-causal part

    if IS_BLOCK_CAUSAL:
        q_last = tl.minimum(
            cur_seq_valid_extend - 1, (cur_block_m + 1) * BLOCK_M - 1
        )
        q_last = tl.maximum(q_last, 0)
        cur_block_m_end = tl.minimum(
            cur_seq_valid_extend,
            (q_last // DLLM_BLOCK_SIZE + 1) * DLLM_BLOCK_SIZE,
        )
    else:
        cur_block_m_end = (
            cur_seq_valid_extend
            if not IS_CAUSAL
            else tl.minimum(cur_seq_valid_extend, (cur_block_m + 1) * BLOCK_M)
        )
    if USE_BLOCK_MASK:
        cur_block_m_end = tl.where(
            block_boundary >= 0, cur_seq_valid_extend, cur_block_m_end
        )
    extend_end = 0 if SKIP_EXTEND else cur_block_m_end
    # Causal or not, the mask below keeps (q, kv) only if q <= kv + SLIDING_WINDOW_SIZE,
    # so no tile under this floor holds an unmasked element -- tight for any
    # BLOCK_M/BLOCK_N. SKIP_TILE already zeroes them; bounding the loop also drops
    # their cross-wave tl.max.
    extend_start = 0
    if SLIDING_WINDOW_SIZE > 0:
        extend_start = (
            tl.maximum(cur_block_m * BLOCK_M - SLIDING_WINDOW_SIZE, 0) // BLOCK_N
        ) * BLOCK_N
    for start_n in range(extend_start, extend_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_block_m_end

        final_mask = valid_m[:, None] & mask_n[None, :]
        if USE_CUSTOM_MASK:
            custom_mask = tl.load(
                mask_ptr
                + cur_seq_mask_start_idx
                + (cur_block_m * BLOCK_M + offs_m[:, None])
                * (cur_seq_len + window_kv_offset)
                + window_kv_offset
                + cur_seq_len_prefix
                + start_n
                + offs_n[None, :],
                mask=(valid_m[:, None] & mask_n[None, :]),
                other=0,
            )
            # int8 -> i1 before the &=; see the prefix loop above.
            custom_mask = (custom_mask != 0) & valid_m[:, None] & mask_n[None, :]
            final_mask &= custom_mask
        elif IS_BLOCK_CAUSAL:
            q_pos = cur_block_m * BLOCK_M + offs_m[:, None]
            k_pos = start_n + offs_n[None, :]
            q_blk = q_pos // DLLM_BLOCK_SIZE
            k_blk = k_pos // DLLM_BLOCK_SIZE
            if HAS_CAUSAL_PREFIX_LENS:
                cur_causal_len = tl.load(causal_prefix_lens_ptr + cur_seq)
                mask_block_causal = (
                    tl.where(q_pos < cur_causal_len, k_pos <= q_pos, k_blk <= q_blk)
                    & valid_m[:, None]
                    & mask_n[None, :]
                )
            else:
                mask_block_causal = (k_blk <= q_blk) & valid_m[:, None] & mask_n[None, :]
            final_mask &= mask_block_causal
        elif IS_CAUSAL:
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (
                start_n + offs_n[None, :]
            )
            if USE_BLOCK_MASK:
                # state keys are visible to every row;
                # question rows see every key of the prompt, never a generated one
                q_abs = cur_seq_len_prefix + cur_block_m * BLOCK_M + offs_m[:, None]
                k_abs = cur_seq_len_prefix + start_n + offs_n[None, :]
                mask_causual |= (block_boundary >= 0) & (
                    (k_abs < block_boundary)
                    | ((q_abs >= block_boundary) & (k_abs < block_end))
                )
            mask_causual &= valid_m[:, None] & mask_n[None, :]
            final_mask &= mask_causual
        else:
            mask_non_causal = valid_m[:, None] & mask_n[None, :]
            final_mask &= mask_non_causal

        if SLIDING_WINDOW_SIZE > 0:
            if not IS_CAUSAL:
                window_mask = (
                    (cur_block_m * BLOCK_M + offs_m[:, None])
                    <= (start_n + offs_n[None, :] + SLIDING_WINDOW_SIZE)
                ) & (
                    (start_n + offs_n[None, :])
                    <= (cur_block_m * BLOCK_M + offs_m[:, None] + SLIDING_WINDOW_SIZE)
                )
            else:
                window_mask = (cur_block_m * BLOCK_M + offs_m[:, None]) <= (
                    start_n + offs_n[None, :] + SLIDING_WINDOW_SIZE
                )
            final_mask &= window_mask

        SKIP_TILE = False
        if USE_CUSTOM_MASK or USE_BLOCK_MASK or SLIDING_WINDOW_SIZE > 0:
            SKIP_TILE = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0

        if not SKIP_TILE:
            # load k in transposed way
            offs_k = (
                (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(
                K_Extend + offs_k, mask=(mask_n[None, :]) & (mask_d[:, None]), other=0.0
            )

            qk = tl.dot(q, k, out_dtype=tl.float32)
            if BLOCK_DPE > 0:
                offs_kpe = (
                    (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                    + cur_kv_head * stride_kh
                    + offs_dpe[:, None]
                )
                kpe = tl.load(
                    K_Extend + offs_kpe,
                    mask=mask_n[None, :],
                    other=0.0,
                )
                qk += tl.dot(qpe, kpe)

            if USE_EXP2:
                qk *= sm_scale * LOG2E
            else:
                qk *= sm_scale

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            if xai_temperature_len > 0:
                qk *= xai_temperature_reg[:, None]

            if SCORE_MOD is not None:
                qk = SCORE_MOD(
                    qk,
                    (cur_seq_len_prefix + cur_block_m * BLOCK_M + offs_m)[:, None],
                    cur_seq_len_prefix + start_n + offs_n[None, :],
                    (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m)[
                        :, None
                    ],
                    cur_head,
                    final_mask,
                    Aux0,
                    aux0_stride_t,
                    aux0_stride_h,
                    aux0_len,
                )

            qk = tl.where(final_mask, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)

            if USE_EXP2:
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
            else:
                re_scale = tl.exp(e_max - n_e_max)
                p = tl.exp(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            offs_v = (
                (cur_seq_extend_start_idx + start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0
            )
            if USE_FP8_EXTEND:
                p_dot = (p * FP8_MAX).to(v.dtype)
                acc = acc * re_scale[:, None] + tl.dot(p_dot, v) * (1.0 / FP8_MAX)
            else:
                # keep softmax weights p in fp32 for the P·V dot (do not downcast to bf16)
                # on gfx1250; on other platforms restore the original p.to(v.dtype) cast.
                # TODO: remove this branch once the gfx1250 bf16 P·V issue is resolved.
                if IS_GFX1250:
                    dot = tl.dot(p, v.to(tl.float32), out_dtype=tl.float32)
                else:
                    dot = tl.dot(p.to(v.dtype), v)
                acc = acc * re_scale[:, None] + dot

            e_max = n_e_max

    if HAS_SINK:
        cur_sink = tl.load(sink_ptr + cur_head)
        if USE_EXP2:
            deno += tl.exp2(cur_sink * LOG2E - e_max)
        else:
            deno += tl.exp(cur_sink - e_max)

    # A ragged prefix chunk can be empty for some requests. Represent an empty
    # partial as output=0 and LSE=-inf so merge_state ignores it exactly.
    no_kv = deno == 0.0

    if STORE_LSE:
        offs_lse = (
            cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m
        ) * stride_lse_bs + cur_head * stride_lse_h
        if USE_EXP2:
            lse = tl.log(deno) + e_max * LN2
        else:
            lse = tl.log(deno) + e_max
        lse = tl.where(no_kv, float("-inf"), lse)
        tl.store(LSE_Extend + offs_lse, lse, mask=mask_m)

    offs_o = (
        (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
        * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    deno_safe = tl.where(no_kv, 1.0, deno)
    out_val = (
        tl.where(valid_m[:, None], acc / deno_safe[:, None], 0.0)
        if HAS_VALID_EXTEND_LENS
        else (acc / deno_safe[:, None])
    )
    if STORE_TRANSPOSE:
        tl.store(
            O_Extend + offs_o.T,
            out_val.T,
            mask=(mask_m[:, None] & mask_dv[None, :]).T,
        )
    else:
        tl.store(
            O_Extend + offs_o,
            out_val,
            mask=mask_m[:, None] & mask_dv[None, :],
        )


@triton.jit
def _fwd_kernel_dllm_prefill_fast(
    Q,
    K,
    V,
    O,
    qo_indptr,
    valid_extend_lens_ptr,
    sm_scale,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_obs,
    stride_oh,
    KV_GROUP_NUM: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DLLM_BLOCK_SIZE: tl.constexpr,
    NUM_BLOCKS_M: tl.constexpr,
    EVEN_D: tl.constexpr,
    HAS_VALID_EXTEND_LENS: tl.constexpr,
):
    """Fast pure-prefill Block-Causal attention (prefix_len == 0).

    - Reverse M-block dispatch: heavy tail blocks issue first so light early
      blocks backfill the final SM wave.
    - Split interior/diagonal loops: every key in ``[0, n_full)`` is 100%
      visible to every query row in the CTA, eliminating per-element masking
      and unlocking 128-bit vectorized loads over the bulk of the sequence.
    """
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_block_m = NUM_BLOCKS_M - 1 - tl.program_id(2)
    cur_kv_head = cur_head // KV_GROUP_NUM
    LOG2E: tl.constexpr = 1.4426950408889634

    q_start = tl.load(qo_indptr + cur_seq)
    seq_len = tl.load(qo_indptr + cur_seq + 1) - q_start
    m_start = cur_block_m * BLOCK_M
    if m_start >= seq_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)

    q_pos = m_start + offs_m
    mask_m = q_pos < seq_len
    valid_len = seq_len
    if HAS_VALID_EXTEND_LENS:
        valid_len = tl.minimum(seq_len, tl.load(valid_extend_lens_ptr + cur_seq))
        if m_start >= valid_len:
            offs_o_zero = (
                (q_start + q_pos[:, None]) * stride_obs
                + cur_head * stride_oh
                + offs_dv[None, :]
            )
            tl.store(
                O + offs_o_zero,
                tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32),
                mask=(
                    mask_m[:, None]
                    if EVEN_D
                    else (mask_m[:, None] & (offs_dv[None, :] < Lv))
                ),
            )
            return
    valid_m = q_pos < valid_len if HAS_VALID_EXTEND_LENS else mask_m

    offs_q = (
        (q_start + q_pos[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    if EVEN_D:
        q = tl.load(Q + offs_q, mask=valid_m[:, None], other=0.0)
    else:
        q = tl.load(
            Q + offs_q,
            mask=valid_m[:, None] & (offs_d[None, :] < Lq),
            other=0.0,
        )

    qk_scale = sm_scale * LOG2E
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    first_blk_end = tl.minimum(
        valid_len, (m_start // DLLM_BLOCK_SIZE + 1) * DLLM_BLOCK_SIZE
    )
    q_last = tl.maximum(0, tl.minimum(valid_len - 1, m_start + BLOCK_M - 1))
    kv_end = tl.minimum(valid_len, (q_last // DLLM_BLOCK_SIZE + 1) * DLLM_BLOCK_SIZE)
    n_full = (first_blk_end // BLOCK_N) * BLOCK_N

    # PASS 1: 100% unmasked interior tiles
    for start_n in range(0, n_full, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_kn = start_n + offs_n
        offs_k = (
            (q_start + offs_kn[None, :]) * stride_kbs
            + cur_kv_head * stride_kh
            + offs_d[:, None]
        )
        if EVEN_D:
            k = tl.load(K + offs_k)
        else:
            k = tl.load(K + offs_k, mask=offs_d[:, None] < Lq, other=0.0)
        qk = tl.dot(q, k, out_dtype=tl.float32) * qk_scale
        row_max = tl.max(qk, 1)
        n_e_max = tl.maximum(row_max, e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)

        offs_v = (
            (q_start + offs_kn[:, None]) * stride_vbs
            + cur_kv_head * stride_vh
            + offs_dv[None, :]
        )
        if EVEN_D:
            v = tl.load(V + offs_v)
        else:
            v = tl.load(V + offs_v, mask=offs_dv[None, :] < Lv, other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        e_max = n_e_max

    # PASS 2: block-causal diagonal and tail tiles
    q_blk = q_pos[:, None] // DLLM_BLOCK_SIZE
    for start_n in range(n_full, kv_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_kn = start_n + offs_n
        mask_n = offs_kn < kv_end
        offs_k = (
            (q_start + offs_kn[None, :]) * stride_kbs
            + cur_kv_head * stride_kh
            + offs_d[:, None]
        )
        if EVEN_D:
            k = tl.load(K + offs_k, mask=mask_n[None, :], other=0.0)
        else:
            k = tl.load(
                K + offs_k,
                mask=mask_n[None, :] & (offs_d[:, None] < Lq),
                other=0.0,
            )
        qk = tl.dot(q, k, out_dtype=tl.float32) * qk_scale
        k_blk = offs_kn[None, :] // DLLM_BLOCK_SIZE
        final_mask = valid_m[:, None] & mask_n[None, :] & (k_blk <= q_blk)
        qk = tl.where(final_mask, qk, float("-inf"))
        row_max = tl.max(qk, 1)
        row_max = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max, e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)

        offs_v = (
            (q_start + offs_kn[:, None]) * stride_vbs
            + cur_kv_head * stride_vh
            + offs_dv[None, :]
        )
        if EVEN_D:
            v = tl.load(V + offs_v, mask=mask_n[:, None], other=0.0)
        else:
            v = tl.load(
                V + offs_v,
                mask=mask_n[:, None] & (offs_dv[None, :] < Lv),
                other=0.0,
            )
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        e_max = n_e_max

    deno_safe = tl.where(deno == 0.0, 1.0, deno)
    out = (
        tl.where(valid_m[:, None], acc / deno_safe[:, None], 0.0)
        if HAS_VALID_EXTEND_LENS
        else (acc / deno_safe[:, None])
    )
    offs_o = (
        (q_start + q_pos[:, None]) * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    if EVEN_D:
        tl.store(O + offs_o, out, mask=mask_m[:, None])
    else:
        tl.store(O + offs_o, out, mask=mask_m[:, None] & (offs_dv[None, :] < Lv))


@triton.jit
def _fwd_kernel_dllm_gqa_grouped(
    Q_Extend,
    K_Extend,
    V_Extend,
    O_Extend,
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    valid_extend_lens_ptr,
    sm_scale,
    k_scale,
    v_scale,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_obs,
    stride_oh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_buf_kpage,
    stride_buf_ktok,
    stride_buf_vpage,
    stride_buf_vtok,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DLLM_BLOCK_SIZE: tl.constexpr,
    IS_BLOCK_CAUSAL: tl.constexpr,
    HAS_VALID_EXTEND_LENS: tl.constexpr,
    EVEN_D: tl.constexpr = True,
    PAGE_SIZE: tl.constexpr = 1,
    IDENTITY_KV_INDICES: tl.constexpr = False,
    BF16_DOT: tl.constexpr = False,
    USE_V_SCALE: tl.constexpr = False,
):
    """GQA-grouped block-causal extend attention kernel (fast exp2 + unmasked interior).

    CTA ownership is L2-swizzled as ``(q_token_tile, kv_head, req)`` so all Q
    tiles of the same ``(req, kv_head)`` execute concurrently and share the
    same prefix KV cache in L2. Flattening ``(q_token, q_head_within_kv_group)``
    into ``BLOCK_M = BLOCK_Q * KV_GROUP_NUM`` lets one K/V tile load serve all
    ``KV_GROUP_NUM`` query heads.
    """
    cur_q_tile = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    cur_seq = tl.program_id(2)
    LOG2E: tl.constexpr = 1.4426950408889634

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_q_tile * BLOCK_Q >= cur_seq_len_extend:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    q_tok_in_tile = offs_m // KV_GROUP_NUM
    q_head_in_group = offs_m % KV_GROUP_NUM
    q_rel = cur_q_tile * BLOCK_Q + q_tok_in_tile
    cur_head = cur_kv_head * KV_GROUP_NUM + q_head_in_group

    mask_m = q_rel < cur_seq_len_extend
    if EVEN_D:
        mask_d = None
        mask_dv = None
    else:
        mask_d = offs_d < Lq
        mask_dv = offs_dv < Lv

    cur_seq_valid_extend = cur_seq_len_extend
    if HAS_VALID_EXTEND_LENS:
        cur_seq_valid_extend = tl.minimum(
            cur_seq_len_extend, tl.load(valid_extend_lens_ptr + cur_seq)
        )
        if cur_q_tile * BLOCK_Q >= cur_seq_valid_extend:
            offs_o_zero = (
                (cur_seq_extend_start_idx + q_rel[:, None]) * stride_obs
                + cur_head[:, None] * stride_oh
                + offs_dv[None, :]
            )
            tl.store(
                O_Extend + offs_o_zero,
                tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32),
                mask=(
                    mask_m[:, None]
                    if EVEN_D
                    else (mask_m[:, None] & mask_dv[None, :])
                ),
            )
            return

    valid_m = q_rel < cur_seq_valid_extend if HAS_VALID_EXTEND_LENS else mask_m

    offs_q = (
        (cur_seq_extend_start_idx + q_rel[:, None]) * stride_qbs
        + cur_head[:, None] * stride_qh
        + offs_d[None, :]
    )
    if EVEN_D:
        q = tl.load(Q_Extend + offs_q, mask=valid_m[:, None], other=0.0)
    else:
        q = tl.load(
            Q_Extend + offs_q, mask=valid_m[:, None] & mask_d[None, :], other=0.0
        )

    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    qk_scale_log2 = sm_scale * LOG2E
    qk_scale_pre_log2 = sm_scale * k_scale * LOG2E

    # Stage 1: attend to committed paged prefix KV (loaded once per KV group).
    # - D <= 128 (LLaDA2/DMax): split unmasked interior + tail so interior tiles
    #   issue unpredicated 128-bit cp.async vectorized loads (~640 GB/s).
    # - D > 128 (Clover D=256): single unified loop avoids LLVM CFG live-range
    #   splitting across the duplicated tail block (eliminates 266-294 spills!).
    UNMASKED_INTERIOR: tl.constexpr = BLOCK_DMODEL <= 128
    if SLIDING_WINDOW_SIZE <= 0:
        if UNMASKED_INTERIOR:
            full_prefix_end = (cur_seq_len_prefix // BLOCK_N) * BLOCK_N
            for start_n in range(0, full_prefix_end, BLOCK_N):
                start_n = tl.multiple_of(start_n, BLOCK_N)
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + start_n + offs_n
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                if EVEN_D:
                    k = tl.load(K_Buffer + offs_buf_k)
                else:
                    k = tl.load(K_Buffer + offs_buf_k, mask=mask_d[:, None], other=0.0)
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = logit_cap * tanh((qk * (sm_scale * k_scale)) / logit_cap) * LOG2E
                else:
                    qk *= qk_scale_pre_log2

                row_max = tl.max(qk, 1)
                n_e_max = tl.maximum(row_max, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                if EVEN_D:
                    v = tl.load(V_Buffer + offs_buf_v)
                else:
                    v = tl.load(V_Buffer + offs_buf_v, mask=mask_dv[None, :], other=0.0)
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max

            if full_prefix_end < cur_seq_len_prefix:
                mask_n = (full_prefix_end + offs_n) < cur_seq_len_prefix
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + full_prefix_end + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + full_prefix_end + offs_n,
                        mask=mask_n,
                        other=0,
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=mask_n[None, :]
                    if EVEN_D
                    else (mask_n[None, :] & mask_d[:, None]),
                    other=0.0,
                )
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = logit_cap * tanh((qk * (sm_scale * k_scale)) / logit_cap) * LOG2E
                else:
                    qk *= qk_scale_pre_log2
                qk = tl.where(mask_n[None, :], qk, float("-inf"))

                row_max = tl.max(qk, 1)
                n_e_max = tl.maximum(row_max, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=(
                        mask_n[:, None]
                        if EVEN_D
                        else (mask_n[:, None] & mask_dv[None, :])
                    ),
                    other=0.0,
                )
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max
        else:
            for start_n in range(0, cur_seq_len_prefix, BLOCK_N):
                start_n = tl.multiple_of(start_n, BLOCK_N)
                mask_n = (start_n + offs_n) < cur_seq_len_prefix
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
                        mask=mask_n,
                        other=0,
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=mask_n[None, :]
                    if EVEN_D
                    else (mask_n[None, :] & mask_d[:, None]),
                    other=0.0,
                )
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = logit_cap * tanh((qk * (sm_scale * k_scale)) / logit_cap) * LOG2E
                else:
                    qk *= qk_scale_pre_log2
                if start_n + BLOCK_N > cur_seq_len_prefix:
                    qk = tl.where(mask_n[None, :], qk, float("-inf"))

                row_max = tl.max(qk, 1)
                n_e_max = tl.maximum(row_max, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=(
                        mask_n[:, None]
                        if EVEN_D
                        else (mask_n[:, None] & mask_dv[None, :])
                    ),
                    other=0.0,
                )
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max
    else:
        for start_n in range(0, cur_seq_len_prefix, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_seq_len_prefix
            window_mask = (cur_seq_len_prefix + q_rel[:, None]) <= (
                start_n + offs_n[None, :] + SLIDING_WINDOW_SIZE
            )
            final_mask = valid_m[:, None] & mask_n[None, :] & window_mask
            skip_tile = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0

            if not skip_tile:
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
                        mask=mask_n,
                        other=0,
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=mask_n[None, :]
                    if EVEN_D
                    else (mask_n[None, :] & mask_d[:, None]),
                    other=0.0,
                )
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = (
                        logit_cap
                        * tanh((qk * (sm_scale * k_scale)) / logit_cap)
                        * LOG2E
                    )
                else:
                    qk *= qk_scale_pre_log2
                qk = tl.where(final_mask, qk, float("-inf"))

                row_max = tl.max(qk, 1)
                row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
                n_e_max = tl.maximum(row_max_fixed, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=mask_n[:, None]
                    if EVEN_D
                    else (mask_n[:, None] & mask_dv[None, :]),
                    other=0.0,
                )
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(
                        p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32
                    )
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max

    if USE_V_SCALE:
        acc *= v_scale

    # Stage 2: attend to current dense extend tokens with block-causal masking
    q_last = tl.minimum(cur_seq_valid_extend - 1, (cur_q_tile + 1) * BLOCK_Q - 1)
    q_last = tl.maximum(q_last, 0)
    if IS_BLOCK_CAUSAL:
        cur_block_m_end = tl.minimum(
            cur_seq_valid_extend,
            (q_last // DLLM_BLOCK_SIZE + 1) * DLLM_BLOCK_SIZE,
        )
    else:
        cur_block_m_end = cur_seq_valid_extend

    extend_start = 0
    if SLIDING_WINDOW_SIZE > 0:
        extend_start = (
            tl.maximum(cur_q_tile * BLOCK_Q - SLIDING_WINDOW_SIZE, 0) // BLOCK_N
        ) * BLOCK_N

    NEED_BLK_MASK: tl.constexpr = (
        IS_BLOCK_CAUSAL
        and (BLOCK_Q > DLLM_BLOCK_SIZE or (DLLM_BLOCK_SIZE % BLOCK_Q != 0))
    )
    for start_n in range(extend_start, cur_block_m_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_block_m_end
        final_mask = valid_m[:, None] & mask_n[None, :]
        if NEED_BLK_MASK:
            q_blk = q_rel[:, None] // DLLM_BLOCK_SIZE
            k_blk = (start_n + offs_n[None, :]) // DLLM_BLOCK_SIZE
            final_mask &= k_blk <= q_blk
        if SLIDING_WINDOW_SIZE > 0:
            window_mask = q_rel[:, None] <= (
                start_n + offs_n[None, :] + SLIDING_WINDOW_SIZE
            )
            final_mask &= window_mask

        offs_k = (
            (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
            + cur_kv_head * stride_kh
            + offs_d[:, None]
        )
        k = tl.load(
            K_Extend + offs_k,
            mask=mask_n[None, :] if EVEN_D else (mask_n[None, :] & mask_d[:, None]),
            other=0.0,
        )
        qk = tl.dot(q, k, out_dtype=tl.float32)
        if logit_cap > 0:
            qk = logit_cap * tanh((qk * sm_scale) / logit_cap) * LOG2E
        else:
            qk *= qk_scale_log2
        qk = tl.where(final_mask, qk, float("-inf"))

        row_max = tl.max(qk, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)

        offs_v = (
            (cur_seq_extend_start_idx + start_n + offs_n[:, None]) * stride_vbs
            + cur_kv_head * stride_vh
            + offs_dv[None, :]
        )
        v = tl.load(
            V_Extend + offs_v,
            mask=mask_n[:, None] if EVEN_D else (mask_n[:, None] & mask_dv[None, :]),
            other=0.0,
        )
        acc = tl.dot(
            p.to(v.dtype), v, acc=acc * re_scale[:, None], out_dtype=tl.float32
        )
        e_max = n_e_max

    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    out_val = (
        tl.where(valid_m[:, None], acc / deno_safe[:, None], 0.0)
        if HAS_VALID_EXTEND_LENS
        else (acc / deno_safe[:, None])
    )
    offs_o = (
        (cur_seq_extend_start_idx + q_rel[:, None]) * stride_obs
        + cur_head[:, None] * stride_oh
        + offs_dv[None, :]
    )
    tl.store(
        O_Extend + offs_o,
        out_val,
        mask=mask_m[:, None] if EVEN_D else (mask_m[:, None] & mask_dv[None, :]),
    )


@triton.jit
def _fwd_kernel_dllm_splitkv_stage1(
    Q_Extend,
    K_Extend,
    V_Extend,
    Partial_O,  # [total_q, H_q, NUM_KV_SPLITS, Lv] fp32
    Partial_LSE,  # [total_q, H_q, NUM_KV_SPLITS] fp32 (base-2 log-sum-exp!)
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    valid_extend_lens_ptr,
    sm_scale,
    k_scale,
    v_scale,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_po_tok,
    stride_po_h,
    stride_po_split,
    stride_plse_tok,
    stride_plse_h,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_buf_kpage,
    stride_buf_ktok,
    stride_buf_vpage,
    stride_buf_vtok,
    NUM_KV_SPLITS: tl.constexpr,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DLLM_BLOCK_SIZE: tl.constexpr,
    HAS_VALID_EXTEND_LENS: tl.constexpr,
    EVEN_D: tl.constexpr = True,
    PAGE_SIZE: tl.constexpr = 1,
    IDENTITY_KV_INDICES: tl.constexpr = False,
    BF16_DOT: tl.constexpr = False,
    USE_V_SCALE: tl.constexpr = False,
):
    """Split-KV + GQA-grouped Block-Causal Stage 1 kernel (L2-swizzled + zero-spill)."""
    q_split_pid = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    cur_seq = tl.program_id(2)
    LOG2E: tl.constexpr = 1.4426950408889634

    cur_q_tile = q_split_pid // NUM_KV_SPLITS
    cur_split = q_split_pid % NUM_KV_SPLITS

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    if cur_q_tile * BLOCK_Q >= cur_seq_len_extend:
        return

    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    q_tok_in_tile = offs_m // KV_GROUP_NUM
    q_head_in_group = offs_m % KV_GROUP_NUM
    q_rel = cur_q_tile * BLOCK_Q + q_tok_in_tile
    cur_head = cur_kv_head * KV_GROUP_NUM + q_head_in_group

    mask_m = q_rel < cur_seq_len_extend
    if EVEN_D:
        mask_d = None
        mask_dv = None
    else:
        mask_d = offs_d < Lq
        mask_dv = offs_dv < Lv

    cur_seq_valid_extend = cur_seq_len_extend
    if HAS_VALID_EXTEND_LENS:
        cur_seq_valid_extend = tl.minimum(
            cur_seq_len_extend, tl.load(valid_extend_lens_ptr + cur_seq)
        )
        if cur_q_tile * BLOCK_Q >= cur_seq_valid_extend:
            offs_plse = (
                (cur_seq_extend_start_idx + q_rel) * stride_plse_tok
                + cur_head * stride_plse_h
                + cur_split
            )
            tl.store(
                Partial_LSE + offs_plse,
                tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
                mask=mask_m,
            )
            return

    valid_m = q_rel < cur_seq_valid_extend if HAS_VALID_EXTEND_LENS else mask_m

    # Partition prefix [0, cur_seq_len_prefix) into NUM_KV_SPLITS BLOCK_N-aligned slices.
    # Enforce >= 512 prefix tokens per active split so CUDA Graphs captured with
    # large NUM_KV_SPLITS collapse cleanly onto split 0 when replayed at short prefixes!
    num_prefix_blocks = tl.cdiv(cur_seq_len_prefix, BLOCK_N)
    min_blks_per_split: tl.constexpr = 512 // BLOCK_N if 512 >= BLOCK_N else 1
    blocks_per_split = tl.maximum(
        tl.cdiv(num_prefix_blocks, NUM_KV_SPLITS), min_blks_per_split
    )
    split_blk_start = cur_split * blocks_per_split
    split_blk_end = tl.minimum(split_blk_start + blocks_per_split, num_prefix_blocks)
    prefix_start = split_blk_start * BLOCK_N
    prefix_end = tl.minimum(split_blk_end * BLOCK_N, cur_seq_len_prefix)

    # Fast exit if this split has neither prefix work nor extend work (cur_split > 0)
    if prefix_start >= prefix_end and cur_split > 0:
        offs_plse = (
            (cur_seq_extend_start_idx + q_rel) * stride_plse_tok
            + cur_head * stride_plse_h
            + cur_split
        )
        tl.store(
            Partial_LSE + offs_plse,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=mask_m,
        )
        return

    offs_q = (
        (cur_seq_extend_start_idx + q_rel[:, None]) * stride_qbs
        + cur_head[:, None] * stride_qh
        + offs_d[None, :]
    )
    if EVEN_D:
        q = tl.load(Q_Extend + offs_q, mask=valid_m[:, None], other=0.0)
    else:
        q = tl.load(
            Q_Extend + offs_q, mask=valid_m[:, None] & mask_d[None, :], other=0.0
        )

    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    qk_scale_log2 = sm_scale * LOG2E
    qk_scale_pre_log2 = sm_scale * k_scale * LOG2E

    # Prefix slice assigned to this split:
    # - D <= 128: unmasked interior + tail (vectorized 128-bit cp.async)
    # - D > 128: single unified loop (0 spills on D=256!)
    UNMASKED_INTERIOR: tl.constexpr = BLOCK_DMODEL <= 128
    if SLIDING_WINDOW_SIZE <= 0:
        if UNMASKED_INTERIOR:
            full_end = prefix_start + ((prefix_end - prefix_start) // BLOCK_N) * BLOCK_N
            for start_n in range(prefix_start, full_end, BLOCK_N):
                start_n = tl.multiple_of(start_n, BLOCK_N)
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + start_n + offs_n
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                if EVEN_D:
                    k = tl.load(K_Buffer + offs_buf_k)
                else:
                    k = tl.load(K_Buffer + offs_buf_k, mask=mask_d[:, None], other=0.0)
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = logit_cap * tanh((qk * (sm_scale * k_scale)) / logit_cap) * LOG2E
                else:
                    qk *= qk_scale_pre_log2

                row_max = tl.max(qk, 1)
                n_e_max = tl.maximum(row_max, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                if EVEN_D:
                    v = tl.load(V_Buffer + offs_buf_v)
                else:
                    v = tl.load(V_Buffer + offs_buf_v, mask=mask_dv[None, :], other=0.0)
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max

            if full_end < prefix_end:
                mask_n = (full_end + offs_n) < prefix_end
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + full_end + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + full_end + offs_n,
                        mask=mask_n,
                        other=0,
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=mask_n[None, :]
                    if EVEN_D
                    else (mask_n[None, :] & mask_d[:, None]),
                    other=0.0,
                )
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = logit_cap * tanh((qk * (sm_scale * k_scale)) / logit_cap) * LOG2E
                else:
                    qk *= qk_scale_pre_log2
                qk = tl.where(mask_n[None, :], qk, float("-inf"))

                row_max = tl.max(qk, 1)
                n_e_max = tl.maximum(row_max, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=(
                        mask_n[:, None]
                        if EVEN_D
                        else (mask_n[:, None] & mask_dv[None, :])
                    ),
                    other=0.0,
                )
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max
        else:
            for start_n in range(prefix_start, prefix_end, BLOCK_N):
                start_n = tl.multiple_of(start_n, BLOCK_N)
                mask_n = (start_n + offs_n) < prefix_end
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
                        mask=mask_n,
                        other=0,
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=mask_n[None, :]
                    if EVEN_D
                    else (mask_n[None, :] & mask_d[:, None]),
                    other=0.0,
                )
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = logit_cap * tanh((qk * (sm_scale * k_scale)) / logit_cap) * LOG2E
                else:
                    qk *= qk_scale_pre_log2
                if start_n + BLOCK_N > prefix_end:
                    qk = tl.where(mask_n[None, :], qk, float("-inf"))

                row_max = tl.max(qk, 1)
                n_e_max = tl.maximum(row_max, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=(
                        mask_n[:, None]
                        if EVEN_D
                        else (mask_n[:, None] & mask_dv[None, :])
                    ),
                    other=0.0,
                )
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max
    else:
        for start_n in range(prefix_start, prefix_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < prefix_end
            window_mask = (cur_seq_len_prefix + q_rel[:, None]) <= (
                start_n + offs_n[None, :] + SLIDING_WINDOW_SIZE
            )
            final_mask = valid_m[:, None] & mask_n[None, :] & window_mask
            skip_tile = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0

            if not skip_tile:
                if IDENTITY_KV_INDICES:
                    offs_kv_loc = cur_seq_kv_start_idx + start_n + offs_n
                else:
                    offs_kv_loc = tl.load(
                        kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
                        mask=mask_n,
                        other=0,
                    )
                offs_kv_loc = offs_kv_loc.to(tl.int64)
                if PAGE_SIZE == 1:
                    offs_buf_k = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                else:
                    page_id = offs_kv_loc // PAGE_SIZE
                    tok_in_p = offs_kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_d[:, None]
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=mask_n[None, :]
                    if EVEN_D
                    else (mask_n[None, :] & mask_d[:, None]),
                    other=0.0,
                )
                if BF16_DOT:
                    qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32)
                else:
                    qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
                if logit_cap > 0:
                    qk = (
                        logit_cap
                        * tanh((qk * (sm_scale * k_scale)) / logit_cap)
                        * LOG2E
                    )
                else:
                    qk *= qk_scale_pre_log2
                qk = tl.where(final_mask, qk, float("-inf"))

                row_max = tl.max(qk, 1)
                row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
                n_e_max = tl.maximum(row_max_fixed, e_max)
                re_scale = tl.exp2(e_max - n_e_max)
                p = tl.exp2(qk - n_e_max[:, None])
                deno = deno * re_scale + tl.sum(p, 1)

                if PAGE_SIZE == 1:
                    offs_buf_v = (
                        offs_kv_loc[:, None] * stride_buf_vbs
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                else:
                    offs_buf_v = (
                        page_id[:, None] * stride_buf_vpage
                        + tok_in_p[:, None] * stride_buf_vtok
                        + cur_kv_head * stride_buf_vh
                        + offs_dv[None, :]
                    )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=mask_n[:, None]
                    if EVEN_D
                    else (mask_n[:, None] & mask_dv[None, :]),
                    other=0.0,
                )
                acc = acc * re_scale[:, None]
                if BF16_DOT:
                    acc = tl.dot(
                        p.to(q.dtype), v.to(q.dtype), acc=acc, out_dtype=tl.float32
                    )
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
                e_max = n_e_max

    if USE_V_SCALE:
        acc *= v_scale

    # Split 0 also computes Stage 2 (dense block-causal extend tokens) while Q is hot
    if cur_split == 0:
        q_last = tl.minimum(cur_seq_valid_extend - 1, (cur_q_tile + 1) * BLOCK_Q - 1)
        q_last = tl.maximum(q_last, 0)
        cur_block_m_end = tl.minimum(
            cur_seq_valid_extend,
            (q_last // DLLM_BLOCK_SIZE + 1) * DLLM_BLOCK_SIZE,
        )
        extend_start = 0
        if SLIDING_WINDOW_SIZE > 0:
            extend_start = (
                tl.maximum(cur_q_tile * BLOCK_Q - SLIDING_WINDOW_SIZE, 0) // BLOCK_N
            ) * BLOCK_N
        NEED_BLK_MASK: tl.constexpr = BLOCK_Q > DLLM_BLOCK_SIZE or (
            DLLM_BLOCK_SIZE % BLOCK_Q != 0
        )
        for ext_start_n in range(extend_start, cur_block_m_end, BLOCK_N):
            ext_start_n = tl.multiple_of(ext_start_n, BLOCK_N)
            mask_n = (ext_start_n + offs_n) < cur_block_m_end
            final_mask = valid_m[:, None] & mask_n[None, :]
            if NEED_BLK_MASK:
                q_blk = q_rel[:, None] // DLLM_BLOCK_SIZE
                k_blk = (ext_start_n + offs_n[None, :]) // DLLM_BLOCK_SIZE
                final_mask &= k_blk <= q_blk
            if SLIDING_WINDOW_SIZE > 0:
                window_mask = q_rel[:, None] <= (
                    ext_start_n + offs_n[None, :] + SLIDING_WINDOW_SIZE
                )
                final_mask &= window_mask

            offs_k = (
                (cur_seq_extend_start_idx + ext_start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(
                K_Extend + offs_k,
                mask=mask_n[None, :] if EVEN_D else (mask_n[None, :] & mask_d[:, None]),
                other=0.0,
            )
            qk = tl.dot(q, k, out_dtype=tl.float32)
            if logit_cap > 0:
                qk = logit_cap * tanh((qk * sm_scale) / logit_cap) * LOG2E
            else:
                qk *= qk_scale_log2
            qk = tl.where(final_mask, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)
            re_scale = tl.exp2(e_max - n_e_max)
            p = tl.exp2(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            offs_v = (
                (cur_seq_extend_start_idx + ext_start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Extend + offs_v,
                mask=(
                    mask_n[:, None]
                    if EVEN_D
                    else (mask_n[:, None] & mask_dv[None, :])
                ),
                other=0.0,
            )
            acc = tl.dot(
                p.to(v.dtype), v, acc=acc * re_scale[:, None], out_dtype=tl.float32
            )
            e_max = n_e_max

    no_kv = (deno == 0.0) | (~valid_m)
    deno_safe = tl.where(no_kv, 1.0, deno)
    lse2 = tl.where(no_kv, float("-inf"), e_max + tl.log2(deno_safe))
    out_split = tl.where(no_kv[:, None], 0.0, acc / deno_safe[:, None])

    offs_plse = (
        (cur_seq_extend_start_idx + q_rel) * stride_plse_tok
        + cur_head * stride_plse_h
        + cur_split
    )
    tl.store(Partial_LSE + offs_plse, lse2, mask=mask_m)

    offs_po = (
        (cur_seq_extend_start_idx + q_rel[:, None]) * stride_po_tok
        + cur_head[:, None] * stride_po_h
        + cur_split * stride_po_split
        + offs_dv[None, :]
    )
    tl.store(
        Partial_O + offs_po,
        out_split,
        mask=mask_m[:, None] if EVEN_D else (mask_m[:, None] & mask_dv[None, :]),
    )


@triton.jit
def _fwd_kernel_dllm_splitkv_reduce(
    Partial_O,
    Partial_LSE,
    O_Extend,
    stride_po_tok,
    stride_po_h,
    stride_po_split,
    stride_plse_tok,
    stride_plse_h,
    stride_obs,
    stride_oh,
    total_q,
    NUM_KV_SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    """Vectorized merge of NUM_KV_SPLITS base-2 LSE partials into final O_Extend.

    Pre-loads all split LSEs once to find global_max, skips HBM reads of
    Partial_O for inactive (-inf) splits (fast path when CUDA-Graph short-prefix
    coalescing collapses work onto split 0).
    """
    tok_id = tl.program_id(0)
    head_id = tl.program_id(1)
    if tok_id >= total_q:
        return

    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv

    lse_base = tok_id * stride_plse_tok + head_id * stride_plse_h
    po_base = tok_id * stride_po_tok + head_id * stride_po_h

    offs_s = tl.arange(0, SPLITS_POW2)
    s_mask = offs_s < NUM_KV_SPLITS
    lse_vec = tl.load(
        Partial_LSE + lse_base + offs_s, mask=s_mask, other=float("-inf")
    )
    global_max = tl.max(lse_vec, axis=0)

    if global_max == float("-inf"):
        tl.store(
            O_Extend + tok_id * stride_obs + head_id * stride_oh + offs_dv,
            tl.zeros([BLOCK_DV], dtype=tl.float32),
            mask=mask_dv,
        )
        return

    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
    deno = tl.full((), 0.0, dtype=tl.float32)
    for s in tl.static_range(NUM_KV_SPLITS):
        lse_s = tl.load(Partial_LSE + lse_base + s)
        if lse_s > float("-inf"):
            w_s = tl.exp2(lse_s - global_max)
            o_s = tl.load(
                Partial_O + po_base + s * stride_po_split + offs_dv,
                mask=mask_dv,
                other=0.0,
            )
            acc += o_s * w_s
            deno += w_s

    out = tl.where(deno > 0.0, acc / tl.where(deno > 0.0, deno, 1.0), 0.0)
    tl.store(
        O_Extend + tok_id * stride_obs + head_id * stride_oh + offs_dv,
        out,
        mask=mask_dv,
    )


def extend_attention_fwd(
    q_extend,
    k_extend,
    v_extend,
    o_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    k_scale,
    v_scale,
    sm_scale=None,
    logit_cap=0.0,
    skip_prefix_custom_mask=True,
    sliding_window_size=-1,
    sinks=None,
    window_kv_offsets=None,
    xai_temperature_len=-1,
    lse_extend=None,
    skip_prefix=False,
    skip_extend=False,
    page_size: int = 1,
    score_mod=None,
    aux_tensors=None,
    extend_seq_lens_cpu=None,
    identity_kv_indices: bool = False,
    bf16_dot: bool = False,
    block_boundaries=None,
    is_block_causal: bool = False,
    dllm_block_size: int = 0,
    valid_extend_lens=None,
    causal_prefix_lens: Optional[torch.Tensor] = None,
    use_gqa_grouped: Optional[bool] = None,
    max_prefix_len: Optional[int] = None,
    dllm_num_kv_splits: Optional[int] = None,
    dllm_split_o_buf: Optional[torch.Tensor] = None,
    dllm_split_lse_buf: Optional[torch.Tensor] = None,
):
    """
    q_extend, k_extend, v_extend, o_extend: contiguous tensors

    k_buffer, v_buffer: (prefix + extend) tensors in mem_manager

    When ``lse_extend`` is provided, the per-query/head natural-log LSE is also
    written to it (used by DCP to merge partial attention across ranks).
    ``skip_prefix`` / ``skip_extend`` skip the prefix-KV / current-chunk stage
    respectively so DCP can compute those two parts separately.
    ``score_mod`` / ``aux_tensors`` add a custom term to the attention logits;
    see score_mod.py for the contract.
    ``identity_kv_indices`` promises that the prefix buffer is densely packed,
    allowing direct addressing instead of loading an index for every token.
    ``bf16_dot``: with an FP8 cache and BF16 q, upcast the cached K/V and run the
    prefix dots in BF16 instead of casting q and the probabilities to FP8 (no FP8
    prefix or zero-prefix kernel). No effect on a BF16 cache.
    ``block_boundaries``: [num_seqs, 2] int32, absolute (state end, question end),
    (-1, -1) = causal; ignored with a custom mask or ``is_causal=False``.
    """
    Lq, Lk, Lv = (
        q_extend.shape[-1],
        k_extend.shape[-1],
        v_extend.shape[-1],
    )

    sm_scale = sm_scale or 1.0 / (Lq**0.5)
    batch_size, head_num = qo_indptr.shape[0] - 1, q_extend.shape[1]

    # DFlash draft block: up to 64 requests x 8 query rows, 8 heads per KV head
    # (1 or 2 KV heads), head_dim 128, non-causal, against an FP8 prefix cache. The generic
    # kernel walks the whole window prefix in one program per (block, head);
    # split-KV spreads it across workgroups, with BF16 probabilities for P.V.
    # 2048-token window at 2 KV heads (TP4): 15.5 / 24.3 / 27.1 / 49.2 us at 8 / 12 / 16 / 32
    # requests with 8 splits vs 87 / 97 / 91 / 192 us generic (16 splits: 17.9 / 24.4 / 30.7 / 55.9).
    if (
        _use_dflash_block_splitkv
        and 1 <= batch_size <= 64
        and Lq == Lk == Lv == 128
        and k_extend.shape[1] in (1, 2)
        and head_num == 8 * k_extend.shape[1]
        and max_len_extend == 8
        and q_extend.shape[0] == batch_size * 8
        and not is_causal
        and (sliding_window_size < 0 or sliding_window_size >= 8)
        and q_extend.dtype == k_extend.dtype == v_extend.dtype == torch.bfloat16
        and k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn
        and k_buffer.ndim == v_buffer.ndim == 3
        and o_extend.is_contiguous()
        and custom_mask is None
        and sinks is None
        and logit_cap <= 0
        and xai_temperature_len <= 0
        and score_mod is None
        and aux_tensors is None
        and lse_extend is None
        and not skip_prefix
        and not skip_extend
        and not identity_kv_indices
    ):
        if k_buffer.data_ptr() not in _dflash_block_splitkv_logged:
            _dflash_block_splitkv_logged.add(k_buffer.data_ptr())
            logger.info(
                "Muse DFlash split-KV16 active: Q=%s, window=%d, prefix_cache=%d, "
                "BF16 probability PV",
                tuple(q_extend.shape),
                sliding_window_size,
                k_buffer.data_ptr(),
            )
        # gfx1250, 1 KV head (TP8), 2048-token window, from 16 requests: one 64-row tile per request (8 tokens x
        # 8 heads, KV read once), 64-key tiles, 8 splits; faster than the default split-KV launch at these batches.
        wide = _is_gfx1250 and k_extend.shape[1] == 1 and batch_size >= 16
        dflash_block_splitkv(
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kscale=k_scale,
            vscale=v_scale,
            softmax_scale=sm_scale,
            splits=8 if k_extend.shape[1] == 2 or wide else 16,
            pv_bf16=True,
            out=o_extend,
            window_left=sliding_window_size,
            block_m=64 if wide else 16,
            block_n=64 if wide else 128,
        )
        return

    kv_group_num = q_extend.shape[1] // k_extend.shape[1]
    zero_prefix_shape = (
        head_num == 12
        and k_extend.shape[1] == 12
        and Lq == 192
        and Lk == 192
        and Lv == 128
    )
    absorbed_shape = (
        head_num == 12
        and k_extend.shape[1] == 1
        and Lq == 576
        and Lk == 576
        and Lv == 512
    )
    kimi_k3_shape = zero_prefix_shape or absorbed_shape

    # Match Aiter's opt-in behavior: cast Q, K, and V separately before the
    # native-FP8 zero-prefix kernel at every sequence length.
    use_fp8_zero_prefix = (
        _is_gfx95
        and not bf16_dot
        and envs.SGLANG_TRITON_FP8_PREFILL_ATTN.get()
        and zero_prefix_shape
        and q_extend.dtype == torch.bfloat16
        and k_extend.dtype == torch.bfloat16
        and v_extend.dtype == torch.bfloat16
        and k_buffer.dtype == torch.float8_e4m3fn
        and v_buffer.dtype == torch.float8_e4m3fn
        and custom_mask is None
        and is_causal
        and sliding_window_size <= 0
        and logit_cap <= 0
        and xai_temperature_len <= 0
        and sinks is None
        and score_mod is None
        and aux_tensors is None
    )
    if use_fp8_zero_prefix:
        q_extend = q_extend.to(torch.float8_e4m3fn)
        k_extend = k_extend.to(torch.float8_e4m3fn)
        v_extend = v_extend.to(torch.float8_e4m3fn)

    # Get block sizes and configuration for the generic fallback.
    BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )

    USE_CUSTOM_MASK = custom_mask is not None
    # Skip custom mask for prefix part
    SKIP_PREFIX_CUSTOM_MASK = skip_prefix_custom_mask

    HAS_SINK = sinks is not None
    USE_FP8_PREFIX = (
        _is_gfx95
        and not bf16_dot
        and kimi_k3_shape
        and k_buffer.dtype == torch.float8_e4m3fn
        and v_buffer.dtype == torch.float8_e4m3fn
    )
    USE_FP8_EXTEND = (
        _is_gfx95
        and zero_prefix_shape
        and k_extend.dtype == torch.float8_e4m3fn
        and v_extend.dtype == torch.float8_e4m3fn
    )
    FP8_MAX = (
        torch.finfo(torch.float8_e4m3fn).max
        if USE_FP8_PREFIX or USE_FP8_EXTEND
        else 1.0
    )
    # At head_dim 192, FP8 operands allow a 128-column tile while BF16 does
    # not fit in LDS. Widen prefix and extend sweeps independently.
    BLOCK_N_ARCH = BLOCK_N
    FP8_BLOCK_N = 128 if BLOCK_N_ARCH < 128 and Lq <= 192 else BLOCK_N_ARCH
    BLOCK_N = FP8_BLOCK_N if USE_FP8_EXTEND else BLOCK_N_ARCH
    BLOCK_N_PREFIX = FP8_BLOCK_N if USE_FP8_PREFIX else BLOCK_N_ARCH
    USE_EXP2 = (
        _is_gfx95
        and kimi_k3_shape
        and logit_cap <= 0
        and xai_temperature_len <= 0
        and score_mod is None
    )
    STORE_LSE = lse_extend is not None
    stride_lse_bs = lse_extend.stride(0) if STORE_LSE else 0
    stride_lse_h = lse_extend.stride(1) if STORE_LSE else 0

    # Compact grid: HIP only (parity with flash-attn's ragged-aware launch);
    # SGLANG_TRITON_COMPACT_EXTEND_ATTENTION=0 turns it off.
    use_compact_tile_grid = (
        _is_hip and envs.SGLANG_TRITON_COMPACT_EXTEND_ATTENTION.get()
    )
    compact_q_tiles = None
    if use_compact_tile_grid:
        compact_q_tiles = _compact_extend_q_tiles_per_head(
            batch_size=batch_size,
            max_len_extend=max_len_extend,
            total_extend_tokens=q_extend.shape[0],
            block_m=BLOCK_M,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
        )

    use_compact_tile_grid = compact_q_tiles is not None
    if use_compact_tile_grid:
        grid = (compact_q_tiles, head_num)
    else:
        grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))
    num_stages = (
        _get_num_stages_for_extend_attention(Lq, Lv, BLOCK_N) if kimi_k3_shape else 1
    )

    extra_kargs = {}
    if _is_hip:
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16, "kpack": 2}

    k_slot_stride, k_head_stride, k_page_stride, k_tok_stride = _extract_kv_strides(
        k_buffer, page_size
    )
    v_slot_stride, v_head_stride, v_page_stride, v_tok_stride = _extract_kv_strides(
        v_buffer, page_size
    )

    if is_block_causal:
        if dllm_block_size <= 0:
            raise ValueError(
                f"is_block_causal=True requires positive dllm_block_size, got {dllm_block_size}"
            )
        num_kv_heads = k_extend.shape[1]
        even_d = (BLOCK_DMODEL == Lq) and (BLOCK_DV == Lv)
        can_dllm_fast = (
            BLOCK_DPE == 0
            and Lq <= 256
            and Lv <= 256
            and not USE_CUSTOM_MASK
            and block_boundaries is None
            and sinks is None
            and score_mod is None
            and aux_tensors is None
            and lse_extend is None
            and xai_temperature_len <= 0
            and not skip_prefix
            and not skip_extend
            and not USE_FP8_PREFIX
            and not USE_FP8_EXTEND
            and not _is_hip
            and causal_prefix_lens is None
        )
        can_gqa_group = (
            can_dllm_fast
            and kv_group_num >= 1
            and (kv_group_num & (kv_group_num - 1)) == 0
        )

        # Estimate prefix length without GPU sync: kv_indices.shape[0] == 0 guarantees
        # every sequence in the batch has prefix_len == 0 (safe pure-prefill check).
        has_zero_prefix = int(kv_indices.shape[0]) == 0
        est_prefix = (
            int(max_prefix_len)
            if max_prefix_len is not None
            else (int(kv_indices.shape[0]) // max(1, batch_size))
        )

        # 0) Pure Multi-Block Prefill fast path (prefix == 0, long extend >= 256):
        #    Reverse M-block dispatch + unmasked interior sweep (beats even unmasked
        #    FlashInfer causal reference on D=128 SM80).
        if (
            can_dllm_fast
            and has_zero_prefix
            and max_len_extend >= 256
            and sliding_window_size <= 0
            and logit_cap <= 0
            and use_gqa_grouped is None
            and (dllm_num_kv_splits is None or int(dllm_num_kv_splits) <= 1)
        ):
            if Lq <= 128:
                if max_len_extend <= 1024:
                    p_bm, p_bn, p_nw, p_ns = 64, 128, 4, 2
                else:
                    p_bm, p_bn, p_nw, p_ns = 128, 128, 8, 2
            else:
                # Clover D=256: separate SM80 register budget (avoid BM=128 spill)
                if max_len_extend <= 1024:
                    p_bm, p_bn, p_nw, p_ns = 64, 64, 8, 2
                else:
                    p_bm, p_bn, p_nw, p_ns = 64, 32, 4, 2
            num_blocks_m = triton.cdiv(max_len_extend, p_bm)
            _fwd_kernel_dllm_prefill_fast[(batch_size, head_num, num_blocks_m)](
                q_extend,
                k_extend,
                v_extend,
                o_extend,
                qo_indptr,
                valid_extend_lens,
                sm_scale,
                q_extend.stride(0),
                q_extend.stride(1),
                k_extend.stride(0),
                k_extend.stride(1),
                v_extend.stride(0),
                v_extend.stride(1),
                o_extend.stride(0),
                o_extend.stride(1),
                KV_GROUP_NUM=kv_group_num,
                Lq=Lq,
                Lv=Lv,
                BLOCK_DMODEL=BLOCK_DMODEL,
                BLOCK_DV=BLOCK_DV,
                BLOCK_M=p_bm,
                BLOCK_N=p_bn,
                DLLM_BLOCK_SIZE=dllm_block_size,
                NUM_BLOCKS_M=num_blocks_m,
                EVEN_D=even_d,
                HAS_VALID_EXTEND_LENS=valid_extend_lens is not None,
                num_warps=p_nw,
                num_stages=p_ns,
            )
            return

        # 1) Split-KV + GQA-Grouped fast path for long-prefix decode (SM80/SM86/SM89-aware).
        #    Zero-spill MMA accumulator fusion + L2-swizzled grid (q_split, kv_head, seq).
        use_v_scale = isinstance(v_scale, torch.Tensor) or float(v_scale) != 1.0
        dev_idx = (
            torch.cuda.current_device()
            if q_extend.device.index is None
            else q_extend.device.index
        )
        sm_count, max_optin_smem = _dllm_device_props(dev_idx)
        sm86_smem_cap = max_optin_smem < 110000

        if can_gqa_group and (use_gqa_grouped is not False):
            min_split_prefix = 1536 if Lq <= 128 else 1280
            want_split = (
                (dllm_num_kv_splits is not None and int(dllm_num_kv_splits) >= 2)
                or (
                    dllm_num_kv_splits is None
                    and est_prefix >= min_split_prefix
                    and max_len_extend <= 256
                )
            )
            if want_split:
                if Lq <= 128:
                    # Prefer BM=128/BN=128/w=8 (halves KV reads, 1 CTA per 32-tok block at GQA=4)
                    # when there are >=4 base CTAs; use BM=64/BN=128/w=4 for tiny bs=1 R=1.
                    bq_128 = max(1, 128 // kv_group_num)
                    nq_128 = triton.cdiv(max_len_extend, bq_128)
                    if (
                        max_len_extend >= bq_128
                        and (batch_size * num_kv_heads * nq_128) >= 4
                    ):
                        s_bm = 128
                        s_bn = 64 if sm86_smem_cap else 128
                        s_nw, s_ns = 8, 2
                        block_q = bq_128
                        num_q_tiles = nq_128
                    else:
                        block_q = max(1, 64 // kv_group_num)
                        if max_len_extend < block_q:
                            block_q = max(1, triton.next_power_of_2(max_len_extend))
                        s_bm = max(16, block_q * kv_group_num)
                        block_q = s_bm // kv_group_num
                        s_bn = 64 if sm86_smem_cap else 128
                        s_nw, s_ns = 4, 2
                        num_q_tiles = triton.cdiv(max_len_extend, block_q)
                else:
                    # Clover D=256: zero-spill BM=64/BN=32/w=4 (68 KB, 2 CTAs/SM on SM80 &
                    # SM86/SM89 safe) wins at medium/high base_ctas; BM=64/BN=64/w=8 (104 KB)
                    # wins at tiny base_ctas on SM80+ (>110 KB opt-in smem).
                    bq_64 = max(1, 64 // kv_group_num)
                    nq_64 = triton.cdiv(max_len_extend, bq_64)
                    base_ctas_64 = batch_size * num_kv_heads * nq_64
                    if max_len_extend >= bq_64 and base_ctas_64 > 4:
                        block_q = bq_64
                        num_q_tiles = nq_64
                        if sm86_smem_cap or base_ctas_64 >= 32:
                            s_bm, s_bn, s_nw, s_ns = 64, 32, 4, 2
                        else:
                            s_bm, s_bn, s_nw, s_ns = 64, 64, 8, 2
                    else:
                        block_q = max(1, 32 // kv_group_num)
                        if max_len_extend < block_q:
                            block_q = max(1, triton.next_power_of_2(max_len_extend))
                        s_bm = max(16, block_q * kv_group_num)
                        block_q = s_bm // kv_group_num
                        s_bn = 32 if sm86_smem_cap else 64
                        s_nw, s_ns = 4, 2
                        num_q_tiles = triton.cdiv(max_len_extend, block_q)

                base_ctas = batch_size * num_kv_heads * num_q_tiles
                if dllm_num_kv_splits is not None:
                    num_splits = int(dllm_num_kv_splits)
                else:
                    # SM-aware Split-KV heuristic:
                    # - Avoid Split-KV launch/reduce overhead when LLaDA2 D=128 already
                    #   saturates or has moderate prefix (e.g. bs=1 R=4 p=2048, bs=8 R=2 p=2048).
                    # - Allow S=2 even up to base_ctas <= 256 on Clover D=256 long prefix (>=4096)
                    #   where 2-way split cuts wave latency 2x (e.g. bs=8 R=4 p=8192).
                    max_split_base = (
                        256
                        if (Lq > 128 and est_prefix >= 4096)
                        else max(128, sm_count)
                    )
                    if base_ctas <= max_split_base:
                        if base_ctas <= 32:
                            target_ctas = max(256, 2 * sm_count)
                            min_tok_per_split = 512 if (Lq <= 128 and base_ctas >= 16) else 256
                        elif base_ctas <= 128:
                            target_ctas = max(256, 4 * sm_count) if est_prefix >= 2048 else max(256, 2 * sm_count)
                            min_tok_per_split = 2048 if (Lq <= 128 and base_ctas >= 48) else 512
                        else:
                            target_ctas = max(512, 4 * sm_count)
                            min_tok_per_split = 2048
                        ideal_splits = max(1, target_ctas // max(1, base_ctas))
                        max_useful_splits = max(1, est_prefix // min_tok_per_split)
                        raw_splits = min(16, ideal_splits, max_useful_splits)
                        num_splits = (
                            1 << (raw_splits.bit_length() - 1) if raw_splits >= 2 else 1
                        )
                    else:
                        num_splits = 1

                if num_splits >= 2:
                    total_q = q_extend.shape[0]
                    if (
                        dllm_split_o_buf is not None
                        and dllm_split_o_buf.shape[0] >= total_q
                        and dllm_split_o_buf.shape[1] == head_num
                        and dllm_split_o_buf.shape[2] >= num_splits
                        and dllm_split_o_buf.shape[3] == Lv
                    ):
                        partial_o = dllm_split_o_buf[:total_q, :, :num_splits, :]
                        partial_lse = dllm_split_lse_buf[:total_q, :, :num_splits]
                    else:
                        partial_o = torch.empty(
                            (total_q, head_num, num_splits, Lv),
                            dtype=torch.float32,
                            device=q_extend.device,
                        )
                        partial_lse = torch.empty(
                            (total_q, head_num, num_splits),
                            dtype=torch.float32,
                            device=q_extend.device,
                        )
                    # L2-swizzled grid: (num_q_tiles * num_splits, num_kv_heads, batch_size)
                    split_grid = (num_q_tiles * num_splits, num_kv_heads, batch_size)
                    _fwd_kernel_dllm_splitkv_stage1[split_grid](
                        q_extend,
                        k_extend,
                        v_extend,
                        partial_o,
                        partial_lse,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        valid_extend_lens,
                        sm_scale,
                        k_scale,
                        v_scale,
                        q_extend.stride(0),
                        q_extend.stride(1),
                        k_extend.stride(0),
                        k_extend.stride(1),
                        v_extend.stride(0),
                        v_extend.stride(1),
                        partial_o.stride(0),
                        partial_o.stride(1),
                        partial_o.stride(2),
                        partial_lse.stride(0),
                        partial_lse.stride(1),
                        k_slot_stride,
                        k_head_stride,
                        v_slot_stride,
                        v_head_stride,
                        k_page_stride,
                        k_tok_stride,
                        v_page_stride,
                        v_tok_stride,
                        NUM_KV_SPLITS=num_splits,
                        SLIDING_WINDOW_SIZE=sliding_window_size,
                        logit_cap=logit_cap,
                        KV_GROUP_NUM=kv_group_num,
                        Lq=Lq,
                        Lv=Lv,
                        BLOCK_DMODEL=BLOCK_DMODEL,
                        BLOCK_DV=BLOCK_DV,
                        BLOCK_Q=block_q,
                        BLOCK_M=s_bm,
                        BLOCK_N=s_bn,
                        DLLM_BLOCK_SIZE=dllm_block_size,
                        HAS_VALID_EXTEND_LENS=valid_extend_lens is not None,
                        EVEN_D=even_d,
                        PAGE_SIZE=page_size,
                        IDENTITY_KV_INDICES=identity_kv_indices,
                        BF16_DOT=bf16_dot,
                        USE_V_SCALE=use_v_scale,
                        num_warps=s_nw,
                        num_stages=s_ns,
                    )
                    splits_pow2 = max(2, triton.next_power_of_2(num_splits))
                    _fwd_kernel_dllm_splitkv_reduce[(total_q, head_num)](
                        partial_o,
                        partial_lse,
                        o_extend,
                        partial_o.stride(0),
                        partial_o.stride(1),
                        partial_o.stride(2),
                        partial_lse.stride(0),
                        partial_lse.stride(1),
                        o_extend.stride(0),
                        o_extend.stride(1),
                        total_q,
                        NUM_KV_SPLITS=num_splits,
                        SPLITS_POW2=splits_pow2,
                        Lv=Lv,
                        BLOCK_DV=BLOCK_DV,
                        num_warps=2 if Lv <= 128 else 4,
                    )
                    return

        # 2) Non-split GQA-grouped fast path (short/medium prefix or explicit grouped=True)
        if use_gqa_grouped is None:
            use_gqa_grouped = (
                can_gqa_group
                and kv_group_num >= 2
                and max_len_extend <= 256
            )
        elif use_gqa_grouped and not can_gqa_group:
            use_gqa_grouped = False

        if use_gqa_grouped:
            if Lq <= 128:
                bq_128 = max(1, 128 // kv_group_num)
                nq_128 = triton.cdiv(max_len_extend, bq_128)
                # Use BM=128/BN=128/w=8 when enough CTAs (halves KV reads); BM=64/BN=128/w=4 otherwise.
                if max_len_extend >= bq_128 and (batch_size * num_kv_heads * nq_128) >= 32:
                    grouped_block_m = 128
                    grouped_block_n = 64 if sm86_smem_cap else 128
                    g_nw, g_ns = 8, 2
                    block_q = bq_128
                else:
                    block_q = max(1, 64 // kv_group_num)
                    if max_len_extend < block_q:
                        block_q = max(1, triton.next_power_of_2(max_len_extend))
                    grouped_block_m = max(16, block_q * kv_group_num)
                    block_q = grouped_block_m // kv_group_num
                    grouped_block_n = 64 if sm86_smem_cap else 128
                    g_nw, g_ns = 4, 2
            else:
                # Clover D=256 (zero-spill after MMA v_scale fusion!):
                # - BM=64/BN=64/w=8 (104 KB, SM80+) wins at moderate CTA counts (e.g. bs=32 R=1).
                # - BM=64/BN=32/w=4 (68 KB, 2 CTAs/SM on SM80 & SM86/SM89 safe) wins at high CTA
                #   counts (e.g. R>=2 / bs=32 R=4 -> 2.41x speedup over BM32/BN32/w4!).
                bq_64 = max(1, 64 // kv_group_num)
                nq_64 = triton.cdiv(max_len_extend, bq_64)
                base_ctas_64 = batch_size * num_kv_heads * nq_64
                if max_len_extend >= bq_64 and base_ctas_64 >= 16:
                    block_q = bq_64
                    grouped_block_m = 64
                    if (
                        not sm86_smem_cap
                        and max_len_extend <= 64
                        and base_ctas_64 <= 3 * sm_count
                    ):
                        grouped_block_n, g_nw, g_ns = 64, 8, 2
                    else:
                        grouped_block_n, g_nw, g_ns = 32, 4, 2
                else:
                    block_q = max(1, 32 // kv_group_num)
                    if max_len_extend < block_q:
                        block_q = max(1, triton.next_power_of_2(max_len_extend))
                    grouped_block_m = max(16, block_q * kv_group_num)
                    block_q = grouped_block_m // kv_group_num
                    grouped_block_n, g_nw, g_ns = 32, 4, 2
            # L2-swizzled grid: (num_q_tiles, num_kv_heads, batch_size)
            grouped_grid = (
                triton.cdiv(max_len_extend, block_q),
                num_kv_heads,
                batch_size,
            )
            _fwd_kernel_dllm_gqa_grouped[grouped_grid](
                q_extend,
                k_extend,
                v_extend,
                o_extend,
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                valid_extend_lens,
                sm_scale,
                k_scale,
                v_scale,
                q_extend.stride(0),
                q_extend.stride(1),
                k_extend.stride(0),
                k_extend.stride(1),
                v_extend.stride(0),
                v_extend.stride(1),
                o_extend.stride(0),
                o_extend.stride(1),
                k_slot_stride,
                k_head_stride,
                v_slot_stride,
                v_head_stride,
                k_page_stride,
                k_tok_stride,
                v_page_stride,
                v_tok_stride,
                SLIDING_WINDOW_SIZE=sliding_window_size,
                logit_cap=logit_cap,
                KV_GROUP_NUM=kv_group_num,
                Lq=Lq,
                Lv=Lv,
                BLOCK_DMODEL=BLOCK_DMODEL,
                BLOCK_DV=BLOCK_DV,
                BLOCK_Q=block_q,
                BLOCK_M=grouped_block_m,
                BLOCK_N=grouped_block_n,
                DLLM_BLOCK_SIZE=dllm_block_size,
                IS_BLOCK_CAUSAL=True,
                HAS_VALID_EXTEND_LENS=valid_extend_lens is not None,
                EVEN_D=even_d,
                PAGE_SIZE=page_size,
                IDENTITY_KV_INDICES=identity_kv_indices,
                BF16_DOT=bf16_dot,
                USE_V_SCALE=use_v_scale,
                num_warps=g_nw,
                num_stages=g_ns,
            )
            return

        # 3) Standard _fwd_kernel fallback: preserve SGLang's original tuned SM80 tiles
        #    (no regressive BLOCK_N/num_stages overrides); only enable fast exp2 when safe.
        if not _is_hip:
            if logit_cap <= 0 and xai_temperature_len <= 0 and score_mod is None:
                USE_EXP2 = True
            if (
                not use_compact_tile_grid
                and max_len_extend <= 64
                and Lq <= 128
                and BLOCK_M > 64
            ):
                BLOCK_M = max(32, triton.next_power_of_2(max_len_extend))
                BLOCK_N = min(BLOCK_N, 64)
                BLOCK_N_PREFIX = min(BLOCK_N_PREFIX, 64)
                num_warps = 4
                grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))

    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(
        score_mod, aux_tensors
    )

    _fwd_kernel[grid](
        q_extend,
        k_extend,
        v_extend,
        o_extend,
        lse_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        mask_indptr,
        sinks,
        window_kv_offsets,
        block_boundaries,
        sm_scale,
        k_scale,
        v_scale,
        kv_group_num,
        q_extend.stride(0),
        q_extend.stride(1),
        k_extend.stride(0),
        k_extend.stride(1),
        v_extend.stride(0),
        v_extend.stride(1),
        o_extend.stride(0),
        o_extend.stride(1),
        stride_lse_bs,
        stride_lse_h,
        k_slot_stride,
        k_head_stride,
        v_slot_stride,
        v_head_stride,
        k_page_stride,
        k_tok_stride,
        v_page_stride,
        v_tok_stride,
        batch_size,
        SLIDING_WINDOW_SIZE=sliding_window_size,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_N_PREFIX=BLOCK_N_PREFIX,
        Lq=Lq,
        Lv=Lv,
        USE_CUSTOM_MASK=USE_CUSTOM_MASK,
        IS_CAUSAL=is_causal,
        USE_BLOCK_MASK=block_boundaries is not None,
        SKIP_PREFIX_CUSTOM_MASK=SKIP_PREFIX_CUSTOM_MASK,
        STORE_LSE=STORE_LSE,
        SKIP_PREFIX=skip_prefix,
        SKIP_EXTEND=skip_extend,
        HAS_SINK=HAS_SINK,
        IS_GFX1250=_is_gfx1250,
        STORE_TRANSPOSE=_is_hip,
        USE_COMPACT_TILE_GRID=use_compact_tile_grid,
        USE_EXP2=USE_EXP2,
        USE_FP8_PREFIX=USE_FP8_PREFIX,
        USE_FP8_EXTEND=USE_FP8_EXTEND,
        FP8_MAX=FP8_MAX,
        PAGE_SIZE=page_size,
        IDENTITY_KV_INDICES=identity_kv_indices,
        BF16_DOT=bf16_dot,
        SCORE_MOD=score_mod,
        Aux0=aux0,
        aux0_stride_t=aux0_stride_t,
        aux0_stride_h=aux0_stride_h,
        aux0_len=aux0_len,
        valid_extend_lens_ptr=valid_extend_lens,
        causal_prefix_lens_ptr=causal_prefix_lens,
        IS_BLOCK_CAUSAL=is_block_causal,
        DLLM_BLOCK_SIZE=dllm_block_size if is_block_causal else 0,
        HAS_VALID_EXTEND_LENS=valid_extend_lens is not None,
        HAS_CAUSAL_PREFIX_LENS=causal_prefix_lens is not None,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_kargs,
    )


@triton.jit
def _fwd_kernel_unified(
    Q,
    O,
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    prefix_lens,
    mask_ptr,
    mask_indptr,
    sink_ptr,
    window_start_pos,
    sm_scale_withk,
    v_scale,
    kv_group_num,
    stride_qbs,
    stride_qh,
    stride_obs,
    stride_oh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    # Page-aware strides (used when PAGE_SIZE > 1).
    stride_buf_kpage,
    stride_buf_ktok,
    stride_buf_vpage,
    stride_buf_vtok,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    USE_CUSTOM_MASK: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_GFX1250: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 1,
    SCORE_MOD: tl.constexpr = None,
    Aux0=None,
    aux0_stride_t=0,
    aux0_stride_h=0,
    aux0_len=0,
    LSE=None,
    stride_lse_bs=0,
    stride_lse_h=0,
    STORE_LSE: tl.constexpr = False,
):
    """
    Unified 1-stage kernel for deterministic extend attention.
    Both prefix and extend KV are accessed through the unified kv_indices.
    """
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    # Load sequence information
    cur_seq_q_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_q_len = tl.load(qo_indptr + cur_seq + 1) - cur_seq_q_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_kv_len = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx
    cur_seq_prefix_len = tl.load(prefix_lens + cur_seq)

    # Grid axis 2 spans the batch-max extend length; the store is masked by mask_m.
    if cur_block_m * BLOCK_M >= cur_seq_q_len:
        return

    # Load window start position for sliding window attention
    # This is the absolute position of the first key in the window (0 if no sliding window)
    cur_window_start = 0
    if SLIDING_WINDOW_SIZE > 0:
        cur_window_start = tl.load(window_start_pos + cur_seq)

    # Load custom mask start index if using custom mask (for speculative decoding)
    if USE_CUSTOM_MASK:
        cur_seq_mask_start_idx = tl.load(mask_indptr + cur_seq)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_q_len
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    # XAI temperature handling
    if xai_temperature_len > 0:
        offs_qidx = cur_seq_prefix_len + cur_block_m * BLOCK_M + offs_m
        xai_temperature_reg = tl.where(
            offs_qidx < xai_temperature_len,
            1.0,
            xai_temperature_len / (offs_qidx + 1.0),
        )

    # Load Q
    offs_q = (
        (cur_seq_q_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q + offs_q, mask=(mask_m[:, None]) & (mask_d[None, :]), other=0.0)

    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        offs_qpe = (
            (cur_seq_q_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
            + cur_head * stride_qh
            + offs_dpe[None, :]
        )
        qpe = tl.load(Q + offs_qpe, mask=mask_m[:, None], other=0.0)

    # Initialize accumulators
    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    start_k, end_k = 0, cur_seq_kv_len
    if IS_CAUSAL and SLIDING_WINDOW_SIZE > 0 and not USE_CUSTOM_MASK:
        first_query = cur_block_m * BLOCK_M
        last_query = tl.minimum(first_query + BLOCK_M, cur_seq_q_len)
        start_k = tl.maximum(0, cur_seq_prefix_len + first_query - SLIDING_WINDOW_SIZE)
        start_k = start_k // BLOCK_N * BLOCK_N
        end_k = tl.minimum(cur_seq_kv_len, cur_seq_prefix_len + last_query)
    for start_n in range(start_k, end_k, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_seq_kv_len

        # Compute mask
        final_mask = mask_m[:, None] & mask_n[None, :]

        # Apply custom mask if provided
        if USE_CUSTOM_MASK:
            # Mask rows are full length; the window rail starts at cur_window_start.
            custom_mask = tl.load(
                mask_ptr
                + cur_seq_mask_start_idx
                + (cur_block_m * BLOCK_M + offs_m[:, None])
                * (cur_seq_kv_len + cur_window_start)
                + cur_window_start
                + start_n
                + offs_n[None, :],
                mask=(mask_m[:, None] & mask_n[None, :]),
                other=0,
            )
            # int8 -> i1 before the &=; see `_fwd_kernel`'s prefix loop.
            final_mask &= custom_mask != 0

        # Apply causal mask for extend part
        if IS_CAUSAL and not USE_CUSTOM_MASK:
            # Determine if current KV block is in extend region
            # Only apply causal mask when both Q and K are in extend region
            q_idx = cur_block_m * BLOCK_M + offs_m[:, None]
            k_idx_in_total = start_n + offs_n[None, :]

            # Causal mask: q_idx >= (k_idx - prefix_len) when k_idx >= prefix_len
            # For prefix region (k_idx < prefix_len), no causal mask
            k_is_extend = k_idx_in_total >= cur_seq_prefix_len
            k_idx_in_extend = k_idx_in_total - cur_seq_prefix_len
            causal_mask = tl.where(
                k_is_extend,
                q_idx >= k_idx_in_extend,
                True,  # No causal mask for prefix
            )
            final_mask &= causal_mask

        if SLIDING_WINDOW_SIZE > 0:
            # Sliding window mask with correct absolute positions
            # Q absolute position: window_start + prefix_len + q_position_in_extend
            q_abs_pos = (
                cur_window_start
                + cur_seq_prefix_len
                + cur_block_m * BLOCK_M
                + offs_m[:, None]
            )

            # K absolute position: window_start + k_index_in_unified_array
            k_abs_pos = cur_window_start + start_n + offs_n[None, :]

            # Sliding window: query can attend to keys within window_size
            window_mask = q_abs_pos <= (k_abs_pos + SLIDING_WINDOW_SIZE)
            if not IS_CAUSAL:
                window_mask &= k_abs_pos <= (q_abs_pos + SLIDING_WINDOW_SIZE)
            final_mask &= window_mask

        # Check if we can skip this tile
        SKIP_TILE = False
        if USE_CUSTOM_MASK or SLIDING_WINDOW_SIZE > 0:
            SKIP_TILE = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0

        if not SKIP_TILE:
            # Load KV indices
            offs_kv_loc = tl.load(
                kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
                mask=mask_n,
                other=0,
            ).to(tl.int64)

            # Page-aware KV address math (see _fwd_kernel_stage1).
            if PAGE_SIZE == 1:
                # Load K
                offs_buf_k = (
                    offs_kv_loc[None, :] * stride_buf_kbs
                    + cur_kv_head * stride_buf_kh
                    + offs_d[:, None]
                )
            else:
                page_id = offs_kv_loc // PAGE_SIZE
                tok_in_p = offs_kv_loc % PAGE_SIZE
                offs_buf_k = (
                    page_id[None, :] * stride_buf_kpage
                    + tok_in_p[None, :] * stride_buf_ktok
                    + cur_kv_head * stride_buf_kh
                    + offs_d[:, None]
                )
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(mask_n[None, :]) & (mask_d[:, None]),
                other=0.0,
            )

            # gfx1250: triton tl.dot(fp8, fp8) returns garbage (~1e34+) for contraction
            # dim K>=128 (K=64 ok). This prefix read fires when a radix-cache prefix is
            # reused (prefill reads the cached fp8 KV), and the MLA nope dot has K=512,
            # so we must upcast the fp8 K to q's dtype and dot in bf16 rather than
            # downcasting q to fp8. No-op for a bf16 cache. (Do NOT revert to q.to(fp8).)
            # On all other platforms keep the original q.to(k.dtype) downcast.
            # TODO: remove this branch once the gfx1250 fp8 tl.dot issue is resolved.
            if IS_GFX1250:
                qk = tl.dot(q, k.to(q.dtype))
            else:
                qk = tl.dot(q.to(k.dtype), k)
            if BLOCK_DPE > 0:
                if PAGE_SIZE == 1:
                    offs_kpe = (
                        offs_kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_dpe[:, None]
                    )
                else:
                    offs_kpe = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + cur_kv_head * stride_buf_kh
                        + offs_dpe[:, None]
                    )
                kpe = tl.load(
                    K_Buffer + offs_kpe,
                    mask=mask_n[None, :],
                    other=0.0,
                )
                if IS_GFX1250:
                    qk += tl.dot(qpe, kpe.to(qpe.dtype))
                else:
                    qk += tl.dot(qpe.to(kpe.dtype), kpe)

            qk *= sm_scale_withk

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            if xai_temperature_len > 0:
                qk *= xai_temperature_reg[:, None]

            if SCORE_MOD is not None:
                qk = SCORE_MOD(
                    qk,
                    (cur_seq_prefix_len + cur_block_m * BLOCK_M + offs_m)[:, None],
                    start_n + offs_n[None, :],
                    (cur_seq_q_start_idx + cur_block_m * BLOCK_M + offs_m)[:, None],
                    cur_head,
                    final_mask,
                    Aux0,
                    aux0_stride_t,
                    aux0_stride_h,
                    aux0_len,
                )

            qk = tl.where(final_mask, qk, float("-inf"))

            # Online softmax
            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)

            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            # Load V
            if PAGE_SIZE == 1:
                offs_buf_v = (
                    offs_kv_loc[:, None] * stride_buf_vbs
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
            else:
                offs_buf_v = (
                    page_id[:, None] * stride_buf_vpage
                    + tok_in_p[:, None] * stride_buf_vtok
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            # keep softmax weights p in fp32 for the P·V dot (do not downcast to bf16)
            # on gfx1250; on other platforms restore the original p.to(v.dtype) cast.
            # TODO: remove this branch once the gfx1250 bf16 P·V issue is resolved.
            if IS_GFX1250:
                dot = tl.dot(p, v.to(tl.float32), out_dtype=tl.float32)
            else:
                dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot

            e_max = n_e_max

    # Handle sink tokens
    if HAS_SINK:
        cur_sink = tl.load(sink_ptr + cur_head)
        deno += tl.exp(cur_sink - e_max)

    if STORE_LSE:
        offs_lse = (
            cur_seq_q_start_idx + cur_block_m * BLOCK_M + offs_m
        ) * stride_lse_bs + cur_head * stride_lse_h
        lse = tl.where(deno == 0.0, float("-inf"), tl.log(deno) + e_max)
        tl.store(LSE + offs_lse, lse, mask=mask_m)

    # Store output
    offs_o = (
        (cur_seq_q_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    tl.store(
        O + offs_o,
        acc / deno[:, None] * v_scale,
        mask=mask_m[:, None] & mask_dv[None, :],
    )


def extend_attention_fwd_unified(
    q,
    o,
    k_buffer,
    v_buffer,
    k_scale,
    v_scale,
    qo_indptr,
    kv_indptr,
    kv_indices,
    prefix_lens,
    max_len_extend,
    custom_mask=None,
    mask_indptr=None,
    sm_scale=None,
    logit_cap=0.0,
    is_causal=True,
    sliding_window_size=-1,
    sinks=None,
    window_start_pos=None,
    xai_temperature_len=-1,
    page_size: int = 1,
    score_mod=None,
    aux_tensors=None,
    lse=None,
):
    """
    Unified 1-stage extend attention for deterministic inference.

    Args:
        q: Query tensor [num_tokens, num_heads, head_dim]
        o: Output tensor [num_tokens, num_heads, head_dim]
        k_buffer: Key cache buffer
        v_buffer: Value cache buffer
        qo_indptr: Query offsets [batch_size + 1]
        kv_indptr: KV offsets [batch_size + 1] (includes both prefix and extend)
        kv_indices: Unified KV indices (both prefix and extend)
        prefix_lens: Prefix length for each sequence [batch_size]
        max_len_extend: Maximum extend length
        custom_mask: Custom attention mask (for speculative decoding tree attention)
        mask_indptr: Mask offsets [batch_size + 1]
        sm_scale: Softmax scale
        logit_cap: Logit capping value
        is_causal: Whether to apply causal mask
        sliding_window_size: Sliding window size (-1 for no sliding window)
        sinks: Sink tokens
        window_start_pos: Absolute position of first key in sliding window [batch_size]
                         (None if sliding window not used)
        xai_temperature_len: XAI temperature length
    """
    Lq, Lv = q.shape[-1], v_buffer.shape[-1]

    # Get block sizes and configuration
    BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )
    if _is_gfx95 and Lq <= 128 and Lv <= 128 and BLOCK_N == 64:
        # gfx950, head_dim <= 128: each workgroup streams the whole prefix, so a 256-row query tile
        # cuts the KV bytes read per query row 4x. BLOCK_N, and so the reduction order, is unchanged:
        # outputs are bitwise identical. Measured on MI350X (head_dim 128 and 64, 8k-token chunks after
        # 0-56k-token prefixes): 2.0-2.6x kernel speed.
        BLOCK_M, num_warps = 256, 8

    sm_scale = sm_scale or 1.0 / (Lq**0.5)
    batch_size, head_num = qo_indptr.shape[0] - 1, q.shape[1]
    # head_num lives at dim 1 (3-D) or dim 2 (4-D view).
    kv_head_num = k_buffer.shape[-2]
    kv_group_num = q.shape[1] // kv_head_num

    USE_CUSTOM_MASK = custom_mask is not None
    HAS_SINK = sinks is not None

    # For sliding window attention, window_start_pos tracks the absolute position
    # of the first key in each sequence's window
    if sliding_window_size > 0 and window_start_pos is None:
        # If not provided, assume window starts at position 0
        window_start_pos = torch.zeros(batch_size, dtype=torch.int32, device=q.device)

    grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))
    num_stages = 1

    extra_kargs = {}
    if _is_hip:
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16, "kpack": 2}

    k_slot_stride, k_head_stride, k_page_stride, k_tok_stride = _extract_kv_strides(
        k_buffer, page_size
    )
    v_slot_stride, v_head_stride, v_page_stride, v_tok_stride = _extract_kv_strides(
        v_buffer, page_size
    )

    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(
        score_mod, aux_tensors
    )

    _fwd_kernel_unified[grid](
        q,
        o,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        prefix_lens,
        custom_mask,
        mask_indptr,
        sinks,
        window_start_pos,
        sm_scale * k_scale,
        v_scale,
        kv_group_num,
        q.stride(0),
        q.stride(1),
        o.stride(0),
        o.stride(1),
        k_slot_stride,
        k_head_stride,
        v_slot_stride,
        v_head_stride,
        k_page_stride,
        k_tok_stride,
        v_page_stride,
        v_tok_stride,
        SLIDING_WINDOW_SIZE=sliding_window_size,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        Lq=Lq,
        Lv=Lv,
        IS_CAUSAL=is_causal,
        USE_CUSTOM_MASK=USE_CUSTOM_MASK,
        HAS_SINK=HAS_SINK,
        IS_GFX1250=_is_gfx1250,
        PAGE_SIZE=page_size,
        SCORE_MOD=score_mod,
        Aux0=aux0,
        aux0_stride_t=aux0_stride_t,
        aux0_stride_h=aux0_stride_h,
        aux0_len=aux0_len,
        LSE=lse,
        stride_lse_bs=lse.stride(0) if lse is not None else 0,
        stride_lse_h=lse.stride(1) if lse is not None else 0,
        STORE_LSE=lse is not None,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_kargs,
    )


@triton.jit
def _dense_prefill_inner(
    acc,
    deno,
    e_max,
    q,
    qpe,
    K,
    V,
    cur_seq_kv_start,
    cur_kv_head,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    offs_d,
    offs_dpe,
    offs_dv,
    q_pos,
    mask_m,
    mask_d,
    mask_dv,
    start_lo,
    start_hi,
    kv_end,
    qk_scale,
    logit_cap: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_D: tl.constexpr,
    USE_FP8: tl.constexpr,
    LOG2_FP8_MAX: tl.constexpr,
):
    """One online-softmax sweep over ``[start_lo, start_hi)`` of the KV axis.

    Instantiated twice per kernel. ``MASKED=False`` covers the interior, where
    every key is visible to every query row of the block: the predicates are
    gone, so the K/V loads stay contiguous over the head dim and widen to
    dwordx4. ``MASKED=True`` covers only the causal diagonal and the ragged
    tail. Splitting the sweep is what keeps that per-element ``tl.where`` and
    the narrowed loads off the long prefix, which is the bulk of the work.
    """
    offs_n = tl.arange(0, BLOCK_N)
    for start_n in range(start_lo, start_hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_kn = start_n + offs_n

        offs_k = (
            (cur_seq_kv_start + offs_kn[None, :]) * stride_kbs
            + cur_kv_head * stride_kh
            + offs_d[:, None]
        )
        if MASKED:
            mask_n = offs_kn < kv_end
            k = tl.load(K + offs_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)
        elif EVEN_D:
            k = tl.load(K + offs_k)
        else:
            k = tl.load(K + offs_k, mask=mask_d[:, None], other=0.0)

        qk = tl.dot(q, k, out_dtype=tl.float32)
        if BLOCK_DPE > 0:
            offs_kpe = (
                (cur_seq_kv_start + offs_kn[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_dpe[:, None]
            )
            if MASKED:
                kpe = tl.load(K + offs_kpe, mask=mask_n[None, :], other=0.0)
            else:
                kpe = tl.load(K + offs_kpe)
            qk += tl.dot(qpe, kpe, out_dtype=tl.float32)

        if logit_cap > 0:
            qk *= qk_scale
            qk = logit_cap * tanh(qk / logit_cap)
            qk *= 1.4426950408889634
        else:
            qk *= qk_scale

        if MASKED:
            final_mask = mask_m[:, None] & mask_n[None, :]
            if IS_CAUSAL:
                final_mask &= q_pos[:, None] >= offs_kn[None, :]
            qk = tl.where(final_mask, qk, float("-inf"))
            row_max = tl.max(qk, 1)
            # A fully masked row would poison e_max with -inf; -1e20 keeps the
            # rescale finite and still contributes nothing to deno.
            row_max = tl.where(row_max == float("-inf"), -1e20, row_max)
        else:
            row_max = tl.max(qk, 1)

        n_e_max = tl.maximum(row_max, e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        if USE_FP8:
            # Bias the exponent instead of multiplying P by FP8_MAX after the
            # fact: exp2(qk - m + log2(FP8_MAX)) == exp2(qk - m) * FP8_MAX, so
            # the lift costs a BLOCK_M-wide subtract rather than a
            # BLOCK_M x BLOCK_N one, and skips a rounding step. deno picks up
            # the same constant factor, which cancels against acc at the final
            # divide -- so out_scale drops its 1/FP8_MAX and LSE subtracts
            # log2(FP8_MAX) from e_max.
            p = tl.exp2(qk - (n_e_max - LOG2_FP8_MAX)[:, None])
        else:
            p = tl.exp2(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)

        offs_v = (
            (cur_seq_kv_start + offs_kn[:, None]) * stride_vbs
            + cur_kv_head * stride_vh
            + offs_dv[None, :]
        )
        if MASKED:
            v = tl.load(V + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        elif EVEN_D:
            v = tl.load(V + offs_v)
        else:
            v = tl.load(V + offs_v, mask=mask_dv[None, :], other=0.0)

        # P is already lifted off the e4m3 denormal floor by the exponent bias
        # above when USE_FP8; the cast is all that is left.
        #
        # Guarding this rescale on `tl.min(re_scale) < 1.0` (it is exactly 1.0
        # once the running max settles, which is most of a long prefix) was
        # measured at 21% SLOWER: the branch splits the loop body and the
        # pipeliner stops prefetching K/V across iterations. Keep it
        # unconditional.
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)

        e_max = n_e_max

    return acc, deno, e_max


@triton.jit
def _fwd_kernel_dense_prefill(
    Q,
    K,
    V,
    O,
    Lse,
    qo_indptr,
    kv_indptr,
    sm_scale,
    k_scale,
    v_scale,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_obs,
    stride_oh,
    stride_lse_bs,
    stride_lse_h,
    kv_group_num: tl.constexpr,
    logit_cap: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    STORE_LSE: tl.constexpr,
    USE_FP8: tl.constexpr,
    LOG2_FP8_MAX: tl.constexpr,
    EVEN_D: tl.constexpr,
    NUM_BLOCKS_M: tl.constexpr,
):
    """Single-loop dense prefill: K/V hold prefix + current chunk contiguously.

    ``_fwd_kernel`` needs two stages because its prefix lives in the paged
    latent KV cache while its suffix is contiguous. Once the prefix has been
    up-projected into dense per-head K/V (``AttnForwardMethod.MHA_ONE_SHOT``),
    both halves share one base pointer, one dtype and one scale, so the split
    buys nothing and only costs pipelining and registers.

    Causal masking is bottom-right aligned: query ``m`` of a sequence sits at
    absolute position ``prefix_len + m``, where ``prefix_len = kv_len - q_len``.
    """
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    # Causal cost grows with block index: block m sweeps prefix_len + m*BLOCK_M
    # keys. Program IDs dispatch roughly in order, so issuing the heavy blocks
    # first lets the cheap ones backfill the tail instead of trailing it.
    cur_block_m = NUM_BLOCKS_M - 1 - tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    cur_seq_q_start = tl.load(qo_indptr + cur_seq)
    cur_seq_q_len = tl.load(qo_indptr + cur_seq + 1) - cur_seq_q_start
    cur_seq_kv_start = tl.load(kv_indptr + cur_seq)
    cur_seq_kv_len = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start
    cur_seq_prefix_len = cur_seq_kv_len - cur_seq_q_len

    # Grid axis 2 spans the batch-max query length; short sequences bail early.
    if cur_block_m * BLOCK_M >= cur_seq_q_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)

    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_q_len
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_q_start + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        offs_qpe = (
            (cur_seq_q_start + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
            + cur_head * stride_qh
            + offs_dpe[None, :]
        )
        qpe = tl.load(Q + offs_qpe, mask=mask_m[:, None], other=0.0)
    else:
        # Never read: BLOCK_DPE is constexpr, so the whole rope branch is
        # folded away. These only keep the inner helper's signature uniform.
        offs_dpe = offs_d
        qpe = q

    # Absolute position of each query row inside its sequence.
    q_pos = cur_seq_prefix_len + cur_block_m * BLOCK_M + offs_m

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    if IS_CAUSAL:
        kv_end = tl.minimum(
            cur_seq_kv_len, cur_seq_prefix_len + (cur_block_m + 1) * BLOCK_M
        )
        # The lowest query row of this block sees keys 0..prefix_len+m*BLOCK_M,
        # so every whole BLOCK_N below that bound is unmasked for all rows.
        n_full = ((cur_seq_prefix_len + cur_block_m * BLOCK_M + 1) // BLOCK_N) * BLOCK_N
        n_full = tl.minimum(n_full, kv_end)
    else:
        kv_end = cur_seq_kv_len
        n_full = (kv_end // BLOCK_N) * BLOCK_N

    qk_scale = sm_scale * k_scale
    if logit_cap <= 0:
        qk_scale *= LOG2E

    acc, deno, e_max = _dense_prefill_inner(
        acc,
        deno,
        e_max,
        q,
        qpe,
        K,
        V,
        cur_seq_kv_start,
        cur_kv_head,
        stride_kbs,
        stride_kh,
        stride_vbs,
        stride_vh,
        offs_d,
        offs_dpe,
        offs_dv,
        q_pos,
        mask_m,
        mask_d,
        mask_dv,
        0,
        n_full,
        kv_end,
        qk_scale,
        logit_cap,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_N=BLOCK_N,
        MASKED=False,
        IS_CAUSAL=IS_CAUSAL,
        EVEN_D=EVEN_D,
        USE_FP8=USE_FP8,
        LOG2_FP8_MAX=LOG2_FP8_MAX,
    )
    acc, deno, e_max = _dense_prefill_inner(
        acc,
        deno,
        e_max,
        q,
        qpe,
        K,
        V,
        cur_seq_kv_start,
        cur_kv_head,
        stride_kbs,
        stride_kh,
        stride_vbs,
        stride_vh,
        offs_d,
        offs_dpe,
        offs_dv,
        q_pos,
        mask_m,
        mask_d,
        mask_dv,
        n_full,
        kv_end,
        kv_end,
        qk_scale,
        logit_cap,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_N=BLOCK_N,
        MASKED=True,
        IS_CAUSAL=IS_CAUSAL,
        EVEN_D=EVEN_D,
        USE_FP8=USE_FP8,
        LOG2_FP8_MAX=LOG2_FP8_MAX,
    )

    no_kv = deno == 0.0

    if STORE_LSE:
        offs_lse = (
            cur_seq_q_start + cur_block_m * BLOCK_M + offs_m
        ) * stride_lse_bs + cur_head * stride_lse_h
        # e_max is in log2 units because qk carries the folded LOG2E. Under
        # FP8 deno also carries the exponent-bias lift; undoing it in log space
        # is one more constant on the same term.
        if USE_FP8:
            lse = tl.log(deno) + (e_max - LOG2_FP8_MAX) * LN2
        else:
            lse = tl.log(deno) + e_max * LN2
        lse = tl.where(no_kv, float("-inf"), lse)
        tl.store(Lse + offs_lse, lse, mask=mask_m)

    offs_o = (
        (cur_seq_q_start + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    # The FP8 lift applied to P divides out between acc and deno, so v_scale
    # is the only surviving factor.
    out_scale = v_scale
    deno_safe = tl.where(no_kv, 1.0, deno)
    tl.store(
        O + offs_o,
        acc * (out_scale / deno_safe[:, None]),
        mask=mask_m[:, None] & mask_dv[None, :],
    )


def can_use_dense_prefill_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    logit_cap: float,
) -> bool:
    """Whether q/k/v may be cast to FP8 ahead of ``dense_prefill_attention_fwd``.

    Deliberately as narrow as the zero-prefix gate in ``extend_attention_fwd``:
    gfx950, BF16 dense inputs, plain causal softmax. Callers are responsible
    for having already rejected custom masks, sinks, SWA and score mods.
    """
    return (
        _is_gfx95
        and envs.SGLANG_TRITON_FP8_PREFILL_ATTN.get()
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and is_causal
        and logit_cap <= 0
    )


def dense_prefill_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    max_len_q: int,
    sm_scale: Optional[float] = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    logit_cap: float = 0.0,
    is_causal: bool = True,
    lse: Optional[torch.Tensor] = None,
) -> None:
    """Dense varlen prefill over a fully materialized K/V.

    q/o are addressed by ``qo_indptr``; k/v by ``kv_indptr``, whose
    per-sequence length must be >= the query length. The excess leading rows
    are the cached prefix, which every query of that sequence attends. Writes
    ``o``, and ``lse`` (natural log) when provided.

    Shapes::

        q : [sum(q_len),  H,    Lq]      o : [sum(q_len), H, Lv]
        k : [sum(kv_len), H_kv, Lq]      v : [sum(kv_len), H_kv, Lv]
    """
    Lq, Lk, Lv = q.shape[-1], k.shape[-1], v.shape[-1]
    assert Lq == Lk, f"q/k head dims must match, got {Lq} vs {Lk}"
    assert k.shape[0] == v.shape[0], (
        f"k/v token counts must match, got {k.shape[0]} vs {v.shape[0]}"
    )

    sm_scale = sm_scale or 1.0 / (Lq**0.5)
    batch_size = qo_indptr.shape[0] - 1
    head_num = q.shape[1]
    kv_group_num = q.shape[1] // k.shape[1]

    # Shares the extend-attention tables: same head dims, same archs, and the
    # 192/128 K3 entry is the shape this path exists to serve.
    BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )
    assert BLOCK_DMODEL + BLOCK_DPE >= Lq, (
        f"tile {BLOCK_DMODEL}+{BLOCK_DPE} cannot cover head dim {Lq}"
    )

    # Both sides of every tl.dot must share a dtype, so a mixed bf16-q/fp8-k
    # pair does not compile. That pair is reachable: on gfx95 with MXFP4
    # kv_b_proj weights, forward_mha_rocm fuses the up-projection with the FP8
    # cast (fused_gemm_afp4wfp4_split_cat) and hands back k/v already in e4m3
    # while q is still bf16. Follow the cheap direction -- promote q rather
    # than upcast the far larger k/v -- and keep the P scaling consistent with
    # it. p is cast to v.dtype, so v decides the underflow lift too.
    fp8 = torch.float8_e4m3fn
    if fp8 in (q.dtype, k.dtype, v.dtype):
        q, k, v = q.to(fp8), k.to(fp8), v.to(fp8)
    else:
        assert q.dtype == k.dtype == v.dtype, (
            f"q/k/v dtypes must match, got {q.dtype}/{k.dtype}/{v.dtype}"
        )
    use_fp8 = q.dtype == fp8
    fp8_max = torch.finfo(fp8).max if use_fp8 else 1.0

    store_lse = lse is not None
    stride_lse_bs = lse.stride(0) if store_lse else 0
    stride_lse_h = lse.stride(1) if store_lse else 0

    extra_kargs = {}
    if _is_hip:
        # No kpack: gfx950 overwrites it to 1 and warns on every launch.
        # matrix_instr_nonkdim=32 was measured and is ~1.4x slower here.
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16}

    num_stages = _get_num_stages_for_extend_attention(Lq, Lv, BLOCK_N)
    if _is_gfx95 and Lq == 192 and Lv == 128 and use_fp8:
        # The shared table is tuned for the two-stage absorbed kernel; this
        # sweep is mask-free over its interior and wants a wider KV tile.
        # FP8 only: at BLOCK_N=128 the BF16 K/V tiles need 168 KB of LDS
        # against a 160 KB limit, so BF16 stays on the narrow tile below.
        # Swept BLOCK_M x BLOCK_N x warps x stages over the three shapes this
        # path actually sees (FP8, ms):
        #
        #                    q16384/p65536   q8192/p32768   q2464/p65536
        #   128/64  w4 st3       7.89            4.00           1.28
        #   128/128 w4 st2       7.12            3.56           1.18
        #   256/128 w4 st2       6.91            3.50           2.08
        #
        # BLOCK_M=256 edges ahead on full chunks but halves the M-block count,
        # which starves the 256 CUs on the short trailing chunk of a request --
        # 1.6x slower there. 128/128 wins everywhere. At BLOCK_N=128 the loop
        # body already covers the load latency, so the deeper pipeline that
        # helped at BLOCK_N=64 no longer pays (7.12 at 2 stages vs 7.24 at 3).
        BLOCK_N = 128
        num_warps = 4
        num_stages = 2
    elif _is_gfx95 and Lq == 192 and Lv == 128:
        # BF16, stuck on BLOCK_N=64 by LDS: there the mask-free interior does
        # pipeline deeper than the table's two stages (10.90ms vs 11.10ms at
        # 16K queries over a 64K prefix). 4 stages does not compile (Triton
        # asserts in its pipeliner).
        num_stages = 3

    num_blocks_m = triton.cdiv(max_len_q, BLOCK_M)
    grid = (batch_size, head_num, num_blocks_m)

    _fwd_kernel_dense_prefill[grid](
        q,
        k,
        v,
        o,
        lse,
        qo_indptr,
        kv_indptr,
        sm_scale,
        k_scale,
        v_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        o.stride(0),
        o.stride(1),
        stride_lse_bs,
        stride_lse_h,
        kv_group_num=kv_group_num,
        logit_cap=logit_cap,
        Lq=Lq,
        Lv=Lv,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_CAUSAL=is_causal,
        STORE_LSE=store_lse,
        USE_FP8=use_fp8,
        LOG2_FP8_MAX=math.log2(fp8_max),
        EVEN_D=(BLOCK_DMODEL + BLOCK_DPE == Lq and BLOCK_DV == Lv),
        NUM_BLOCKS_M=num_blocks_m,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_kargs,
    )
