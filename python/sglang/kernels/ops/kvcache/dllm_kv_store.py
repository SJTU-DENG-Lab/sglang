# SPDX-License-Identifier: Apache-2.0
"""Zero-Write Active KV cache store kernel for dLLM Block Buffer & Async PP.

Tokens with ``loc < 0`` (ACTIVE / DUMMY blocks) return immediately without
reading K/V or writing to HBM, eliminating scratch KV allocation, HBM write
amplification, and RadixCache pollution.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dllm_store_kv_cache_skip_neg_3d_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    loc_ptr,
    k_stride_n,
    k_stride_h,
    k_stride_d,
    v_stride_n,
    v_stride_h,
    v_stride_d,
    kc_stride_n,
    kc_stride_h,
    kc_stride_d,
    vc_stride_n,
    vc_stride_h,
    vc_stride_d,
    N,
    H: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N:
        return

    slot = tl.load(loc_ptr + pid).to(tl.int64)
    if slot < 0:
        return

    offs_dk = tl.arange(0, BLOCK_DK)
    mask_dk = offs_dk < D_K
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < D_V

    for h in tl.static_range(H):
        k_val = tl.load(
            k_ptr + pid * k_stride_n + h * k_stride_h + offs_dk * k_stride_d,
            mask=mask_dk,
        )
        tl.store(
            k_cache_ptr + slot * kc_stride_n + h * kc_stride_h + offs_dk * kc_stride_d,
            k_val,
            mask=mask_dk,
        )
        v_val = tl.load(
            v_ptr + pid * v_stride_n + h * v_stride_h + offs_dv * v_stride_d,
            mask=mask_dv,
        )
        tl.store(
            v_cache_ptr + slot * vc_stride_n + h * vc_stride_h + offs_dv * vc_stride_d,
            v_val,
            mask=mask_dv,
        )


@triton.jit
def _dllm_store_kv_cache_skip_neg_4d_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    loc_ptr,
    k_stride_n,
    k_stride_h,
    k_stride_d,
    v_stride_n,
    v_stride_h,
    v_stride_d,
    kc_stride_page,
    kc_stride_tok,
    kc_stride_h,
    kc_stride_d,
    vc_stride_page,
    vc_stride_tok,
    vc_stride_h,
    vc_stride_d,
    N,
    PAGE_SIZE: tl.constexpr,
    H: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N:
        return

    slot = tl.load(loc_ptr + pid).to(tl.int64)
    if slot < 0:
        return

    page_id = slot // PAGE_SIZE
    tok_off = slot % PAGE_SIZE

    offs_dk = tl.arange(0, BLOCK_DK)
    mask_dk = offs_dk < D_K
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < D_V

    for h in tl.static_range(H):
        k_val = tl.load(
            k_ptr + pid * k_stride_n + h * k_stride_h + offs_dk * k_stride_d,
            mask=mask_dk,
        )
        tl.store(
            k_cache_ptr
            + page_id * kc_stride_page
            + tok_off * kc_stride_tok
            + h * kc_stride_h
            + offs_dk * kc_stride_d,
            k_val,
            mask=mask_dk,
        )
        v_val = tl.load(
            v_ptr + pid * v_stride_n + h * v_stride_h + offs_dv * v_stride_d,
            mask=mask_dv,
        )
        tl.store(
            v_cache_ptr
            + page_id * vc_stride_page
            + tok_off * vc_stride_tok
            + h * vc_stride_h
            + offs_dv * vc_stride_d,
            v_val,
            mask=mask_dv,
        )


def store_kv_cache_skip_neg(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    loc: torch.Tensor,
    *,
    page_size: int = 1,
    use_hnd: bool = False,
) -> None:
    """Store K/V rows into paged/flat KV buffers, skipping tokens where loc < 0.

    Supports:
    - 3D ``[num_slots, H, D]`` NHD buffers
    - 4D ``[num_pages, page_size, H, D]`` page-major NHD buffers
    - 4D ``[num_pages, H, page_size, D]`` HND buffers (``use_hnd=True``)
    """
    n_tokens = int(cache_k.shape[0])
    if n_tokens == 0:
        return

    h_kv = int(cache_k.shape[1])
    d_k = int(cache_k.shape[2])
    d_v = int(cache_v.shape[2])
    block_dk = triton.next_power_of_2(d_k)
    block_dv = triton.next_power_of_2(d_v)

    if k_buf.ndim == 3:
        _dllm_store_kv_cache_skip_neg_3d_kernel[(n_tokens,)](
            cache_k,
            cache_v,
            k_buf,
            v_buf,
            loc,
            cache_k.stride(0),
            cache_k.stride(1),
            cache_k.stride(2),
            cache_v.stride(0),
            cache_v.stride(1),
            cache_v.stride(2),
            k_buf.stride(0),
            k_buf.stride(1),
            k_buf.stride(2),
            v_buf.stride(0),
            v_buf.stride(1),
            v_buf.stride(2),
            n_tokens,
            H=h_kv,
            D_K=d_k,
            D_V=d_v,
            BLOCK_DK=block_dk,
            BLOCK_DV=block_dv,
        )
    elif k_buf.ndim == 4:
        if use_hnd:
            kc_page, kc_h, kc_tok, kc_d = k_buf.stride()
            vc_page, vc_h, vc_tok, vc_d = v_buf.stride()
            eff_page_size = int(k_buf.shape[2])
        else:
            kc_page, kc_tok, kc_h, kc_d = k_buf.stride()
            vc_page, vc_tok, vc_h, vc_d = v_buf.stride()
            eff_page_size = int(k_buf.shape[1])
        if page_size > 1:
            assert eff_page_size == page_size, (
                f"KV buffer page dim {eff_page_size} != page_size {page_size}"
            )
        _dllm_store_kv_cache_skip_neg_4d_kernel[(n_tokens,)](
            cache_k,
            cache_v,
            k_buf,
            v_buf,
            loc,
            cache_k.stride(0),
            cache_k.stride(1),
            cache_k.stride(2),
            cache_v.stride(0),
            cache_v.stride(1),
            cache_v.stride(2),
            kc_page,
            kc_tok,
            kc_h,
            kc_d,
            vc_page,
            vc_tok,
            vc_h,
            vc_d,
            n_tokens,
            PAGE_SIZE=eff_page_size,
            H=h_kv,
            D_K=d_k,
            D_V=d_v,
            BLOCK_DK=block_dk,
            BLOCK_DV=block_dv,
        )
    else:
        valid = loc >= 0
        if not bool(valid.any()):
            return
        v_loc = loc[valid]
        k_buf[v_loc] = cache_k[valid]
        v_buf[v_loc] = cache_v[valid]
