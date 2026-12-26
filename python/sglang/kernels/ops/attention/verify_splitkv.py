"""Split-KV (flash-decode) attention for causal speculative *verify* (EAGLE/Clover).

Only valid when speculative ``topk == 1`` (the speculative verify mask reduces
to a pure causal chain); the caller gates on that. ``topk > 1`` trees fall back
to ``extend_attention_fwd``.

On the Triton backend, target-verify otherwise runs through the prefill
``extend_attention_fwd``, which loops the (long) prefix KV serially per
(sequence, head). With only a small draft block per sequence (e.g. EAGLE
``L_EXT=4`` or Clover ``L_EXT=16..32``), that leaves GPU memory bandwidth
under-utilized at long context. This kernel instead:
  1. Packs GQA query heads sharing the same KV head into a single CTA tile
     (``BLOCK_M = BLOCK_Q * HEADS_PER_CTA``), cutting prefix K/V HBM traffic
     by up to ``kv_group_num`` (4x-8x on Clover TP=1/2/4) while loading K as
     ``[BLOCK_N, BLOCK_DMODEL]`` (128-bit coalesced ``cp.async``) + ``tl.trans``.
  2. Splits the prefix KV across parallel programs with SM-aware ``N_SPLITS``
     and on-device short-prefix coalescing (``MIN_SPLIT_TOKENS``) so CUDA
     Graphs captured for long context stay fast when replayed at short prefix.
  3. Fuses the causal draft-draft attention block into split 0 while ``Q`` is
     still hot in registers (using Tensor Core ``tl.dot`` and writing directly
     to ``O_Out`` when ``N_SPLITS == 1``).
  4. Reduces active prefix splits in a lightweight vectorized Stage 2 kernel
     (0 register spills, 0 B shared memory, skips HBM reads of inactive splits).

Two Triton kernels:
  * ``_verify_prefix_stage1``: GQA-grouped split-KV over the shared prefix +
    fused causal draft-draft block on split 0. Applies fp8 dequant multipliers
    ``k_scale`` (on prefix QK score) and ``v_scale`` (on prefix output, before
    merging draft-draft), matching ``extend_attention_fwd``'s ``_fwd_kernel``.
  * ``_verify_combine_stage2``: vectorized base-2 LSE merge over active splits
    (plus optional per-head attention sinks) writing the final output.

SM86/SM89 (RTX 3090/4090, 101 KB opt-in shared memory limit) safety:
  All tile configs selected on GPUs with ``max_optin_smem < 110 KB`` stay
  strictly ``<= 90 KiB`` shared memory with 0 register spills; SM80+ (A100/H100,
  164+ KiB) unlocks ``num_stages=2`` on ``BLOCK_M=128, D=256`` (104 KiB, 0 spills).

``verify_splitkv_fwd(...)`` takes the SAME positional args as
``extend_attention_fwd``; it runs the split-KV path when it can serve the case
bit-equivalently and returns True, otherwise returns False (doing nothing) so
the caller falls back to ``extend_attention_fwd``.
"""

import functools

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_MIN_BLOCK_KV = 32
_MIN_SPLIT_TOKENS = 128

# AMD/CDNA-only Triton launch hints (waves_per_eu, matrix_instr_nonkdim); NVIDIA's
# Triton rejects these kwargs, so only pass them on ROCm. The kernel itself is
# dispatched on CUDA and on gfx950 (see TritonAttnBackend).
_IS_HIP = is_hip()
_AMD_LAUNCH_KWARGS = {"waves_per_eu": 4, "matrix_instr_nonkdim": 16} if _IS_HIP else {}

DEFAULT_N_SPLITS = 8
DEFAULT_BLOCK_N = 32
DEFAULT_NUM_WARPS = 4
_BLOCK_CONFIG = {
    # head_dim: (BLOCK_N, num_warps)
    256: (32, 4),
}


@functools.lru_cache(maxsize=16)
def _device_props(device_index: int) -> tuple[int, int]:
    """Return (sm_count, max_optin_shared_bytes) for a CUDA/HIP device."""
    props = torch.cuda.get_device_properties(device_index)
    sm_count = int(props.multi_processor_count)
    max_optin = int(
        getattr(
            props,
            "shared_memory_per_block_optin",
            getattr(props, "shared_memory_per_block", 49152),
        )
    )
    return sm_count, max_optin


def block_config(head_dim):
    """Return (BLOCK_N, num_warps) for a head_dim; default for untuned dims."""
    return _BLOCK_CONFIG.get(head_dim, (DEFAULT_BLOCK_N, DEFAULT_NUM_WARPS))


def _largest_pow2_divisor(n: int, cap: int) -> int:
    """Return the largest power of 2 dividing ``n`` that is ``<= cap``."""
    v = 1
    limit = min(n, cap)
    while v * 2 <= limit and n % (v * 2) == 0:
        v *= 2
    return v


def _select_tile_config(
    bs: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    l_ext: int,
    sm86_smem_cap: bool,
) -> tuple[int, int, int, int, int, int]:
    """Select zero-spill, SM86/SM89-safe (BLOCK_M, BLOCK_N, num_warps,
    num_stages, heads_per_cta, block_q) for Stage 1.

    On D=256 (Clover):
      - BM=128, BN=32, w=8 halves KV HBM reads vs BM=64 (0 spills; 104 KiB at
        num_stages=2 on SM80+, 88 KiB at num_stages=1 on SM86/SM89 <= 101 KB).
        Selected whenever l_ext * heads_per_cta >= 96 and base_ctas_128 >= 4.
      - BM=64, BN=32, w=4, s=2 (68 KiB, 0 spills, SM86/SM89 safe) wins at tiny
        base_ctas (e.g. bs=1 TP=2/4) where extra Q-tile parallelism saturates SMs.
      - For small draft blocks (e.g. EAGLE L_EXT=1..4), BM shrinks to the
        smallest power-of-2 >= 16 covering l_ext * heads_per_cta.
    """
    group = h_q // h_kv
    if head_dim > 128:
        h_cta_128 = _largest_pow2_divisor(group, 128)
        bq_128 = 128 // h_cta_128
        g_tiles_128 = group // h_cta_128
        nq_128 = triton.cdiv(l_ext, bq_128)
        base_ctas_128 = bs * h_kv * g_tiles_128 * nq_128
        if l_ext * h_cta_128 >= 96 and base_ctas_128 >= 4:
            # SM86/SM89 (101 KB opt-in smem limit) uses num_stages=1 (88 KiB);
            # SM80+ (164+ KiB) uses num_stages=2 (104 KiB). Both have 0 spills.
            n_stages = 1 if (sm86_smem_cap or _IS_HIP) else 2
            return 128, 32, 8, n_stages, h_cta_128, bq_128

        h_cta_64 = _largest_pow2_divisor(group, 64)
        work_rows = l_ext * h_cta_64
        if work_rows >= 48:
            bm = 64
        elif work_rows >= 24:
            bm = 32
        else:
            bm = 16
        h_cta = _largest_pow2_divisor(group, bm)
        bq = bm // h_cta
        n_stages = 1 if _IS_HIP else 2
        return bm, 32, 4, n_stages, h_cta, bq

    # head_dim <= 128 (e.g. 64 / 128): low register & smem footprint.
    h_cta_64 = _largest_pow2_divisor(group, 64)
    work_rows = l_ext * h_cta_64
    if work_rows >= 48:
        bm = 64
    elif work_rows >= 24:
        bm = 32
    else:
        bm = 16
    h_cta = _largest_pow2_divisor(group, bm)
    bq = bm // h_cta
    bn = 64 if (head_dim <= 64 or not sm86_smem_cap) and not _IS_HIP else 32
    n_stages = 1 if _IS_HIP else 2
    return bm, bn, 4, n_stages, h_cta, bq


# ---------------------------------------------------------------------------
# Adaptive N_SPLITS (static-shape only, CUDA/HIP-graph capture safe).
# ---------------------------------------------------------------------------
def choose_n_splits(
    avg_seqlen,
    *,
    base_ctas: int | None = None,
    sm_count: int | None = None,
):
    """Pick power-of-2 N_SPLITS from static shapes only (no device->host sync).

    When ``base_ctas`` and ``sm_count`` are provided, scales splits to saturate
    the device's SMs and avoid wave-tail quantization while capping by useful
    work per split. Inside CUDA Graph capture, ``kv_indices`` is sized to the
    static pool upper bound so ``avg_seqlen`` is large; on-device short-prefix
    coalescing (``MIN_SPLIT_TOKENS``) collapses excess splits when replayed at
    short prefixes.
    """
    s = int(avg_seqlen)
    if base_ctas is not None and sm_count is not None and sm_count > 0:
        if s <= 0:
            return 1
        target_ctas = (
            max(256, 2 * sm_count) if base_ctas <= 32 else max(512, 4 * sm_count)
        )
        ideal = max(1, target_ctas // max(1, base_ctas))
        max_useful = max(1, s // _MIN_SPLIT_TOKENS)
        max_splits = 32 if base_ctas <= 4 else 16
        raw = min(max_splits, ideal, max_useful)
        if raw <= 1:
            return 1
        return 1 << (raw.bit_length() - 1)

    # Legacy heuristic when called with only avg_seqlen.
    if s < 4096:
        return 4
    elif s < 8192:
        return 8
    else:
        return 16


@triton.jit
def _verify_prefix_stage1(
    Q,  # [extend_tokens, H_Q, D]
    K_Extend,  # [extend_tokens, H_KV, D]
    V_Extend,  # [extend_tokens, H_KV, Dv]
    K_Buffer,  # [pool_tokens, H_KV, D]
    V_Buffer,  # [pool_tokens, H_KV, Dv]
    sm_scale,
    k_scale,  # fp8 dequant multiplier for prefix K (1.0 if bf16)
    v_scale,  # fp8 dequant multiplier for prefix V (1.0 if bf16)
    qo_indptr,  # [BS+1] int32  -> rows of Q (draft queries)
    kv_indptr,  # [BS+1] int32  -> rows of kv_indices (prefix)
    kv_indices,  # [sum prefix] int64
    Att_Out,  # [BS, H_Q, N_SPLITS, L_PAD, Dv] fp32 (unused if DIRECT_OUT)
    Att_Lse,  # [BS, H_Q, N_SPLITS, L_PAD]     fp32 (unused if DIRECT_OUT)
    O_Out,  # [extend_tokens, H_Q, Dv]         (written only if DIRECT_OUT)
    Sinks,  # [H_Q]                            (read only if DIRECT_OUT & HAS_SINK)
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_keh,
    stride_vebs,
    stride_veh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_oobs,
    stride_ooh,
    KV_GROUP_NUM: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    G_TILES: tl.constexpr,
    NUM_Q_TILES: tl.constexpr,
    N_SPLITS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_SPLIT_TOKENS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    EVEN_D: tl.constexpr,
    USE_V_SCALE: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    # L2-swizzled grid: (N_SPLITS * NUM_Q_TILES, H_KV * G_TILES, BS).
    # Consecutive CTAs share the same (cur_batch, cur_kv_head, cur_split) so
    # multiple Q-tiles hit L2 cache on the exact same prefix K/V slice.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    cur_batch = tl.program_id(2)
    LOG2E: tl.constexpr = 1.4426950408889634

    cur_split = pid0 // NUM_Q_TILES
    cur_q_tile = pid0 % NUM_Q_TILES
    cur_kv_head = pid1 // G_TILES
    cur_g_tile = pid1 % G_TILES

    cur_q_start = tl.load(qo_indptr + cur_batch)
    l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
    q_tile_base = cur_q_tile * BLOCK_Q
    if q_tile_base >= l_ext:
        return

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx

    # Split sizing with MIN_SPLIT_TOKENS floor so CUDA Graphs captured with
    # large N_SPLITS collapse cleanly onto fewer active splits at short prefix.
    raw_per_split = tl.cdiv(tl.cdiv(cur_batch_seq_len, N_SPLITS), BLOCK_N) * BLOCK_N
    kv_len_per_split = tl.maximum(raw_per_split, MIN_SPLIT_TOKENS)
    split_kv_start = kv_len_per_split * cur_split
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    head_base = cur_kv_head * KV_GROUP_NUM + cur_g_tile * HEADS_PER_CTA

    # Inactive prefix split (cur_split > 0 never runs the draft-draft block):
    # write -inf LSE sentinel so stage2 skips its Att_Out HBM load cleanly.
    if split_kv_start >= split_kv_end and cur_split > 0:
        offs_m = tl.arange(0, BLOCK_M)
        q_rel = q_tile_base + (offs_m // HEADS_PER_CTA)
        cur_head = head_base + (offs_m % HEADS_PER_CTA)
        mask_m = q_rel < l_ext
        offs_lse = (
            cur_batch * stride_lb
            + cur_head * stride_lh
            + cur_split * stride_ls
            + q_rel
        )
        tl.store(
            Att_Lse + offs_lse,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=mask_m,
        )
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m_init = tl.arange(0, BLOCK_M)
    q_rel_init = q_tile_base + (offs_m_init // HEADS_PER_CTA)
    cur_head_init = head_base + (offs_m_init % HEADS_PER_CTA)
    mask_m_init = q_rel_init < l_ext

    # Q tile: [BLOCK_M, BLOCK_DMODEL] packing BLOCK_Q tokens x HEADS_PER_CTA heads.
    offs_q = (
        (cur_q_start + q_rel_init)[:, None] * stride_qbs
        + cur_head_init[:, None] * stride_qh
        + offs_d[None, :]
    )
    if EVEN_D:
        q = tl.load(Q + offs_q, mask=mask_m_init[:, None], other=0.0)
    else:
        q = tl.load(
            Q + offs_q,
            mask=mask_m_init[:, None] & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)

    # ---- (a) Prefix KV loop (non-causal, fp8 k_scale / v_scale supported) --
    if split_kv_end > split_kv_start:
        qk_scale_pre_log2 = sm_scale * k_scale * LOG2E
        base_offs_k = cur_kv_head * stride_buf_kh + offs_d[None, :]
        base_offs_v = cur_kv_head * stride_buf_vh + offs_dv[None, :]
        q_k = q.to(K_Buffer.dtype.element_ty)

        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n_cur = start_n + offs_n
            n_mask = offs_n_cur < split_kv_end
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n_cur,
                mask=n_mask,
                other=0,
            ).to(tl.int64)

            # Load K as [BLOCK_N, BLOCK_DMODEL] so HEAD_DIM is the contiguous
            # last dimension (128-bit coalesced cp.async), then transpose for dot.
            offs_buf_k = kv_loc[:, None] * stride_buf_kbs + base_offs_k
            if EVEN_D:
                k = tl.load(K_Buffer + offs_buf_k, mask=n_mask[:, None], other=0.0)
            else:
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=n_mask[:, None] & (offs_d[None, :] < HEAD_DIM),
                    other=0.0,
                )
            qk = tl.dot(q_k, tl.trans(k), out_dtype=tl.float32) * qk_scale_pre_log2
            if start_n + BLOCK_N > split_kv_end:
                qk = tl.where(n_mask[None, :], qk, float("-inf"))

            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp2(e_max - n_e_max)
            p = tl.exp2(qk - n_e_max[:, None])
            e_sum = e_sum * re_scale + tl.sum(p, 1)

            offs_buf_v = kv_loc[:, None] * stride_buf_vbs + base_offs_v
            if EVEN_D:
                v = tl.load(V_Buffer + offs_buf_v, mask=n_mask[:, None], other=0.0)
            else:
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                )
            acc = tl.dot(
                p.to(v.dtype), v, acc=acc * re_scale[:, None], out_dtype=tl.float32
            )
            e_max = n_e_max

        # fp8 dequant of prefix V only (applied before merging unscaled draft V).
        if USE_V_SCALE:
            acc *= v_scale

    # Recompute row indices after prefix loop to keep register pressure at 0 spills.
    offs_m = tl.arange(0, BLOCK_M)
    q_rel = q_tile_base + (offs_m // HEADS_PER_CTA)
    cur_head = head_base + (offs_m % HEADS_PER_CTA)
    mask_m = q_rel < l_ext

    # ---- (b) Split 0 fuses causal draft-draft attention while Q is hot -----
    if cur_split == 0:
        qk_scale_log2 = sm_scale * LOG2E
        ext_end = tl.minimum(l_ext, q_tile_base + BLOCK_Q)
        base_offs_ke = cur_kv_head * stride_keh + offs_d[None, :]
        base_offs_ve = cur_kv_head * stride_veh + offs_dv[None, :]
        for ext_start_n in range(0, ext_end, BLOCK_N):
            ext_start_n = tl.multiple_of(ext_start_n, BLOCK_N)
            offs_n_cur = ext_start_n + offs_n
            n_mask = offs_n_cur < ext_end
            causal_mask = (
                (offs_n_cur[None, :] <= q_rel[:, None])
                & mask_m[:, None]
                & n_mask[None, :]
            )

            offs_ke = (cur_q_start + offs_n_cur)[:, None] * stride_kebs + base_offs_ke
            if EVEN_D:
                ke = tl.load(K_Extend + offs_ke, mask=n_mask[:, None], other=0.0)
            else:
                ke = tl.load(
                    K_Extend + offs_ke,
                    mask=n_mask[:, None] & (offs_d[None, :] < HEAD_DIM),
                    other=0.0,
                )
            # NO k_scale / v_scale on fresh bf16 draft K/V.
            qk = tl.dot(q, tl.trans(ke), out_dtype=tl.float32) * qk_scale_log2
            qk = tl.where(causal_mask, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_safe = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_safe, e_max)
            re_scale = tl.exp2(e_max - n_e_max)
            p = tl.exp2(qk - n_e_max[:, None])
            e_sum = e_sum * re_scale + tl.sum(p, 1)

            offs_ve = (cur_q_start + offs_n_cur)[:, None] * stride_vebs + base_offs_ve
            if EVEN_D:
                ve = tl.load(V_Extend + offs_ve, mask=n_mask[:, None], other=0.0)
            else:
                ve = tl.load(
                    V_Extend + offs_ve,
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                )
            acc = tl.dot(
                p.to(ve.dtype), ve, acc=acc * re_scale[:, None], out_dtype=tl.float32
            )
            e_max = n_e_max

    # ---- (c) Epilogue: direct output (N_SPLITS==1) or partial store --------
    if DIRECT_OUT:
        if HAS_SINK:
            sink_log2 = tl.load(Sinks + cur_head).to(tl.float32) * LOG2E
            m_all = tl.maximum(e_max, sink_log2)
            w_acc = tl.exp2(e_max - m_all)
            e_sum = e_sum * w_acc + tl.exp2(sink_log2 - m_all)
            acc = acc * w_acc[:, None]
        no_kv = (e_sum == 0.0) | (~mask_m)
        deno_safe = tl.where(no_kv, 1.0, e_sum)
        out_val = tl.where(no_kv[:, None], 0.0, acc / deno_safe[:, None])
        offs_oo = (
            (cur_q_start + q_rel)[:, None] * stride_oobs
            + cur_head[:, None] * stride_ooh
            + offs_dv[None, :]
        )
        tl.store(
            O_Out + offs_oo,
            out_val.to(O_Out.dtype.element_ty),
            mask=(
                mask_m[:, None]
                if EVEN_D
                else (mask_m[:, None] & (offs_dv[None, :] < V_HEAD_DIM))
            ),
        )
    else:
        no_kv = (e_sum == 0.0) | (~mask_m)
        deno_safe = tl.where(no_kv, 1.0, e_sum)
        lse2 = tl.where(no_kv, float("-inf"), e_max + tl.log2(deno_safe))
        out_split = tl.where(no_kv[:, None], 0.0, acc / deno_safe[:, None])

        offs_lse = (
            cur_batch * stride_lb
            + cur_head * stride_lh
            + cur_split * stride_ls
            + q_rel
        )
        tl.store(Att_Lse + offs_lse, lse2, mask=mask_m)

        offs_o = (
            cur_batch * stride_ob
            + cur_head[:, None] * stride_oh
            + cur_split * stride_os
            + q_rel[:, None] * stride_ol
            + offs_dv[None, :]
        )
        tl.store(
            Att_Out + offs_o,
            out_split,
            mask=(
                mask_m[:, None]
                if EVEN_D
                else (mask_m[:, None] & (offs_dv[None, :] < V_HEAD_DIM))
            ),
        )


@triton.jit
def _verify_combine_stage2(
    Att_Out,  # [BS, H_Q, N_SPLITS, L_PAD, Dv] fp32
    Att_Lse,  # [BS, H_Q, N_SPLITS, L_PAD]     fp32 (base-2 LSE)
    O_Out,  # [extend_tokens, H_Q, Dv]         (final, written)
    Sinks,  # [H_Q] per-head sink logits (read only if HAS_SINK)
    qo_indptr,  # [BS+1] int32
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_oobs,
    stride_ooh,
    L_EXT_REAL: tl.constexpr,
    N_SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    EVEN_DV: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Vectorized base-2 LSE merge over active prefix/draft splits (0 spills, 0 B smem)."""
    tok_id = tl.program_id(0)
    cur_head = tl.program_id(1)
    LOG2E: tl.constexpr = 1.4426950408889634

    cur_batch = tok_id // L_EXT_REAL
    cur_l = tok_id % L_EXT_REAL
    cur_q_start = tl.load(qo_indptr + cur_batch)

    offs_dv = tl.arange(0, BLOCK_DV)
    offs_s = tl.arange(0, SPLITS_POW2)
    s_mask = offs_s < N_SPLITS

    lse_base = cur_batch * stride_lb + cur_head * stride_lh + cur_l
    ao_base = cur_batch * stride_ob + cur_head * stride_oh + cur_l * stride_ol

    lse_vec = tl.load(
        Att_Lse + lse_base + offs_s * stride_ls,
        mask=s_mask,
        other=float("-inf"),
    )
    global_max = tl.max(lse_vec, axis=0)
    if HAS_SINK:
        sink_log2 = tl.load(Sinks + cur_head).to(tl.float32) * LOG2E
        global_max = tl.maximum(global_max, sink_log2)

    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
    deno = tl.full((), 0.0, dtype=tl.float32)
    for s in tl.static_range(N_SPLITS):
        lse_s = tl.load(Att_Lse + lse_base + s * stride_ls)
        if lse_s > float("-inf"):
            w_s = tl.exp2(lse_s - global_max)
            if EVEN_DV:
                o_s = tl.load(Att_Out + ao_base + s * stride_os + offs_dv)
            else:
                o_s = tl.load(
                    Att_Out + ao_base + s * stride_os + offs_dv,
                    mask=offs_dv < V_HEAD_DIM,
                    other=0.0,
                )
            acc += o_s * w_s
            deno += w_s

    if HAS_SINK:
        deno += tl.exp2(sink_log2 - global_max)

    out = tl.where(deno > 0.0, acc / tl.where(deno > 0.0, deno, 1.0), 0.0)
    offs_oo = (cur_q_start + cur_l) * stride_oobs + cur_head * stride_ooh + offs_dv
    if EVEN_DV:
        tl.store(O_Out + offs_oo, out.to(O_Out.dtype.element_ty))
    else:
        tl.store(
            O_Out + offs_oo,
            out.to(O_Out.dtype.element_ty),
            mask=offs_dv < V_HEAD_DIM,
        )


# Shared flat scratch pool keyed by (h_q, v_head_dim, l_ext, device_str).
# All N_SPLITS variants for the same model head shape reuse one fixed-address
# pool (sized for cap_bs_splits = max(max_bs * 8, 64)) so GPU VRAM stays small
# (~50-200 MB) and captured CUDA Graph pointers never move.
_SCRATCH_POOL = {}


def _get_shared_scratch(max_bs, n_splits, h_q, l_pad, v_head_dim, device):
    need_units = max(max_bs * min(n_splits, 8), max_bs * n_splits if max_bs <= 8 else 0, 64)
    # Guarantee enough room for any call up to max_bs at this n_splits as well as
    # small-bs high-split calls without reallocating after capture.
    need_units = max(need_units, max_bs * n_splits)
    key = (h_q, l_pad, v_head_dim, str(device))
    entry = _SCRATCH_POOL.get(key)
    if entry is None or entry[0] < need_units:
        cap = max(need_units, 64)
        out_flat = torch.empty(
            cap * h_q * l_pad * v_head_dim, dtype=torch.float32, device=device
        )
        lse_flat = torch.empty(cap * h_q * l_pad, dtype=torch.float32, device=device)
        entry = (cap, out_flat, lse_flat)
        _SCRATCH_POOL[key] = entry
    return entry[1], entry[2]


class VerifySplitKV:
    """Pre-allocates scratch buffers for a problem shape and runs the split-KV
    verify attention end to end (Stage 1 GQA-grouped prefix + fused causal
    draft-draft; Stage 2 vectorized LSE combine when ``n_splits > 1``).

    Buffers are sized by ``max_bs`` (constant for the server lifetime) and
    reused for every batch size ``<= max_bs``, so their addresses stay fixed
    (CUDA/HIP-graph safe) and GPU memory does not grow per batch size."""

    def __init__(
        self,
        max_bs,
        h_q,
        h_kv,
        head_dim,
        v_head_dim,
        l_ext,
        device="cuda",
        n_splits=DEFAULT_N_SPLITS,
        block_n=DEFAULT_BLOCK_N,
        num_warps=DEFAULT_NUM_WARPS,
        *,
        block_m=None,
        num_stages=None,
        heads_per_cta=None,
        block_q=None,
        use_shared_pool=False,
    ):
        self.h_q = h_q
        self.h_kv = h_kv
        self.group = h_q // h_kv
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.l_ext = l_ext
        self.l_pad = l_ext
        self.device = device
        self.n_splits = max(1, int(n_splits))
        self.use_shared_pool = use_shared_pool

        if block_m is None or num_stages is None or heads_per_cta is None or block_q is None:
            dev_idx = (
                torch.cuda.current_device()
                if torch.device(device).index is None
                else torch.device(device).index
            )
            _, max_optin = _device_props(dev_idx)
            sm86_cap = (not _IS_HIP) and (max_optin < 110000)
            bm, bn, nw, nst, h_cta, bq = _select_tile_config(
                max_bs, h_q, h_kv, head_dim, l_ext, sm86_cap
            )
            self.block_m = bm if block_m is None else block_m
            self.block_n = bn if block_n == DEFAULT_BLOCK_N and head_dim != 256 else block_n
            self.num_warps = nw if block_m is None else num_warps
            self.num_stages = nst if num_stages is None else num_stages
            self.heads_per_cta = (
                _largest_pow2_divisor(self.group, self.block_m)
                if heads_per_cta is None
                else heads_per_cta
            )
            self.block_q = self.block_m // self.heads_per_cta if block_q is None else block_q
        else:
            self.block_m = block_m
            self.block_n = block_n
            self.num_warps = num_warps
            self.num_stages = num_stages
            self.heads_per_cta = heads_per_cta
            self.block_q = block_q

        self.g_tiles = self.group // self.heads_per_cta
        self.num_q_tiles = triton.cdiv(self.l_ext, self.block_q)
        self.block_dmodel = triton.next_power_of_2(self.head_dim)
        self.block_dv = triton.next_power_of_2(self.v_head_dim)
        self.even_d = (self.block_dmodel == self.head_dim) and (
            self.block_dv == self.v_head_dim
        )
        self._alloc(max_bs)

    def _alloc(self, max_bs):
        self.max_bs = max_bs
        if self.n_splits == 1:
            # Direct-out path never reads or writes scratch; allocate minimal 0-size views.
            self.att_out = torch.empty(
                (max_bs, self.h_q, 1, self.l_pad, self.v_head_dim)[:0],
                dtype=torch.float32,
                device=self.device,
            )
            self.att_lse = torch.empty(0, dtype=torch.float32, device=self.device)
            return
        if self.use_shared_pool:
            out_flat, lse_flat = _get_shared_scratch(
                max_bs, self.n_splits, self.h_q, self.l_pad, self.v_head_dim, self.device
            )
            n_out = max_bs * self.h_q * self.n_splits * self.l_pad * self.v_head_dim
            n_lse = max_bs * self.h_q * self.n_splits * self.l_pad
            self.att_out = out_flat[:n_out].view(
                max_bs, self.h_q, self.n_splits, self.l_pad, self.v_head_dim
            )
            self.att_lse = lse_flat[:n_lse].view(
                max_bs, self.h_q, self.n_splits, self.l_pad
            )
        else:
            self.att_out = torch.empty(
                (max_bs, self.h_q, self.n_splits, self.l_pad, self.v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            self.att_lse = torch.empty(
                (max_bs, self.h_q, self.n_splits, self.l_pad),
                dtype=torch.float32,
                device=self.device,
            )

    def grow_buffers(self, max_bs):
        if max_bs > self.max_bs:
            self._alloc(max_bs)

    def _run_prefix_kernel(
        self,
        bs,
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        o_out,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        k_scale,
        v_scale,
        sinks,
    ):
        direct_out = self.n_splits == 1
        use_v_scale = v_scale != 1.0
        # Dummy strides when direct_out=True (att_out/att_lse are never touched).
        if direct_out:
            s_ob = s_oh = s_os = s_ol = 0
            s_lb = s_lh = s_ls = 0
            att_out = o_out
            att_lse = qo_indptr
        else:
            s_ob, s_oh, s_os, s_ol = (
                self.att_out.stride(0),
                self.att_out.stride(1),
                self.att_out.stride(2),
                self.att_out.stride(3),
            )
            s_lb, s_lh, s_ls = (
                self.att_lse.stride(0),
                self.att_lse.stride(1),
                self.att_lse.stride(2),
            )
            att_out = self.att_out
            att_lse = self.att_lse

        grid = (self.num_q_tiles * self.n_splits, self.h_kv * self.g_tiles, bs)
        _verify_prefix_stage1[grid](
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            sm_scale,
            k_scale,
            v_scale,
            qo_indptr,
            kv_indptr,
            kv_indices,
            att_out,
            att_lse,
            o_out,
            sinks,
            q_extend.stride(0),
            q_extend.stride(1),
            k_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(0),
            v_extend.stride(1),
            k_buffer.stride(0),
            k_buffer.stride(1),
            v_buffer.stride(0),
            v_buffer.stride(1),
            s_ob,
            s_oh,
            s_os,
            s_ol,
            s_lb,
            s_lh,
            s_ls,
            o_out.stride(0),
            o_out.stride(1),
            KV_GROUP_NUM=self.group,
            HEADS_PER_CTA=self.heads_per_cta,
            G_TILES=self.g_tiles,
            NUM_Q_TILES=self.num_q_tiles,
            N_SPLITS=self.n_splits,
            BLOCK_Q=self.block_q,
            BLOCK_M=self.block_m,
            BLOCK_N=self.block_n,
            MIN_SPLIT_TOKENS=_MIN_SPLIT_TOKENS,
            HEAD_DIM=self.head_dim,
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DMODEL=self.block_dmodel,
            BLOCK_DV=self.block_dv,
            EVEN_D=self.even_d,
            USE_V_SCALE=use_v_scale,
            DIRECT_OUT=direct_out,
            HAS_SINK=sinks is not None,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            **_AMD_LAUNCH_KWARGS,
        )

    def _run_combine_kernel(self, bs, o_out, qo_indptr, sinks):
        if self.n_splits == 1:
            return
        grid = (bs * self.l_ext, self.h_q)
        _verify_combine_stage2[grid](
            self.att_out,
            self.att_lse,
            o_out,
            sinks,
            qo_indptr,
            self.att_out.stride(0),
            self.att_out.stride(1),
            self.att_out.stride(2),
            self.att_out.stride(3),
            self.att_lse.stride(0),
            self.att_lse.stride(1),
            self.att_lse.stride(2),
            o_out.stride(0),
            o_out.stride(1),
            L_EXT_REAL=self.l_ext,
            N_SPLITS=self.n_splits,
            SPLITS_POW2=triton.next_power_of_2(self.n_splits),
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DV=self.block_dv,
            EVEN_DV=(self.block_dv == self.v_head_dim),
            HAS_SINK=sinks is not None,
            num_warps=2 if self.v_head_dim <= 128 else 4,
            num_stages=1,
        )

    def __call__(
        self,
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        o_out=None,
        k_scale=1.0,
        v_scale=1.0,
        sinks=None,
    ):
        if o_out is None:
            o_out = torch.empty(
                (q_extend.shape[0], self.h_q, self.v_head_dim),
                dtype=q_extend.dtype,
                device=q_extend.device,
            )
        bs = qo_indptr.shape[0] - 1
        # 1. GQA-grouped prefix split-KV + fused causal draft-draft on split 0
        self._run_prefix_kernel(
            bs,
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            o_out,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            k_scale,
            v_scale,
            sinks,
        )
        # 2. Vectorized base-2 LSE merge over active splits (+ optional sink)
        self._run_combine_kernel(bs, o_out, qo_indptr, sinks)
        return o_out


# ---------------------------------------------------------------------------
# Live-server dispatch entry.
# ---------------------------------------------------------------------------
_VK_CACHE = {}


def _get_vk(
    max_bs,
    h_q,
    h_kv,
    head_dim,
    v_head_dim,
    l_ext,
    device,
    n_splits=DEFAULT_N_SPLITS,
    *,
    block_m=None,
    block_n=None,
    num_warps=None,
    num_stages=None,
    heads_per_cta=None,
    block_q=None,
):
    key = (
        h_q,
        h_kv,
        head_dim,
        v_head_dim,
        l_ext,
        str(device),
        n_splits,
        block_m,
        block_n,
        num_warps,
        num_stages,
    )
    vk = _VK_CACHE.get(key)
    if vk is None:
        if block_n is None or num_warps is None:
            bn_def, nw_def = block_config(head_dim)
            block_n = bn_def if block_n is None else block_n
            num_warps = nw_def if num_warps is None else num_warps
        vk = VerifySplitKV(
            max_bs,
            h_q,
            h_kv,
            head_dim,
            v_head_dim,
            l_ext,
            device=device,
            n_splits=n_splits,
            block_n=block_n,
            num_warps=num_warps,
            block_m=block_m,
            num_stages=num_stages,
            heads_per_cta=heads_per_cta,
            block_q=block_q,
            use_shared_pool=True,
        )
        _VK_CACHE[key] = vk
    else:
        vk.grow_buffers(max_bs)
    return vk


def can_handle(
    q_extend,
    k_extend,
    v_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    sliding_window_size=-1,
    sinks=None,
    logit_cap=0.0,
    xai_temperature_len=-1,
):
    """Return True iff the split-KV verify path can serve this exact problem
    with the same result as extend_attention_fwd. Conservative: anything not
    explicitly handled -> False -> caller falls back to the baseline.

    IMPORTANT: ``custom_mask`` is intentionally NOT inspected (its values can't
    be read inside a captured CUDA/HIP graph without a host sync). The kernel
    always computes pure-causal attention, which equals the tree mask ONLY at
    speculative topk == 1. The caller therefore MUST gate enablement on topk == 1
    (TritonAttnBackend does: ``use_verify_splitkv = ... and self.topk == 1``)."""
    # No exotic features (sinks excepted, checked below).
    if sliding_window_size is not None and sliding_window_size > 0:
        return False
    if logit_cap and logit_cap > 0:
        return False
    if xai_temperature_len is not None and xai_temperature_len > 0:
        return False
    if not is_causal:
        return False
    # q layout must be [tokens, H_Q, D]; head dims handled by power-of-2 pad.
    if q_extend.dim() != 3 or k_extend.dim() != 3 or v_extend.dim() != 3:
        return False
    # GQA group must divide evenly.
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    if h_kv == 0 or h_q % h_kv != 0:
        return False
    # One sink logit per local query head.
    if sinks is not None and (sinks.dim() != 1 or sinks.shape[0] != h_q):
        return False
    # head dims must match buffers.
    if k_buffer.shape[1] != h_kv or v_buffer.shape[1] != h_kv:
        return False
    if q_extend.shape[2] != k_extend.shape[2]:
        return False
    if q_extend.shape[2] != k_buffer.shape[2]:
        return False
    if v_extend.shape[2] != v_buffer.shape[2]:
        return False
    # MLA (head_dim != v_head_dim, e.g. DeepSeek 576 vs 512) falls back to
    # extend_attention_fwd.
    if q_extend.shape[2] != v_extend.shape[2]:
        return False
    # Pure static-shape check (graph-capture safe, no .item()/.cpu() sync).
    bs = qo_indptr.shape[0] - 1
    if bs < 1:
        return False
    try:
        mle = int(max_len_extend)
    except (TypeError, ValueError):
        return False
    if mle < 1:
        return False
    if q_extend.shape[0] != bs * mle:
        return False
    return True


def verify_splitkv_fwd(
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
    max_bs=None,
):
    """Drop-in for extend_attention_fwd on the topk=1 causal target-verify
    shape. Returns True if it ran (o_extend written), False if the case is
    unsupported and the caller must fall back to extend_attention_fwd."""
    if not can_handle(
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        is_causal,
        mask_indptr,
        max_len_extend,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
    ):
        return False

    bs = qo_indptr.shape[0] - 1
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    head_dim = q_extend.shape[2]
    v_head_dim = v_extend.shape[2]
    l_ext = int(max_len_extend)

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim**0.5)
    try:
        k_scale = float(k_scale)
    except (TypeError, ValueError):
        k_scale = 1.0
    try:
        v_scale = float(v_scale)
    except (TypeError, ValueError):
        v_scale = 1.0

    dev_idx = (
        torch.cuda.current_device()
        if q_extend.device.index is None
        else q_extend.device.index
    )
    sm_count, max_optin = _device_props(dev_idx)
    sm86_smem_cap = (not _IS_HIP) and (max_optin < 110000)

    bm, bn, nw, nst, h_cta, bq = _select_tile_config(
        bs, h_q, h_kv, head_dim, l_ext, sm86_smem_cap
    )
    g_tiles = (h_q // h_kv) // h_cta
    num_q_tiles = triton.cdiv(l_ext, bq)
    base_ctas = bs * h_kv * g_tiles * num_q_tiles

    avg_seqlen = kv_indices.shape[0] / max(1, bs)
    n_splits = choose_n_splits(avg_seqlen, base_ctas=base_ctas, sm_count=sm_count)

    # For large n_splits (16/32) selected only at small bs, bound scratch bs
    # to the maximum bs that actually routes here so the shared pool stays tiny
    # while remaining pointer-stable across CUDA Graph captures.
    if max_bs is None or max_bs < bs:
        alloc_bs = bs
    elif n_splits >= 32:
        alloc_bs = max(bs, min(max_bs, 4))
    elif n_splits >= 16:
        alloc_bs = max(bs, min(max_bs, 16))
    else:
        alloc_bs = max_bs

    vk = _get_vk(
        alloc_bs,
        h_q,
        h_kv,
        head_dim,
        v_head_dim,
        l_ext,
        q_extend.device,
        n_splits=n_splits,
        block_m=bm,
        block_n=bn,
        num_warps=nw,
        num_stages=nst,
        heads_per_cta=h_cta,
        block_q=bq,
    )
    # Stage 1 addresses Q/K_Extend/V_Extend through their (0, 1) strides and
    # only needs unit last-dim stride, avoiding redundant D2D copies on split QKV.
    q_in = q_extend if q_extend.stride(-1) == 1 else q_extend.contiguous()
    k_in = k_extend if k_extend.stride(-1) == 1 else k_extend.contiguous()
    v_in = v_extend if v_extend.stride(-1) == 1 else v_extend.contiguous()
    vk(
        q_in,
        k_in,
        v_in,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        o_out=o_extend,
        k_scale=k_scale,
        v_scale=v_scale,
        sinks=sinks,
    )

    return True
