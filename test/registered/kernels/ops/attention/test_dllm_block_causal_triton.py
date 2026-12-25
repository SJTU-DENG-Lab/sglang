# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native Block-Causal + GQA-Grouped Triton attention and
Zero-Write Active KV store (Milestone A)."""

from __future__ import annotations

import math
import unittest

import torch

from sglang.srt.dllm.block_causal import block_causal_mask_torch


def _torch_ref_block_causal_extend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    block_size: int,
    *,
    valid_extend_lens: list[int] | None = None,
    page_size: int = 1,
    sm_scale: float | None = None,
) -> torch.Tensor:
    bs = qo_indptr.shape[0] - 1
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    group = num_q_heads // num_kv_heads
    head_dim = q.shape[2]
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(head_dim)
    out = torch.zeros_like(q)

    for b in range(bs):
        qs = int(qo_indptr[b])
        qe = int(qo_indptr[b + 1])
        qlen = qe - qs
        vlen = qlen if valid_extend_lens is None else valid_extend_lens[b]
        ps = int(kv_indptr[b])
        pe = int(kv_indptr[b + 1])
        plen = pe - ps

        if vlen == 0:
            out[qs:qe].zero_()
            continue

        qb = q[qs : qs + vlen].float()  # [vlen, Hq, D]
        kb_ext = k[qs : qs + vlen].float()
        vb_ext = v[qs : qs + vlen].float()

        if plen > 0:
            slots = kv_indices[ps:pe].long()
            kb_pre = k_cache[slots].float()
            vb_pre = v_cache[slots].float()
            kb = torch.cat([kb_pre, kb_ext], dim=0)
            vb = torch.cat([vb_pre, vb_ext], dim=0)
        else:
            kb = kb_ext
            vb = vb_ext

        kb = kb.repeat_interleave(group, dim=1)  # [plen+vlen, Hq, D]
        vb = vb.repeat_interleave(group, dim=1)

        mask = block_causal_mask_torch(
            block_size=block_size,
            prefix_len=plen,
            query_len=vlen,
            device=q.device,
        )  # [vlen, plen+vlen]

        # [Hq, vlen, plen+vlen]
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ob = torch.einsum("hqk,khd->qhd", probs, vb)
        out[qs : qs + vlen] = ob.to(q.dtype)
        if vlen < qlen:
            out[qs + vlen : qe].zero_()
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton tests")
class TestDllmBlockCausalTriton(unittest.TestCase):
    def _run_case(
        self,
        *,
        prefix_lens: list[int],
        extend_lens: list[int],
        valid_extend_lens: list[int] | None,
        block_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        use_gqa_grouped: bool,
    ):
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        torch.manual_seed(42)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        bs = len(prefix_lens)
        total_q = sum(extend_lens)
        total_pre = sum(prefix_lens)

        q = torch.randn((total_q, num_q_heads, head_dim), device=device, dtype=dtype)
        k = torch.randn((total_q, num_kv_heads, head_dim), device=device, dtype=dtype)
        v = torch.randn((total_q, num_kv_heads, head_dim), device=device, dtype=dtype)

        num_slots = max(total_pre + 64, 128)
        if page_size == 1:
            k_buf = torch.randn(
                (num_slots, num_kv_heads, head_dim), device=device, dtype=dtype
            )
            v_buf = torch.randn(
                (num_slots, num_kv_heads, head_dim), device=device, dtype=dtype
            )
            kv_indices = torch.randperm(num_slots, device=device, dtype=torch.int64)[
                :total_pre
            ]
        else:
            num_pages = (num_slots + page_size - 1) // page_size + 4
            k_buf = torch.randn(
                (num_pages * page_size, num_kv_heads, head_dim),
                device=device,
                dtype=dtype,
            )
            v_buf = torch.randn(
                (num_pages * page_size, num_kv_heads, head_dim),
                device=device,
                dtype=dtype,
            )
            perm_pages = torch.randperm(num_pages, device=device, dtype=torch.int64)
            slots = (
                perm_pages[:, None] * page_size
                + torch.arange(page_size, device=device, dtype=torch.int64)[None, :]
            ).reshape(-1)
            kv_indices = slots[:total_pre].contiguous()

        qo_indptr = torch.tensor(
            [0] + list(torch.tensor(extend_lens).cumsum(0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        kv_indptr = torch.tensor(
            [0] + list(torch.tensor(prefix_lens).cumsum(0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        valid_t = (
            torch.tensor(valid_extend_lens, dtype=torch.int32, device=device)
            if valid_extend_lens is not None
            else None
        )

        o = torch.full_like(q, float("nan"))
        extend_attention_fwd(
            q,
            k,
            v,
            o,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            False,
            None,
            max(extend_lens),
            1.0,
            1.0,
            page_size=page_size,
            is_block_causal=True,
            dllm_block_size=block_size,
            valid_extend_lens=valid_t,
            use_gqa_grouped=use_gqa_grouped,
        )

        ref = _torch_ref_block_causal_extend(
            q,
            k,
            v,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            block_size,
            valid_extend_lens=valid_extend_lens,
            page_size=page_size,
        )
        self.assertFalse(torch.isnan(o).any().item(), "NaN found in kernel output")
        diff = (o.float() - ref.float()).abs().max().item()
        self.assertLess(
            diff,
            2e-2,
            f"max_abs_diff={diff} for grouped={use_gqa_grouped}, "
            f"page_size={page_size}, prefix={prefix_lens}, extend={extend_lens}, "
            f"valid={valid_extend_lens}",
        )

    def test_block_causal_standard_and_gqa_grouped(self):
        configs = [
            # SingleBD buf=1 (LLaDA2.0-mini TP=4 shape: 4 Q heads, 1 KV head)
            dict(
                prefix_lens=[128],
                extend_lens=[32],
                valid_extend_lens=None,
                block_size=32,
                num_q_heads=4,
                num_kv_heads=1,
                head_dim=128,
                page_size=1,
            ),
            # Multi-block prefill + paged KV (page_size=32)
            dict(
                prefix_lens=[0, 64, 192],
                extend_lens=[256, 128, 64],
                valid_extend_lens=None,
                block_size=32,
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=128,
                page_size=32,
            ),
            # Block Buffer with trailing DUMMY blocks (including all-DUMMY req)
            dict(
                prefix_lens=[96, 32, 64, 0],
                extend_lens=[128, 128, 128, 128],
                valid_extend_lens=[96, 32, 0, 64],
                block_size=32,
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=128,
                page_size=32,
            ),
            # Clover full-attention shape: GQA=8, head_dim=256
            dict(
                prefix_lens=[64, 128],
                extend_lens=[64, 128],
                valid_extend_lens=[32, 96],
                block_size=32,
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=256,
                page_size=1,
            ),
            # Long-prefix Split-KV GQA-grouped (LLaDA-TP4, page_size=32, DUMMY)
            dict(
                prefix_lens=[2048, 1024],
                extend_lens=[128, 128],
                valid_extend_lens=[96, 32],
                block_size=32,
                num_q_heads=4,
                num_kv_heads=1,
                head_dim=128,
                page_size=32,
            ),
            # Long-prefix Split-KV Clover (D=256, GQA=4, page_size=1)
            dict(
                prefix_lens=[2048],
                extend_lens=[128],
                valid_extend_lens=[64],
                block_size=32,
                num_q_heads=4,
                num_kv_heads=1,
                head_dim=256,
                page_size=1,
            ),
            # Pure Multi-Block Prefill fast path (D=128 & D=256, with & without DUMMY tail)
            dict(
                prefix_lens=[0, 0],
                extend_lens=[512, 320],
                valid_extend_lens=[480, 320],
                block_size=32,
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=128,
                page_size=1,
            ),
            dict(
                prefix_lens=[0],
                extend_lens=[1280],
                valid_extend_lens=None,
                block_size=32,
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=256,
                page_size=1,
            ),
            # Unaligned prefix length (tests interior + tail prefix boundary in Split-KV & GQA)
            dict(
                prefix_lens=[2113, 1597],
                extend_lens=[128, 128],
                valid_extend_lens=[96, 64],
                block_size=32,
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=128,
                page_size=1,
            ),
        ]
        for cfg in configs:
            for grouped in (False, True, None):
                with self.subTest(grouped=grouped, **cfg):
                    self._run_case(use_gqa_grouped=grouped, **cfg)

    def test_splitkv_cuda_graph_capture_and_replay(self):
        """Verify Split-KV with pre-allocated scratch captures cleanly in CUDA Graph."""
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        torch.manual_seed(123)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        bs, P, ext, B = 2, 2048, 128, 32
        hq, hkv, d, page_size = 4, 1, 128, 32
        tot_q = bs * ext
        num_pages = (bs * P) // page_size + 8

        q = torch.randn((tot_q, hq, d), device=device, dtype=dtype)
        k = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        v = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        o = torch.zeros_like(q)
        k_buf = torch.randn((num_pages * page_size, hkv, d), device=device, dtype=dtype)
        v_buf = torch.randn((num_pages * page_size, hkv, d), device=device, dtype=dtype)
        qo_indptr = torch.tensor([0, ext, 2 * ext], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, P, 2 * P], dtype=torch.int32, device=device)
        kv_indices = torch.arange(0, bs * P, dtype=torch.int64, device=device)
        valid_t = torch.tensor([96, 64], dtype=torch.int32, device=device)
        split_o = torch.empty((tot_q, hq, 32, d), dtype=torch.float32, device=device)
        split_lse = torch.empty((tot_q, hq, 32), dtype=torch.float32, device=device)

        def call():
            extend_attention_fwd(
                q, k, v, o, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices,
                None, False, None, ext, 1.0, 1.0,
                page_size=page_size, is_block_causal=True, dllm_block_size=B,
                valid_extend_lens=valid_t, max_prefix_len=P,
                dllm_split_o_buf=split_o, dllm_split_lse_buf=split_lse,
            )

        # Warmup before capture
        call()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            call()
        # Mutate inputs in-place and replay graph
        q.normal_()
        o.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()

        ref = _torch_ref_block_causal_extend(
            q, k, v, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices,
            B, valid_extend_lens=[96, 64], page_size=page_size,
        )
        self.assertFalse(torch.isnan(o).any().item())
        self.assertLess((o.float() - ref.float()).abs().max().item(), 2e-2)

    def test_mixed_causal_prefix_and_block_causal_rows_d256(self):
        """Verify per-row causal_prefix_lens (Clover mixed (k,d) prefill+decode piggyback)."""
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        torch.manual_seed(99)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        B = 32
        # Row 0: pure causal prefill (64 tok, prefix 64)
        # Row 1: pure ACTIVE block-causal preview (32 tok, prefix 96)
        # Row 2: mixed TO_CACHE (32 tok causal) + ACTIVE (32 tok block-causal)
        prefix_lens = [64, 96, 32]
        extend_lens = [64, 32, 64]
        causal_lens = [64, 0, 32]
        hq, hkv, d = 16, 2, 256
        tot_q = sum(extend_lens)
        tot_p = sum(prefix_lens)

        q = torch.randn((tot_q, hq, d), device=device, dtype=dtype)
        k = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        v = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        o = torch.zeros_like(q)
        k_buf = torch.randn((tot_p + 16, hkv, d), device=device, dtype=dtype)
        v_buf = torch.randn((tot_p + 16, hkv, d), device=device, dtype=dtype)
        qo_indptr = torch.tensor([0, 64, 96, 160], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, 64, 160, 192], dtype=torch.int32, device=device)
        kv_indices = torch.arange(0, tot_p, dtype=torch.int64, device=device)
        causal_t = torch.tensor(causal_lens, dtype=torch.int32, device=device)

        extend_attention_fwd(
            q, k, v, o, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices,
            None, False, None, max(extend_lens), 1.0, 1.0,
            page_size=1, is_block_causal=True, dllm_block_size=B,
            causal_prefix_lens=causal_t,
        )

        # Reference per row
        scale = d**-0.5
        kv_group = hq // hkv
        for i, (P, E, C) in enumerate(zip(prefix_lens, extend_lens, causal_lens)):
            qs, qe = int(qo_indptr[i]), int(qo_indptr[i + 1])
            ps, pe = int(kv_indptr[i]), int(kv_indptr[i + 1])
            qi = q[qs:qe].float()
            ki = torch.cat([k_buf[kv_indices[ps:pe]], k[qs:qe]], dim=0).float()
            vi = torch.cat([v_buf[kv_indices[ps:pe]], v[qs:qe]], dim=0).float()
            ki = ki.repeat_interleave(kv_group, dim=1)
            vi = vi.repeat_interleave(kv_group, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qi, ki) * scale
            q_idx = torch.arange(E, device=device)[:, None]
            k_ext = torch.arange(E, device=device)[None, :]
            ext_mask = torch.where(
                q_idx < C, k_ext <= q_idx, (k_ext // B) <= (q_idx // B)
            )
            full_mask = torch.cat(
                [torch.ones((E, P), dtype=torch.bool, device=device), ext_mask], dim=1
            )
            scores = scores.masked_fill(~full_mask[None], float("-inf"))
            ref_i = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vi)
            err = (o[qs:qe].float() - ref_i).abs().max().item()
            self.assertLess(err, 2.5e-2, f"row {i} (P={P}, E={E}, C={C}) err={err}")

    def test_splitkv_4096_cuda_graph_zero_and_long_prefix_d256(self):
        """Verify Split-KV CG captured with max_prefix_len=4096 works at P=0 and P=4096."""
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        torch.manual_seed(321)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        bs, P_max, ext, B = 2, 4096, 32, 32
        hq, hkv, d = 16, 2, 256
        tot_q = bs * ext

        q = torch.randn((tot_q, hq, d), device=device, dtype=dtype)
        k = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        v = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        o = torch.zeros_like(q)
        k_buf = torch.randn((bs * P_max + 32, hkv, d), device=device, dtype=dtype)
        v_buf = torch.randn((bs * P_max + 32, hkv, d), device=device, dtype=dtype)
        qo_indptr = torch.tensor([0, ext, 2 * ext], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, P_max, 2 * P_max], dtype=torch.int32, device=device)
        kv_indices = torch.arange(0, bs * P_max, dtype=torch.int64, device=device)
        split_o = torch.empty((tot_q, hq, 32, d), dtype=torch.float32, device=device)
        split_lse = torch.empty((tot_q, hq, 32), dtype=torch.float32, device=device)

        def call():
            extend_attention_fwd(
                q, k, v, o, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices,
                None, False, None, ext, 1.0, 1.0,
                page_size=1, is_block_causal=True, dllm_block_size=B,
                max_prefix_len=P_max,
                dllm_split_o_buf=split_o, dllm_split_lse_buf=split_lse,
            )

        call()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            call()

        # Replay 1: full 4096-token prefix
        q.normal_()
        o.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_long = _torch_ref_block_causal_extend(
            q, k, v, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices, B, page_size=1
        )
        self.assertFalse(torch.isnan(o).any().item())
        self.assertLess((o.float() - ref_long.float()).abs().max().item(), 2.5e-2)

        # Replay 2: prefix_len = 0 (first block / short prompt < 32!)
        kv_indptr.copy_(torch.tensor([0, 0, 0], dtype=torch.int32, device=device))
        o.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_zero = _torch_ref_block_causal_extend(
            q, k, v, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices, B, page_size=1
        )
        self.assertFalse(torch.isnan(o).any().item())
        self.assertLess((o.float() - ref_zero.float()).abs().max().item(), 2.5e-2)

        # Replay 3: short prefix (P=128 and P=512) -> tests runtime split coalescing onto split 0!
        for p_short in (128, 512):
            kv_indptr.copy_(
                torch.tensor([0, p_short, 2 * p_short], dtype=torch.int32, device=device)
            )
            o.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            ref_short = _torch_ref_block_causal_extend(
                q, k, v, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices, B, page_size=1
            )
            self.assertFalse(torch.isnan(o).any().item())
            self.assertLess(
                (o.float() - ref_short.float()).abs().max().item(),
                2.5e-2,
                f"Split-KV CG short-prefix coalescing failed at P={p_short}",
            )

    def test_v_scale_non_unit_and_l2_swizzle_d256_high_batch(self):
        """Verify postponed USE_V_SCALE scaling and L2-swizzled BM=64 D=256 path."""
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        torch.manual_seed(777)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        bs, P, R, B = 8, 2048, 4, 32
        ext = R * B
        hq, hkv, d = 16, 2, 256
        tot_q = bs * ext
        tot_p = bs * P

        q = torch.randn((tot_q, hq, d), device=device, dtype=dtype)
        k = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        v = torch.randn((tot_q, hkv, d), device=device, dtype=dtype)
        k_buf = torch.randn((tot_p, hkv, d), device=device, dtype=dtype)
        v_buf = torch.randn((tot_p, hkv, d), device=device, dtype=dtype)
        qo_indptr = torch.arange(0, tot_q + 1, ext, dtype=torch.int32, device=device)
        kv_indptr = torch.arange(0, tot_p + 1, P, dtype=torch.int32, device=device)
        kv_indices = torch.arange(tot_p, dtype=torch.int64, device=device)

        v_scale = 0.37
        ref = _torch_ref_block_causal_extend(
            q, k, v, k_buf, v_buf * v_scale, qo_indptr, kv_indptr, kv_indices, B, page_size=1
        )
        for splits in (1, 2):
            o = torch.full_like(q, float("nan"))
            extend_attention_fwd(
                q, k, v, o, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices,
                None, False, None, ext, 1.0, v_scale,
                page_size=1, is_block_causal=True, dllm_block_size=B,
                max_prefix_len=P, dllm_num_kv_splits=splits,
            )
            self.assertFalse(torch.isnan(o).any().item())
            err = (o.float() - ref.float()).abs().max().item()
            self.assertLess(err, 2.5e-2, f"D=256 high-batch splits={splits} v_scale err={err}")

    def test_zero_write_kv_store_skip_neg(self):
        from sglang.kernels.ops.kvcache.dllm_kv_store import store_kv_cache_skip_neg

        torch.manual_seed(7)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        n, h, d = 128, 4, 128

        k = torch.randn((n, h, d), device=device, dtype=dtype)
        v = torch.randn((n, h, d), device=device, dtype=dtype)
        # First 32 tokens TO_CACHE (valid slots), remaining 96 ACTIVE/DUMMY (-1)
        loc = torch.full((n,), -1, dtype=torch.int64, device=device)
        written_slots = torch.arange(64, 96, dtype=torch.int64, device=device)
        loc[:32] = written_slots

        # 3D flat buffer
        k_buf = torch.full((256, h, d), 7.0, device=device, dtype=dtype)
        v_buf = torch.full((256, h, d), -3.0, device=device, dtype=dtype)
        store_kv_cache_skip_neg(k, v, k_buf, v_buf, loc, page_size=1)
        self.assertTrue(torch.equal(k_buf[written_slots], k[:32]))
        self.assertTrue(torch.equal(v_buf[written_slots], v[:32]))
        untouched = torch.ones(256, dtype=torch.bool, device=device)
        untouched[written_slots] = False
        self.assertTrue((k_buf[untouched] == 7.0).all().item())
        self.assertTrue((v_buf[untouched] == -3.0).all().item())

        # 4D page-major NHD buffer (page_size=32)
        k_buf4 = torch.full((8, 32, h, d), 5.0, device=device, dtype=dtype)
        v_buf4 = torch.full((8, 32, h, d), -2.0, device=device, dtype=dtype)
        store_kv_cache_skip_neg(k, v, k_buf4, v_buf4, loc, page_size=32, use_hnd=False)
        self.assertTrue(torch.equal(k_buf4[2], k[:32]))
        self.assertTrue(torch.equal(v_buf4[2], v[:32]))
        self.assertTrue((k_buf4[0] == 5.0).all().item())
        self.assertTrue((k_buf4[3:] == 5.0).all().item())


if __name__ == "__main__":
    unittest.main()
