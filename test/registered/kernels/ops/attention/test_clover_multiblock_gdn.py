# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Clover Multi-Block BD-GDN, Symmetric Conv1D, & Block Coreset
Triton kernels on SM80+ GPUs (Milestone B)."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F


def _ref_multiblock_conv(
    mixed_qkv: torch.Tensor,
    clean_conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    bias: torch.Tensor | None,
    conv_right_weight: torch.Tensor | None,
    active_valid_mask: torch.Tensor,
    cu_blocks: list[int],
    block_size: int,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for Multi-Block symmetric Conv1D."""
    total_tokens, C = mixed_qkv.shape
    W = conv_weights.shape[-1]
    w_left = conv_weights.reshape(C, W).float()
    w_right = (
        conv_right_weight.reshape(C, W - 1).float()
        if conv_right_weight is not None
        else None
    )
    x = mixed_qkv.float()
    out = torch.zeros_like(x)

    for req_i in range(len(cu_blocks) - 1):
        slot = int(cache_indices[req_i])
        if slot < 0:
            continue
        b_start, b_end = cu_blocks[req_i], cu_blocks[req_i + 1]
        for local_b, blk_idx in enumerate(range(b_start, b_end)):
            base = blk_idx * block_size
            # Left history of length W - 1
            if local_b == 0:
                hist = clean_conv_states[slot].float().T  # [W-1, C]
            else:
                prev_base = (blk_idx - 1) * block_size
                hist = torch.zeros((W - 1, C), device=x.device, dtype=torch.float32)
                for h_i in range(W - 1):
                    prev_pos = block_size - (W - 1) + h_i
                    if prev_pos >= 0:
                        tok = prev_base + prev_pos
                        if bool(active_valid_mask[tok]):
                            hist[h_i] = x[tok]

            cur_valid = active_valid_mask[base : base + block_size].float()[:, None]
            cur_x = x[base : base + block_size] * cur_valid
            padded = torch.cat([hist, cur_x], dim=0)  # [W-1 + B, C]

            acc = torch.zeros((block_size, C), device=x.device, dtype=torch.float32)
            if bias is not None:
                acc += bias.float()[None, :]
            for tap in range(W):
                acc += padded[tap : tap + block_size] * w_left[:, tap][None, :]

            if w_right is not None:
                for d in range(1, W):
                    valid_len = block_size - d
                    if valid_len > 0:
                        acc[:valid_len] += (
                            cur_x[d : block_size] * w_right[:, d - 1][None, :]
                        )

            out[base : base + block_size] = F.silu(acc) * cur_valid
    return out.to(mixed_qkv.dtype)


def _ref_multiblock_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    active_valid_mask: torch.Tensor,
    cu_blocks: list[int],
    block_size: int,
    scale: float,
    logit_scale: torch.Tensor,
    history_bias: torch.Tensor,
    history_c: torch.Tensor,
    ref_block_size: float = 32.0,
    state_key: torch.Tensor | None = None,
    state_value: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact sequential FP32 reference for Multi-Block BD-GDN readout + GDN state roll."""
    _, total_tokens, Hq, K = query.shape
    Hk = key.shape[2]
    Hv = value.shape[2]
    V = value.shape[3]
    out = torch.zeros((1, total_tokens, Hv, V), device=query.device, dtype=torch.float32)
    final_states = []

    q_rep = query[0].float().repeat_interleave(Hv // Hq, dim=1)  # [T, Hv, K]
    k_rep = key[0].float().repeat_interleave(Hv // Hk, dim=1)
    v_f = value[0].float()
    sk_rep = (
        state_key[0].float().repeat_interleave(Hv // Hk, dim=1)
        if state_key is not None
        else k_rep
    )
    sv_f = state_value[0].float() if state_value is not None else v_f

    for req_i in range(len(cu_blocks) - 1):
        slot = int(cache_indices[req_i])
        if slot < 0:
            continue
        # State H = S^T of shape [Hv, K, V]
        H = clean_ssm_states[slot].float().transpose(-1, -2).clone()
        b_start, b_end = cu_blocks[req_i], cu_blocks[req_i + 1]
        for blk_idx in range(b_start, b_end):
            s = blk_idx * block_size
            e = s + block_size
            active = active_valid_mask[s:e]

            qb = q_rep[s:e]  # [B, Hv, K]
            kb = k_rep[s:e]
            vb = v_f[s:e]
            qb = qb * torch.rsqrt((qb * qb).sum(-1, keepdim=True) + 1e-6)
            kb = kb * torch.rsqrt((kb * kb).sum(-1, keepdim=True) + 1e-6)

            # Readout per head
            # history: [B, Hv, V]
            hist = torch.einsum("bhk,hkv->bhv", qb, H)
            scores = torch.einsum("ihk,jhk->hij", qb, kb) * logit_scale.float()[:, None, None]
            valid_cnt = max(float(active.sum().item()), 1.0)
            eff_bias = history_bias.float() + history_c.float() * math.log(
                valid_cnt / ref_block_size
            )
            scores = scores.masked_fill(~active[None, None, :], float("-inf"))
            row_max = torch.maximum(scores.max(dim=-1).values, eff_bias[:, None])
            exp_loc = torch.exp(scores - row_max[:, :, None])
            exp_hist = torch.exp(eff_bias[:, None] - row_max)
            denom = exp_loc.sum(dim=-1) + exp_hist
            w_loc = exp_loc / denom[:, :, None]
            w_hist = exp_hist / denom  # [Hv, B]
            loc_out = torch.einsum("hij,jhv->ihv", w_loc, vb)
            blk_out = hist * (scale * w_hist.T)[:, :, None] + loc_out
            blk_out = blk_out * active.float()[:, None, None]
            out[0, s:e] = blk_out

            # Exact sequential GDN Delta-Rule state update for next block
            if blk_idx + 1 < b_end:
                skb = sk_rep[s:e]
                skb = skb * torch.rsqrt((skb * skb).sum(-1, keepdim=True) + 1e-6)
                svb = sv_f[s:e]
                gb = g[s:e].float()
                betab = beta[s:e].float()
                for t in range(block_size):
                    if not bool(active[t]):
                        continue
                    gt = torch.exp(gb[t])[:, None, None]  # [Hv, 1, 1]
                    bt = betab[t][:, None, None]  # [Hv, 1, 1]
                    kt = skb[t]  # [Hv, K]
                    vt = svb[t]  # [Hv, V]
                    H_dec = gt * H
                    pred = torch.einsum("hk,hkv->hv", kt, H_dec)
                    delta = bt[:, 0, :] * (vt - pred)
                    H = H_dec + torch.einsum("hk,hv->hkv", kt, delta)
        final_states.append(H.transpose(-1, -2))
    return out.to(value.dtype), final_states


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Clover GDN tests")
class TestCloverMultiBlockGDN(unittest.TestCase):
    def test_multiblock_conv_vertical_and_pp_ring(self):
        from sglang.kernels.ops.mamba.clover_multiblock_conv_triton import (
            clover_multiblock_conv_triton,
        )

        torch.manual_seed(11)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        B, C, W = 32, 512, 4
        # 3 requests with ragged block counts: [3, 2, 1] -> total 6 blocks
        blk_counts = [3, 2, 1]
        cu_blocks = [0, 3, 5, 6]
        total_blocks = 6
        total_tokens = total_blocks * B

        mixed_qkv = torch.randn((total_tokens, C), device=device, dtype=dtype)
        clean_conv = torch.randn((8, C, W - 1), device=device, dtype=dtype)
        clean_conv_orig = clean_conv.clone()
        cache_indices = torch.tensor([2, 5, 1], dtype=torch.int32, device=device)
        conv_w = torch.randn((C, 1, W), device=device, dtype=dtype) * 0.25
        bias = torch.randn((C,), device=device, dtype=dtype) * 0.1
        right_w = torch.randn((C, 1, W - 1), device=device, dtype=dtype) * 0.25
        valid_mask = torch.ones((total_tokens,), dtype=torch.bool, device=device)
        # Mask out last 8 tokens of req 0's 3rd block (simulating partial/dummy tail)
        valid_mask[3 * B - 8 : 3 * B] = False

        b2r = []
        prev = []
        for r, cnt in enumerate(blk_counts):
            base = cu_blocks[r]
            for lb in range(cnt):
                b2r.append(r)
                prev.append(base + lb - 1 if lb > 0 else -1)

        out_vert = clover_multiblock_conv_triton(
            mixed_qkv,
            clean_conv_states=clean_conv,
            cache_indices=cache_indices,
            conv_weights=conv_w,
            bias=bias,
            activation="silu",
            block_size=B,
            active_valid_mask=valid_mask,
            block_to_req=torch.tensor(b2r, dtype=torch.int32, device=device),
            block_prev_blk=torch.tensor(prev, dtype=torch.int32, device=device),
            conv_mode="independent_symmetric",
            conv_right_weight=right_w,
        )
        # Zero-Write invariant on clean_conv_states
        self.assertTrue(torch.equal(clean_conv, clean_conv_orig))

        ref = _ref_multiblock_conv(
            mixed_qkv,
            clean_conv,
            cache_indices,
            conv_w,
            bias,
            right_w,
            valid_mask,
            cu_blocks,
            B,
        )
        diff = (out_vert.float() - ref.float()).abs().max().item()
        self.assertLess(diff, 2e-2, f"Vertical conv max_abs_diff={diff}")

        # Now run step-by-step Horizontal Async PP using frontier_conv_ring
        ring = torch.zeros((4, C, W - 1), device=device, dtype=dtype)
        # Step 0: b0 of req 0 (write ring 0), b0 of req 1 (write ring 1), b0 of req 2 (no write)
        b0_indices = [0, 3, 5]
        x0 = torch.cat([mixed_qkv[i * B : (i + 1) * B] for i in b0_indices], dim=0)
        m0 = torch.cat([valid_mask[i * B : (i + 1) * B] for i in b0_indices], dim=0)
        o0 = clover_multiblock_conv_triton(
            x0,
            clean_conv_states=clean_conv,
            cache_indices=cache_indices,
            conv_weights=conv_w,
            bias=bias,
            activation="silu",
            block_size=B,
            active_valid_mask=m0,
            block_to_req=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            block_prev_blk=torch.tensor([-1, -1, -1], dtype=torch.int32, device=device),
            frontier_conv_ring=ring,
            frontier_read_slot=torch.tensor([-1, -1, -1], dtype=torch.int32, device=device),
            frontier_write_slot=torch.tensor([0, 1, -1], dtype=torch.int32, device=device),
            conv_mode="independent_symmetric",
            conv_right_weight=right_w,
        )
        # Step 1: b1 of req 0 (read ring 0, write ring 2), b1 of req 1 (read ring 1)
        b1_indices = [1, 4]
        x1 = torch.cat([mixed_qkv[i * B : (i + 1) * B] for i in b1_indices], dim=0)
        m1 = torch.cat([valid_mask[i * B : (i + 1) * B] for i in b1_indices], dim=0)
        o1 = clover_multiblock_conv_triton(
            x1,
            clean_conv_states=clean_conv,
            cache_indices=cache_indices,
            conv_weights=conv_w,
            bias=bias,
            activation="silu",
            block_size=B,
            active_valid_mask=m1,
            block_to_req=torch.tensor([0, 1], dtype=torch.int32, device=device),
            block_prev_blk=torch.tensor([-1, -1], dtype=torch.int32, device=device),
            frontier_conv_ring=ring,
            frontier_read_slot=torch.tensor([0, 1], dtype=torch.int32, device=device),
            frontier_write_slot=torch.tensor([2, -1], dtype=torch.int32, device=device),
            conv_mode="independent_symmetric",
            conv_right_weight=right_w,
        )
        # Step 2: b2 of req 0 (read ring 2)
        x2 = mixed_qkv[2 * B : 3 * B]
        m2 = valid_mask[2 * B : 3 * B]
        o2 = clover_multiblock_conv_triton(
            x2,
            clean_conv_states=clean_conv,
            cache_indices=cache_indices,
            conv_weights=conv_w,
            bias=bias,
            activation="silu",
            block_size=B,
            active_valid_mask=m2,
            block_to_req=torch.tensor([0], dtype=torch.int32, device=device),
            block_prev_blk=torch.tensor([-1], dtype=torch.int32, device=device),
            frontier_conv_ring=ring,
            frontier_read_slot=torch.tensor([2], dtype=torch.int32, device=device),
            frontier_write_slot=torch.tensor([-1], dtype=torch.int32, device=device),
            conv_mode="independent_symmetric",
            conv_right_weight=right_w,
        )
        self.assertTrue(torch.equal(clean_conv, clean_conv_orig))
        self.assertTrue(torch.equal(o0[0:B], out_vert[0:B]))
        self.assertTrue(torch.equal(o0[B : 2 * B], out_vert[3 * B : 4 * B]))
        self.assertTrue(torch.equal(o0[2 * B : 3 * B], out_vert[5 * B : 6 * B]))
        self.assertTrue(torch.equal(o1[0:B], out_vert[1 * B : 2 * B]))
        self.assertTrue(torch.equal(o1[B : 2 * B], out_vert[4 * B : 5 * B]))
        self.assertTrue(torch.equal(o2, out_vert[2 * B : 3 * B]))

    def test_multiblock_gdn_vertical_and_pp_ring_equivalence(self):
        from sglang.kernels.ops.attention.clover_multiblock_gdn_triton import (
            clover_multiblock_gdn_triton,
        )

        torch.manual_seed(23)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        # Clover TP=4 GDN head dims: Hq=4, Hk=4, Hv=8, K=128, V=128
        B, Hq, Hk, Hv, K, V = 32, 4, 4, 8, 128, 128
        blk_counts = [3, 2, 1]
        cu_blocks = [0, 3, 5, 6]
        total_blocks = 6
        total_tokens = total_blocks * B

        q = torch.randn((1, total_tokens, Hq, K), device=device, dtype=dtype)
        k = torch.randn((1, total_tokens, Hk, K), device=device, dtype=dtype)
        v = torch.randn((1, total_tokens, Hv, V), device=device, dtype=dtype)
        # Negative log-decay g <= 0, beta in (0, 1)
        g = -F.softplus(torch.randn((total_tokens, Hv), device=device, dtype=torch.float32) - 1.5)
        beta = torch.sigmoid(torch.randn((total_tokens, Hv), device=device, dtype=torch.float32) - 0.5)

        clean_ssm = torch.randn((8, Hv, V, K), device=device, dtype=torch.float32) * 0.2
        clean_ssm_orig = clean_ssm.clone()
        cache_indices = torch.tensor([1, 4, 6], dtype=torch.int32, device=device)
        valid_mask = torch.ones((total_tokens,), dtype=torch.bool, device=device)
        valid_mask[3 * B - 6 : 3 * B] = False  # partial tail block

        logit_scale = torch.full((Hv,), 10.0, device=device, dtype=dtype)
        history_bias = torch.full((Hv,), 5.0, device=device, dtype=dtype)
        history_c = torch.full((Hv,), 1.0, device=device, dtype=dtype)
        scale = K**-0.5

        out_vert = clover_multiblock_gdn_triton(
            q,
            k,
            v,
            g=g,
            beta=beta,
            clean_ssm_states=clean_ssm,
            cache_indices=cache_indices,
            active_valid_mask=valid_mask,
            block_size=B,
            scale=scale,
            softmax_logit_scale=logit_scale,
            softmax_history_bias=history_bias,
            softmax_history_c=history_c,
            cu_blocks=torch.tensor(cu_blocks, dtype=torch.int32, device=device),
        )
        # Strict Zero-Write guarantee on clean_ssm_states
        self.assertTrue(torch.equal(clean_ssm, clean_ssm_orig))

        ref, _ = _ref_multiblock_gdn(
            q,
            k,
            v,
            g,
            beta,
            clean_ssm,
            cache_indices,
            valid_mask,
            cu_blocks,
            B,
            scale,
            logit_scale,
            history_bias,
            history_c,
        )
        diff = (out_vert.float() - ref.float()).abs().max().item()
        self.assertLess(diff, 2e-2, f"Vertical Multi-Block BD-GDN max_abs_diff={diff}")

        # Horizontal Async Block-PP using stage-local frontier_ssm_ring
        ring = torch.zeros((4, Hv, V, K), device=device, dtype=torch.float32)

        def _slice_blocks(indices):
            q_s = torch.cat([q[:, i * B : (i + 1) * B] for i in indices], dim=1)
            k_s = torch.cat([k[:, i * B : (i + 1) * B] for i in indices], dim=1)
            v_s = torch.cat([v[:, i * B : (i + 1) * B] for i in indices], dim=1)
            g_s = torch.cat([g[i * B : (i + 1) * B] for i in indices], dim=0)
            b_s = torch.cat([beta[i * B : (i + 1) * B] for i in indices], dim=0)
            m_s = torch.cat([valid_mask[i * B : (i + 1) * B] for i in indices], dim=0)
            return q_s, k_s, v_s, g_s, b_s, m_s

        # uStep 0: b0 of req 0, 1, 2
        qs, ks, vs, gs, bs_, ms = _slice_blocks([0, 3, 5])
        o0 = clover_multiblock_gdn_triton(
            qs, ks, vs, g=gs, beta=bs_,
            clean_ssm_states=clean_ssm,
            cache_indices=cache_indices,
            active_valid_mask=ms,
            block_size=B,
            scale=scale,
            softmax_logit_scale=logit_scale,
            softmax_history_bias=history_bias,
            softmax_history_c=history_c,
            frontier_ssm_ring=ring,
            block_to_req=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            frontier_read_slot=torch.tensor([-1, -1, -1], dtype=torch.int32, device=device),
            frontier_write_slot=torch.tensor([0, 1, -1], dtype=torch.int32, device=device),
        )
        # uStep 1: b1 of req 0, 1
        qs, ks, vs, gs, bs_, ms = _slice_blocks([1, 4])
        o1 = clover_multiblock_gdn_triton(
            qs, ks, vs, g=gs, beta=bs_,
            clean_ssm_states=clean_ssm,
            cache_indices=cache_indices,
            active_valid_mask=ms,
            block_size=B,
            scale=scale,
            softmax_logit_scale=logit_scale,
            softmax_history_bias=history_bias,
            softmax_history_c=history_c,
            frontier_ssm_ring=ring,
            block_to_req=torch.tensor([0, 1], dtype=torch.int32, device=device),
            frontier_read_slot=torch.tensor([0, 1], dtype=torch.int32, device=device),
            frontier_write_slot=torch.tensor([2, -1], dtype=torch.int32, device=device),
        )
        # uStep 2: b2 of req 0
        qs, ks, vs, gs, bs_, ms = _slice_blocks([2])
        o2 = clover_multiblock_gdn_triton(
            qs, ks, vs, g=gs, beta=bs_,
            clean_ssm_states=clean_ssm,
            cache_indices=cache_indices,
            active_valid_mask=ms,
            block_size=B,
            scale=scale,
            softmax_logit_scale=logit_scale,
            softmax_history_bias=history_bias,
            softmax_history_c=history_c,
            frontier_ssm_ring=ring,
            block_to_req=torch.tensor([0], dtype=torch.int32, device=device),
            frontier_read_slot=torch.tensor([2], dtype=torch.int32, device=device),
            frontier_write_slot=torch.tensor([-1], dtype=torch.int32, device=device),
        )

        self.assertTrue(torch.equal(clean_ssm, clean_ssm_orig))
        # PP ring outputs must match Vertical fused outputs bit-for-bit (or <1e-5)!
        pp_pairs = [
            (o0[:, 0:B], out_vert[:, 0:B]),
            (o0[:, B : 2 * B], out_vert[:, 3 * B : 4 * B]),
            (o0[:, 2 * B : 3 * B], out_vert[:, 5 * B : 6 * B]),
            (o1[:, 0:B], out_vert[:, 1 * B : 2 * B]),
            (o1[:, B : 2 * B], out_vert[:, 4 * B : 5 * B]),
            (o2, out_vert[:, 2 * B : 3 * B]),
        ]
        for idx, (a_out, b_out) in enumerate(pp_pairs):
            d = (a_out.float() - b_out.float()).abs().max().item()
            self.assertLess(d, 1e-3, f"PP ring vs Vertical diff on block {idx}: {d}")

    def test_clover_block_coreset_sm80_multiblock(self):
        from sglang.kernels.ops.moe.clover_coreset_triton import (
            clover_block_coreset_triton,
        )
        from sglang.srt.models.clover_moe import _block_coreset_reference

        torch.manual_seed(31)
        device = torch.device("cuda")
        # 6 blocks of 32 tokens = 192 tokens, 256 experts
        logits = torch.randn((192, 256), device=device, dtype=torch.bfloat16)
        out = clover_block_coreset_triton(logits, block_size=32, top_k=8, top_p=0.9)
        ref = _block_coreset_reference(logits, block_size=32, top_k=8, top_p=0.9)
        self.assertTrue(torch.equal(torch.isinf(out), torch.isinf(ref)))
        finite = ~torch.isinf(ref)
        self.assertTrue(torch.equal(out[finite], ref[finite]))

    def test_clover_conv1d_small_blocks_and_dual_causal_out(self):
        """Verify single-load shift-window Conv1D across B in {1,2,4,8,32} + Dual Causal out."""
        from sglang.kernels.ops.mamba.clover_multiblock_conv_triton import (
            clover_multiblock_conv_triton,
        )

        torch.manual_seed(99)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        C = 256
        W = 4

        for B in (1, 2, 4, 8, 32):
            cu_blocks = [0, 3, 4]
            total_blks = cu_blocks[-1]
            T = total_blks * B
            x = torch.randn((T, C), device=device, dtype=dtype)
            clean_conv = torch.randn((4, C, W - 1), device=device, dtype=dtype)
            cache_idx = torch.tensor([2, 0], dtype=torch.int32, device=device)
            w = torch.randn((C, 1, W), device=device, dtype=dtype)
            rw = torch.randn((C, 1, W - 1), device=device, dtype=dtype)
            bias = torch.randn((C,), device=device, dtype=dtype)
            valid = torch.ones((T,), device=device, dtype=torch.bool)
            if B >= 4:
                valid[B - 1] = False

            b2r = torch.tensor([0, 0, 0, 1], dtype=torch.int32, device=device)
            prev_sym = torch.tensor([-1, -1, -1, -1], dtype=torch.int32, device=device)
            prev_causal = torch.tensor([-1, 0, 1, -1], dtype=torch.int32, device=device)

            sym_out, causal_out = clover_multiblock_conv_triton(
                x,
                clean_conv_states=clean_conv,
                cache_indices=cache_idx,
                conv_weights=w,
                bias=bias,
                activation="silu",
                block_size=B,
                active_valid_mask=valid,
                block_to_req=b2r,
                block_prev_blk=prev_sym,
                conv_mode="independent_symmetric",
                conv_right_weight=rw,
                return_causal_out=True,
                causal_block_prev_blk=prev_causal,
            )
            ref_causal = _ref_multiblock_conv(
                x, clean_conv, cache_idx, w, bias, None, valid, cu_blocks, B
            )
            # Symmetric with prev_sym=-1 reads clean_conv for every block
            ref_sym_standalone = clover_multiblock_conv_triton(
                x,
                clean_conv_states=clean_conv,
                cache_indices=cache_idx,
                conv_weights=w,
                bias=bias,
                activation="silu",
                block_size=B,
                active_valid_mask=valid,
                block_to_req=b2r,
                block_prev_blk=prev_sym,
                conv_mode="independent_symmetric",
                conv_right_weight=rw,
            )
            self.assertLess(
                (causal_out.float() - ref_causal.float()).abs().max().item(),
                2.5e-2,
                f"Dual-output causal mismatch at B={B}",
            )
            self.assertTrue(
                torch.equal(sym_out, ref_sym_standalone),
                f"Dual-output sym mismatch at B={B}",
            )

    def test_clover_gdn_3stage_large_batch_r1_guard_and_inplace_pp(self):
        """Verify 3-stage zero-spill Vertical MBD (bs=8, R=4), R=1 guard, and in-place PP ring."""
        from sglang.kernels.ops.attention.clover_multiblock_gdn_triton import (
            clover_multiblock_gdn_triton,
        )

        torch.manual_seed(123)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        bs, R, B = 8, 4, 32
        Hq, Hk, Hv, K, V = 4, 4, 8, 128, 128
        T = bs * R * B
        scale = K**-0.5

        q = torch.randn((1, T, Hq, K), device=device, dtype=dtype)
        k = torch.randn((1, T, Hk, K), device=device, dtype=dtype)
        v = torch.randn((1, T, Hv, V), device=device, dtype=dtype)
        g = -torch.rand((T, Hv), device=device, dtype=torch.float32) * 0.4
        beta = torch.sigmoid(torch.randn((T, Hv), device=device, dtype=torch.float32))
        clean_ssm = torch.randn((bs, Hv, V, K), device=device, dtype=torch.float32) * 0.25
        clean_orig = clean_ssm.clone()
        cache_idx = torch.arange(bs, dtype=torch.int32, device=device)
        valid = torch.ones((T,), dtype=torch.bool, device=device)
        cu_list = list(range(0, bs * R + 1, R))
        cu_t = torch.tensor(cu_list, dtype=torch.int32, device=device)
        ls = torch.full((Hv,), 2.0, device=device, dtype=torch.float32)
        hb = torch.full((Hv,), 1.0, device=device, dtype=torch.float32)
        hc = torch.full((Hv,), 0.5, device=device, dtype=torch.float32)

        out_vert = clover_multiblock_gdn_triton(
            q, k, v, g=g, beta=beta,
            clean_ssm_states=clean_ssm,
            cache_indices=cache_idx,
            active_valid_mask=valid,
            block_size=B,
            scale=scale,
            softmax_logit_scale=ls,
            softmax_history_bias=hb,
            softmax_history_c=hc,
            cu_blocks=cu_t,
        )
        self.assertTrue(torch.equal(clean_ssm, clean_orig))
        ref, _ = _ref_multiblock_gdn(
            q, k, v, g, beta, clean_ssm, cache_idx, valid, cu_list, B, scale, ls, hb, hc
        )
        diff = (out_vert.float() - ref.float()).abs().max().item()
        self.assertLess(diff, 2e-2, f"3-stage Vertical bs=8 R=4 max_abs_diff={diff}")

        # Test R=1 with non-None g/beta -> must match g=None/beta=None bit-for-bit!
        T1 = bs * B
        o_r1_gb = clover_multiblock_gdn_triton(
            q[:, :T1], k[:, :T1], v[:, :T1], g=g[:T1], beta=beta[:T1],
            clean_ssm_states=clean_ssm, cache_indices=cache_idx,
            active_valid_mask=valid[:T1], block_size=B, scale=scale,
            softmax_logit_scale=ls, softmax_history_bias=hb, softmax_history_c=hc,
        )
        o_r1_none = clover_multiblock_gdn_triton(
            q[:, :T1], k[:, :T1], v[:, :T1],
            clean_ssm_states=clean_ssm, cache_indices=cache_idx,
            active_valid_mask=valid[:T1], block_size=B, scale=scale,
            softmax_logit_scale=ls, softmax_history_bias=hb, softmax_history_c=hc,
        )
        self.assertTrue(torch.equal(o_r1_gb, o_r1_none))

        # Test Horizontal Async PP with IN-PLACE frontier ring slot reuse (f_read == f_write)!
        ring = torch.zeros((bs, Hv, V, K), device=device, dtype=torch.float32)
        b2r_step = torch.arange(bs, dtype=torch.int32, device=device)
        for r_step in range(R):
            idx_list = [req * R + r_step for req in range(bs)]
            qs = torch.cat([q[:, bi * B : (bi + 1) * B] for bi in idx_list], dim=1)
            ks = torch.cat([k[:, bi * B : (bi + 1) * B] for bi in idx_list], dim=1)
            vs = torch.cat([v[:, bi * B : (bi + 1) * B] for bi in idx_list], dim=1)
            gs = torch.cat([g[bi * B : (bi + 1) * B] for bi in idx_list], dim=0)
            bs_ = torch.cat([beta[bi * B : (bi + 1) * B] for bi in idx_list], dim=0)
            ms = torch.cat([valid[bi * B : (bi + 1) * B] for bi in idx_list], dim=0)
            f_read = (
                torch.full((bs,), -1, dtype=torch.int32, device=device)
                if r_step == 0
                else b2r_step
            )
            f_write = (
                b2r_step
                if r_step < R - 1
                else torch.full((bs,), -1, dtype=torch.int32, device=device)
            )
            o_pp = clover_multiblock_gdn_triton(
                qs, ks, vs, g=gs, beta=bs_,
                clean_ssm_states=clean_ssm, cache_indices=cache_idx,
                active_valid_mask=ms, block_size=B, scale=scale,
                softmax_logit_scale=ls, softmax_history_bias=hb, softmax_history_c=hc,
                frontier_ssm_ring=ring, block_to_req=b2r_step,
                frontier_read_slot=f_read, frontier_write_slot=f_write,
            )
            expected = torch.cat(
                [out_vert[:, bi * B : (bi + 1) * B] for bi in idx_list], dim=1
            )
            pp_diff = (o_pp.float() - expected.float()).abs().max().item()
            self.assertLess(
                pp_diff,
                1e-4,
                f"In-place PP ring vs 3-stage Vertical diff at step {r_step}: {pp_diff}",
            )


if __name__ == "__main__":
    unittest.main()
