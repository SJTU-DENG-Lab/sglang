# SPDX-License-Identifier: Apache-2.0
"""Actual CUDA Graph replay of SM80+ Clover Triton preview and verify kernels."""

import pytest
import torch

from sglang.kernels.ops.attention.clover_multiblock_gdn_triton import (
    clover_multiblock_gdn_triton,
)
from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd
from sglang.kernels.ops.mamba.clover_multiblock_conv_triton import (
    clover_multiblock_conv_triton,
)
from sglang.kernels.ops.mamba.clover_verify_conv import clover_parallel_causal_conv
from sglang.srt.models.clover_moe import block_coreset
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_preview_graph_refreshes_history_indices_valid_mask_and_coreset():
    torch.manual_seed(57)
    width = 32
    bs, heads, dim = 3, 2, 128
    raw = torch.randn(bs * width, 3 * heads * dim, device="cuda", dtype=torch.bfloat16)
    conv = torch.randn(5, raw.shape[1], 3, device="cuda", dtype=torch.bfloat16) * 0.1
    state = torch.randn(5, heads, dim, dim, device="cuda") * 0.05
    weights = torch.randn(raw.shape[1], 4, device="cuda", dtype=torch.bfloat16) * 0.1
    right = torch.randn(raw.shape[1], 1, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    slots = torch.tensor([1, 2, -1], device="cuda", dtype=torch.int32)
    valid = torch.ones(bs * width, device="cuda", dtype=torch.bool)
    valid[-width:] = False
    block_to_req = torch.arange(bs, device="cuda", dtype=torch.int32)
    block_prev_blk = torch.full((bs,), -1, device="cuda", dtype=torch.int32)
    cu_blocks = torch.arange(bs + 1, device="cuda", dtype=torch.int32)
    router = torch.randn(bs * width, 256, device="cuda")

    conv_kw = dict(
        clean_conv_states=conv,
        cache_indices=slots,
        conv_weights=weights,
        bias=None,
        activation="silu",
        block_size=width,
        active_valid_mask=valid,
        block_to_req=block_to_req,
        block_prev_blk=block_prev_blk,
        conv_mode="independent_symmetric",
        conv_right_weight=right,
    )
    gdn_kw = dict(
        clean_ssm_states=state,
        cache_indices=slots,
        active_valid_mask=valid,
        block_size=width,
        scale=dim**-0.5,
        softmax_logit_scale=torch.full((heads,), 10.0, device="cuda"),
        softmax_history_bias=torch.full((heads,), 5.0, device="cuda"),
        softmax_history_c=torch.ones(heads, device="cuda"),
        cu_blocks=cu_blocks,
        block_to_req=block_to_req,
    )

    def preview():
        convolved = clover_multiblock_conv_triton(raw, **conv_kw)
        q, k, v = [
            part.reshape(1, bs * width, heads, dim)
            for part in convolved.chunk(3, dim=-1)
        ]
        return (
            convolved,
            clover_multiblock_gdn_triton(q, k, v, **gdn_kw),
            block_coreset(router, width, 8, 0.7),
        )

    before = conv.clone(), state.clone()
    preview()  # compile before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = preview()
    for current, original in zip((conv, state), before):
        torch.testing.assert_close(current, original, atol=0, rtol=0)
    pointers = [value.data_ptr() for value in captured]

    for step, new_slots in enumerate(([2, 1, -1], [4, -1, -1], [3, 4, 1])):
        slots.copy_(torch.tensor(new_slots, device="cuda", dtype=torch.int32))
        valid.copy_((slots >= 0).repeat_interleave(width))
        valid[width - 1] = False  # special tail inside a live row
        raw.normal_()
        router.normal_()
        # Represents a causal commit/radix restoration between previews.
        conv[4].fill_(0.2 + step * 0.1)
        state[4].fill_(0.02 + step * 0.01)
        before = conv.clone(), state.clone()
        graph.replay()
        eager = preview()
        for got, want in zip(captured, eager):
            torch.testing.assert_close(got, want)
        for current, original in zip((conv, state), before):
            torch.testing.assert_close(current, original, atol=0, rtol=0)
        assert pointers == [value.data_ptr() for value in captured]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_verify_conv_and_splitkv_graph_replay():
    """CUDA Graph replay of Clover TARGET_VERIFY conv + Split-KV full attention (D=256)."""
    torch.manual_seed(73)
    bs, width = 2, 32
    conv_dim = 512
    h_q, h_kv, head_dim = 8, 1, 256
    max_prefix = 512
    pool_size = bs * max_prefix + 64

    # Parallel causal verify conv buffers
    x = torch.randn(bs, conv_dim, width, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(4, conv_dim, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    conv_w = torch.randn(conv_dim, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    backing = torch.full((4, conv_dim, width + 2), 0.0, device="cuda", dtype=torch.bfloat16)
    windows = backing.as_strided(
        (4, width, conv_dim, 3), (conv_dim * (width + 2), 1, width + 2, 1)
    )
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    cp_slots = torch.tensor([0, 3], device="cuda", dtype=torch.int32)

    # Split-KV verify attention buffers (Clover D=256, topk=1 causal)
    q_ext = torch.randn(bs * width, h_q, head_dim, device="cuda", dtype=torch.bfloat16)
    k_ext = torch.randn(bs * width, h_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    v_ext = torch.randn(bs * width, h_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    o_ext = torch.empty_like(q_ext)
    k_buf = torch.randn(pool_size, h_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn(pool_size, h_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    qo_indptr = torch.arange(bs + 1, device="cuda", dtype=torch.int32) * width
    kv_indptr = torch.tensor([0, 128, 320], device="cuda", dtype=torch.int32)
    kv_indices = torch.arange(bs * max_prefix, device="cuda", dtype=torch.int32)

    def run_verify(out_attn):
        conv_out = clover_parallel_causal_conv(
            x,
            conv_state,
            conv_w,
            activation="silu",
            conv_state_indices=slots,
            intermediate_conv_window=windows,
            intermediate_state_indices=cp_slots,
        )
        ok = verify_splitkv_fwd(
            q_ext,
            k_ext,
            v_ext,
            out_attn,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask=None,
            is_causal=True,
            mask_indptr=None,
            max_len_extend=width,
            k_scale=1.0,
            v_scale=1.0,
            sm_scale=head_dim**-0.5,
            max_bs=bs,
        )
        assert ok, "verify_splitkv_fwd unexpectedly fell back on Clover D=256 verify shape"
        return conv_out

    # Warmup / compile before capture
    run_verify(o_ext)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_conv = run_verify(o_ext)
    conv_ptr, attn_ptr = captured_conv.data_ptr(), o_ext.data_ptr()

    for step, (new_slots, new_cp, p0, p1) in enumerate(
        (
            ([2, 0], [3, 1], 64, 256),
            ([3, 1], [2, 0], 256, 512),
            ([0, 3], [1, 2], 192, 96),
        )
    ):
        slots.copy_(torch.tensor(new_slots, device="cuda", dtype=torch.int32))
        cp_slots.copy_(torch.tensor(new_cp, device="cuda", dtype=torch.int32))
        kv_indptr.copy_(torch.tensor([0, p0, p0 + p1], device="cuda", dtype=torch.int32))
        kv_indices[: p0 + p1].copy_(
            torch.arange(step * 17, step * 17 + p0 + p1, device="cuda", dtype=torch.int32)
            % pool_size
        )
        x.normal_()
        q_ext.normal_()
        k_ext.normal_()
        v_ext.normal_()
        before_state = conv_state.clone()
        backing.zero_()
        graph.replay()
        got_conv = captured_conv.clone()
        got_backing = backing.clone()
        got_attn = o_ext.clone()

        backing.zero_()
        eager_attn = torch.empty_like(o_ext)
        eager_conv = run_verify(eager_attn)

        torch.testing.assert_close(got_conv, eager_conv, rtol=0, atol=0)
        torch.testing.assert_close(got_backing, backing, rtol=0, atol=0)
        torch.testing.assert_close(got_attn, eager_attn, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(conv_state, before_state, rtol=0, atol=0)
        assert captured_conv.data_ptr() == conv_ptr
        assert o_ext.data_ptr() == attn_ptr


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
