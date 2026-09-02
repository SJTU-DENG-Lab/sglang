# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
import torch.nn as nn
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention,
)

# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs"
)
import torch.distributed as dist
from sglang.multimodal_gen.configs.models.dits import WanVideoConfig
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_sp_world_size,
    get_tp_rank,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.layers.elementwise import MulAdd
from sglang.multimodal_gen.runtime.layers.kvcache.causal_attention_cache import (
    CausalSelfAttentionKVCache,
    CrossAttentionKVCache,
)
from sglang.multimodal_gen.runtime.layers.layernorm import (
    FP32LayerNorm,
    LayerNormScaleShift,
    RMSNorm,
    ScaleResidualLayerNormScaleShift,
    tensor_parallel_rms_norm,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    _apply_rotary_emb,
    get_rotary_pos_embed,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import PatchEmbed
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
    WanT2VCrossAttention,
    WanTimeTextImageEmbedding,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import add_prefix

logger = init_logger(__name__)


def _rope_latent_frames(
    x: torch.Tensor,
    *,
    num_frames: int,
    post_patch_height: int,
    post_patch_width: int,
    hidden_size: int,
    num_heads: int,
    start_frame: int,
) -> torch.Tensor:
    """Apply Wan 3D RoPE to cached latent frames at a new temporal offset."""
    head_dim = hidden_size // num_heads
    rope_dim_list = [
        head_dim - 4 * (head_dim // 6),
        2 * (head_dim // 6),
        2 * (head_dim // 6),
    ]
    cos, sin = get_rotary_pos_embed(
        (num_frames, post_patch_height, post_patch_width),
        hidden_size,
        num_heads,
        rope_dim_list,
        dtype=(
            torch.float64 if current_platform.is_float64_supported() else torch.float32
        ),
        rope_theta=10000,
        start_frame=start_frame,
        device=x.device,
    )
    return _apply_rotary_emb(x, cos.float(), sin.float(), is_neox_style=False).type_as(
        x
    )


class CausalWanSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        local_attn_size: int = -1,
        sink_size: int = 0,
        qk_norm=True,
        eps=1e-6,
        parallel_attention=False,
        head_dim: int | None = None,
        head_start: int = 0,
        num_frames_per_block: int = 3,
        sliding_window_num_frames: int = 21,
        rope_num_heads: int | None = None,
        active_window_attention_mode: str = "single_chunk",
    ) -> None:
        if head_dim is None:
            assert dim % num_heads == 0
            head_dim = dim // num_heads
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.head_start = head_start
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.num_frames_per_block = num_frames_per_block
        self.sliding_window_num_frames = sliding_window_num_frames
        self.rope_num_heads = rope_num_heads or num_heads
        self.active_window_attention_mode = active_window_attention_mode
        self.qk_norm = qk_norm
        self.eps = eps
        self.parallel_attention = parallel_attention

        # Scaled dot product attention
        self.attn = LocalAttention(
            num_heads=num_heads,
            head_size=self.head_dim,
            dropout_rate=0,
            softmax_scale=None,
            causal=False,
            supported_attention_backends=(
                AttentionBackendEnum.FA,
                AttentionBackendEnum.AITER,
                AttentionBackendEnum.TORCH_SDPA,
            ),
        )

    def _cache_head_slice(
        self, key: torch.Tensor, kv_cache: CausalSelfAttentionKVCache
    ) -> slice | None:
        if kv_cache.num_cache_heads == key.shape[2]:
            return None
        return slice(self.head_start, self.head_start + key.shape[2])

    @torch.compiler.disable
    def _forward_with_active_window(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        roped_query: torch.Tensor,
        roped_key: torch.Tensor,
        kv_cache: CausalSelfAttentionKVCache,
        *,
        current_start: int,
        cache_start: int | None,
        updating_cache: bool,
        tokens_per_frame: int,
        post_patch_height: int,
        post_patch_width: int,
    ) -> torch.Tensor:
        """Attend to committed history and a multi-chunk denoising window."""
        if cache_start is None:
            cache_start = current_start

        block_length = self.num_frames_per_block * tokens_per_frame
        max_attention_size = self.sliding_window_num_frames * tokens_per_frame
        sink_tokens = kv_cache.sink_tokens or block_length
        cache_end = cache_start + block_length
        global_end_index, previous_local_end = kv_cache._read_indices()
        num_new_tokens = cache_end - global_end_index
        cache_head_slice = self._cache_head_slice(k, kv_cache)

        if num_new_tokens > 0 and (
            num_new_tokens + previous_local_end > kv_cache.cache_size
        ):
            num_evicted_tokens = (
                num_new_tokens + previous_local_end - kv_cache.cache_size
            )
            num_rolled_tokens = previous_local_end - num_evicted_tokens - sink_tokens
            if num_rolled_tokens > 0:
                src = slice(
                    sink_tokens + num_evicted_tokens,
                    sink_tokens + num_evicted_tokens + num_rolled_tokens,
                )
                dst = slice(sink_tokens, sink_tokens + num_rolled_tokens)
                if cache_head_slice is None:
                    kv_cache.k[:, dst] = kv_cache.k[:, src].clone()
                    kv_cache.v[:, dst] = kv_cache.v[:, src].clone()
                else:
                    kv_cache.k[:, dst, cache_head_slice, :] = kv_cache.k[
                        :, src, cache_head_slice, :
                    ].clone()
                    kv_cache.v[:, dst, cache_head_slice, :] = kv_cache.v[
                        :, src, cache_head_slice, :
                    ].clone()

            local_end_index = (
                previous_local_end + cache_end - global_end_index - num_evicted_tokens
            )
        else:
            local_end_index = previous_local_end + cache_end - global_end_index

        local_start_index = local_end_index - block_length
        write_key = (
            k[:, :block_length]
            if local_start_index == 0
            else roped_key[:, :block_length]
        )
        if cache_head_slice is None:
            kv_cache.k[:, local_start_index:local_end_index] = write_key
            kv_cache.v[:, local_start_index:local_end_index] = v[:, :block_length]
        else:
            kv_cache.k[:, local_start_index:local_end_index, cache_head_slice, :] = (
                write_key
            )
            kv_cache.v[:, local_start_index:local_end_index, cache_head_slice, :] = v[
                :, :block_length
            ]

        if num_new_tokens > 0:
            kv_cache._write_indices(
                global_end_index=cache_end,
                local_end_index=local_end_index,
            )

        if local_start_index == 0:
            history_key = roped_key[:, :0]
            history_value = v[:, :0]

        elif updating_cache:
            extract_cache_start = max(0, local_end_index - max_attention_size)
            if cache_head_slice is None:
                working_key = kv_cache.k[:, extract_cache_start:local_end_index].clone()
                working_value = kv_cache.v[:, extract_cache_start:local_end_index]
            else:
                working_key = kv_cache.k[
                    :, extract_cache_start:local_end_index, cache_head_slice, :
                ].clone()
                working_value = kv_cache.v[
                    :, extract_cache_start:local_end_index, cache_head_slice, :
                ]

            if extract_cache_start == 0:
                working_key[:, :block_length] = _rope_latent_frames(
                    working_key[:, :block_length],
                    num_frames=self.num_frames_per_block,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                    hidden_size=self.dim,
                    num_heads=self.rope_num_heads,
                    start_frame=0,
                )
            return self.attn(roped_query, working_key, working_value)

        else:
            query_length = roped_query.shape[1]
            working_cache_max_length = max_attention_size - query_length - block_length
            extract_cache_end = local_start_index
            extract_cache_start = max(
                block_length,
                local_start_index - working_cache_max_length,
            )
            if cache_head_slice is None:
                working_key = kv_cache.k[:, extract_cache_start:extract_cache_end]
                working_value = kv_cache.v[:, extract_cache_start:extract_cache_end]
                anchor_key = kv_cache.k[:, :block_length]
                anchor_value = kv_cache.v[:, :block_length]
            else:
                working_key = kv_cache.k[
                    :, extract_cache_start:extract_cache_end, cache_head_slice, :
                ]
                working_value = kv_cache.v[
                    :, extract_cache_start:extract_cache_end, cache_head_slice, :
                ]
                anchor_key = kv_cache.k[:, :block_length, cache_head_slice, :]
                anchor_value = kv_cache.v[:, :block_length, cache_head_slice, :]

            working_frames = working_key.shape[1] // tokens_per_frame
            current_start_frame = current_start // tokens_per_frame
            rope_start_frame = (
                current_start_frame - working_frames - self.num_frames_per_block
            )
            anchor_key = _rope_latent_frames(
                anchor_key,
                num_frames=self.num_frames_per_block,
                post_patch_height=post_patch_height,
                post_patch_width=post_patch_width,
                hidden_size=self.dim,
                num_heads=self.rope_num_heads,
                start_frame=rope_start_frame,
            )
            history_key = torch.cat([anchor_key, working_key], dim=1)
            history_value = torch.cat([anchor_value, working_value], dim=1)

        if self.active_window_attention_mode == "full_active_window":
            input_key = torch.cat([history_key, roped_key], dim=1)
            input_value = torch.cat([history_value, v], dim=1)
            return self.attn(roped_query, input_key, input_value)

        if self.active_window_attention_mode != "block_causal":
            raise RuntimeError(
                "Unsupported multi-chunk attention mode: "
                f"{self.active_window_attention_mode!r}"
            )
        if roped_query.shape[1] % block_length != 0:
            raise ValueError(
                "Block-causal active window length must be divisible by the "
                f"chunk size ({block_length} tokens)"
            )

        outputs = []
        for query_start in range(0, roped_query.shape[1], block_length):
            active_end = query_start + block_length
            input_key = torch.cat([history_key, roped_key[:, :active_end]], dim=1)
            input_value = torch.cat([history_value, v[:, :active_end]], dim=1)
            outputs.append(
                self.attn(
                    roped_query[:, query_start:active_end],
                    input_key,
                    input_value,
                )
            )
        return torch.cat(outputs, dim=1)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        block_mask: BlockMask,
        kv_cache: CausalSelfAttentionKVCache | None = None,
        current_start: int = 0,
        cache_start: int | None = None,
        updating_cache: bool = False,
        tokens_per_frame: int | None = None,
        post_patch_height: int | None = None,
        post_patch_width: int | None = None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        cos, sin = freqs_cis
        roped_query = _apply_rotary_emb(q, cos, sin, is_neox_style=False).type_as(v)
        roped_key = _apply_rotary_emb(k, cos, sin, is_neox_style=False).type_as(v)

        if kv_cache is None:
            # Padding for flex attention
            padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
            padded_roped_query = torch.cat(
                [
                    roped_query,
                    torch.zeros(
                        [q.shape[0], padded_length, q.shape[2], q.shape[3]],
                        device=q.device,
                        dtype=v.dtype,
                    ),
                ],
                dim=1,
            )

            padded_roped_key = torch.cat(
                [
                    roped_key,
                    torch.zeros(
                        [k.shape[0], padded_length, k.shape[2], k.shape[3]],
                        device=k.device,
                        dtype=v.dtype,
                    ),
                ],
                dim=1,
            )

            padded_v = torch.cat(
                [
                    v,
                    torch.zeros(
                        [v.shape[0], padded_length, v.shape[2], v.shape[3]],
                        device=v.device,
                        dtype=v.dtype,
                    ),
                ],
                dim=1,
            )

            x = flex_attention(
                query=padded_roped_query.transpose(2, 1),
                key=padded_roped_key.transpose(2, 1),
                value=padded_v.transpose(2, 1),
                block_mask=block_mask,
            )[:, :, :-padded_length].transpose(2, 1)
        else:
            if (
                self.active_window_attention_mode != "single_chunk"
                and kv_cache.sink_tokens > 0
                and tokens_per_frame is not None
                and post_patch_height is not None
                and post_patch_width is not None
            ):
                return self._forward_with_active_window(
                    k,
                    v,
                    roped_query,
                    roped_key,
                    kv_cache,
                    current_start=current_start,
                    cache_start=cache_start,
                    updating_cache=updating_cache,
                    tokens_per_frame=tokens_per_frame,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                )

            if kv_cache.can_direct_current_attention(roped_key.shape[1]):
                return self.attn(roped_query, roped_key, v)

            cache_view = kv_cache.update_and_get_attention_kv(
                key=roped_key,
                value=v,
                current_chunk_start=current_start,
                cache_head_start=self.head_start,
                debug_name="CausalWan KV cache",
            )
            x = self.attn(
                roped_query,
                cache_view.k,
                cache_view.v,
            )

        return x


class CausalWanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        local_attn_size: int = -1,
        sink_size: int = 0,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: int | None = None,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
        num_frames_per_block: int = 3,
        sliding_window_num_frames: int = 21,
        active_window_attention_mode: str = "single_chunk",
    ):
        super().__init__()

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        use_megatron_tp = getattr(
            self, "_use_megatron_tp", type(self) is CausalWanTransformerBlock
        )
        if use_megatron_tp:
            self.to_q = ColumnParallelLinear(
                dim,
                dim,
                bias=True,
                gather_output=False,
                quant_config=quant_config,
                prefix=add_prefix("to_q", prefix),
            )
            self.to_k = ColumnParallelLinear(
                dim,
                dim,
                bias=True,
                gather_output=False,
                quant_config=quant_config,
                prefix=add_prefix("to_k", prefix),
            )
            self.to_v = ColumnParallelLinear(
                dim,
                dim,
                bias=True,
                gather_output=False,
                quant_config=quant_config,
                prefix=add_prefix("to_v", prefix),
            )

            self.to_out = RowParallelLinear(
                dim,
                dim,
                bias=True,
                input_is_parallel=True,
                quant_config=quant_config,
                prefix=add_prefix("to_out", prefix),
            )
            # megatron-style tp shards the weight (qkv) column-wise, effectively splitting the attention heads
            tp_size = get_tp_world_size()
            self.local_num_heads = divide(num_heads, tp_size)
            head_start = get_tp_rank() * self.local_num_heads
        else:
            self.to_q = ReplicatedLinear(dim, dim, bias=True, quant_config=quant_config)
            self.to_k = ReplicatedLinear(dim, dim, bias=True, quant_config=quant_config)
            self.to_v = ReplicatedLinear(dim, dim, bias=True, quant_config=quant_config)
            self.to_out = ReplicatedLinear(
                dim, dim, bias=True, quant_config=quant_config
            )
            tp_size = 1
            self.local_num_heads = num_heads
            head_start = 0
        dim_head = dim // num_heads
        self.attn1 = CausalWanSelfAttention(
            dim,
            self.local_num_heads,
            local_attn_size=local_attn_size,
            sink_size=sink_size,
            qk_norm=qk_norm,
            eps=eps,
            head_dim=dim_head,
            head_start=head_start,
            num_frames_per_block=num_frames_per_block,
            sliding_window_num_frames=sliding_window_num_frames,
            rope_num_heads=num_heads,
            active_window_attention_mode=active_window_attention_mode,
        )
        self.hidden_dim = dim
        self.num_attention_heads = num_heads
        self.local_attn_size = local_attn_size
        self.dim_head = dim_head
        if qk_norm == "rms_norm":
            self.norm_q = RMSNorm(dim_head, eps=eps)
            self.norm_k = RMSNorm(dim_head, eps=eps)
        elif qk_norm == "rms_norm_across_heads":
            # LTX applies qk norm across all heads
            self.norm_q = RMSNorm(dim, eps=eps)
            self.norm_k = RMSNorm(dim, eps=eps)
        else:
            print("QK Norm type not supported")
            raise Exception
        self.tp_rmsnorm = (
            use_megatron_tp and qk_norm == "rms_norm_across_heads" and tp_size > 1
        )
        assert cross_attn_norm is True
        self.self_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim, eps=eps, elementwise_affine=True, dtype=torch.float32
        )

        # 2. Cross-attention
        # Only T2V for now
        cross_attn_backends = {
            b for b in supported_attention_backends if not b.is_sparse
        }
        self.attn2 = WanT2VCrossAttention(
            dim,
            num_heads,
            qk_norm=qk_norm,
            eps=eps,
            supported_attention_backends=cross_attn_backends,
            quant_config=quant_config,
        )
        self.cross_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim, eps=eps, elementwise_affine=False, dtype=torch.float32
        )

        # 3. Feed-forward
        self.ffn = MLP(
            dim, ffn_dim, act_type="gelu_pytorch_tanh", quant_config=quant_config
        )
        self.mlp_residual = MulAdd()

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def _cross_attn_with_cache(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        crossattn_cache: CrossAttentionKVCache | None,
    ) -> torch.Tensor:
        """Cross-attention with a session-static K/V cache.

        Text conditioning does not change within a causal chunk, so K/V is computed
        once per session and replayed. WanT2VCrossAttention.forward has no cache
        parameter, so the projections are driven from here.
        """
        attn2 = self.attn2
        q, _ = attn2.to_q(hidden_states)
        if attn2.tp_rmsnorm:
            q = tensor_parallel_rms_norm(q, attn2.norm_q)
        else:
            q = attn2.norm_q(q)
        q = q.unflatten(2, (attn2.local_num_heads, attn2.head_dim))

        if crossattn_cache is not None and crossattn_cache.is_init:
            k = crossattn_cache.k
            v = crossattn_cache.v
        else:
            k, _ = attn2.to_k(encoder_hidden_states)
            if attn2.tp_rmsnorm:
                k = tensor_parallel_rms_norm(k, attn2.norm_k)
            else:
                k = attn2.norm_k(k)
            k = k.unflatten(2, (attn2.local_num_heads, attn2.head_dim))

            v, _ = attn2.to_v(encoder_hidden_states)
            v = v.unflatten(2, (attn2.local_num_heads, attn2.head_dim))

            if crossattn_cache is not None:
                crossattn_cache.store(k, v)

        hidden_states = attn2.attn(q, k, v)
        hidden_states = hidden_states.flatten(2)
        hidden_states, _ = attn2.to_out(hidden_states)
        return hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        block_mask: BlockMask,
        kv_cache: CausalSelfAttentionKVCache | None = None,
        crossattn_cache: CrossAttentionKVCache | None = None,
        current_start: int = 0,
        cache_start: int | None = None,
        updating_cache: bool = False,
        post_patch_height: int | None = None,
        post_patch_width: int | None = None,
    ) -> torch.Tensor:
        # hidden_states.shape: [batch_size, seq_length, inner_dim]
        # temb.shape: [batch_size, num_frames, 6, inner_dim]
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        num_frames = temb.shape[1]
        frame_seqlen = hidden_states.shape[1] // num_frames
        bs, seq_length, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype
        # assert orig_dtype != torch.float32
        e = self.scale_shift_table + temb.float()
        # e.shape: [batch_size, num_frames, 6, inner_dim]
        assert e.shape == (bs, num_frames, 6, self.hidden_dim)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = e.chunk(
            6, dim=2
        )
        # *_msa.shape: [batch_size, num_frames, 1, inner_dim]
        assert shift_msa.dtype == torch.float32

        # 1. Self-attention
        norm_hidden_states = (
            (
                self.norm1(hidden_states.float()).unflatten(
                    dim=1, sizes=(num_frames, frame_seqlen)
                )
                * (1 + scale_msa)
                + shift_msa
            )
            .flatten(1, 2)
            .to(orig_dtype)
        )
        query, _ = self.to_q(norm_hidden_states)
        key, _ = self.to_k(norm_hidden_states)
        value, _ = self.to_v(norm_hidden_states)

        if self.norm_q is not None:
            if self.tp_rmsnorm:
                query = tensor_parallel_rms_norm(query, self.norm_q)
            else:
                query = self.norm_q(query)
        if self.norm_k is not None:
            if self.tp_rmsnorm:
                key = tensor_parallel_rms_norm(key, self.norm_k)
            else:
                key = self.norm_k(key)

        query = query.squeeze(1).unflatten(2, (self.local_num_heads, self.dim_head))
        key = key.squeeze(1).unflatten(2, (self.local_num_heads, self.dim_head))
        value = value.squeeze(1).unflatten(2, (self.local_num_heads, self.dim_head))

        attn_output = self.attn1(
            query,
            key,
            value,
            freqs_cis,
            block_mask,
            kv_cache,
            current_start,
            cache_start,
            updating_cache=updating_cache,
            tokens_per_frame=frame_seqlen,
            post_patch_height=post_patch_height,
            post_patch_width=post_patch_width,
        )
        attn_output = attn_output.flatten(2)
        attn_output, _ = self.to_out(attn_output)
        attn_output = attn_output.squeeze(1)

        null_shift = null_scale = torch.zeros(
            (1,), device=hidden_states.device, dtype=hidden_states.dtype
        )
        norm_hidden_states, hidden_states = self.self_attn_residual_norm(
            hidden_states, attn_output, gate_msa, null_shift, null_scale
        )
        norm_hidden_states, hidden_states = (
            norm_hidden_states.to(orig_dtype),
            hidden_states.to(orig_dtype),
        )

        # 2. Cross-attention
        attn_output = self._cross_attn_with_cache(
            norm_hidden_states,
            encoder_hidden_states,
            crossattn_cache,
        )
        norm_hidden_states, hidden_states = self.cross_attn_residual_norm(
            hidden_states, attn_output, 1, c_shift_msa, c_scale_msa
        )
        norm_hidden_states, hidden_states = (
            norm_hidden_states.to(orig_dtype),
            hidden_states.to(orig_dtype),
        )

        # 3. Feed-forward
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = self.mlp_residual(ff_output, c_gate_msa, hidden_states)
        hidden_states = hidden_states.to(orig_dtype)

        return hidden_states


class CausalWanTransformer3DModel(BaseDiT, LayerwiseOffloadableModuleMixin):
    _fsdp_shard_conditions = [is_block]
    _compile_conditions = [is_block]
    param_names_mapping = WanVideoConfig().param_names_mapping
    reverse_param_names_mapping = WanVideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = WanVideoConfig().lora_param_names_mapping

    def __init__(
        self,
        config: WanVideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)

        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_dim = config.attention_head_dim
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.num_channels_latents
        self.patch_size = config.patch_size
        self.text_len = config.text_len
        self.local_attn_size = config.local_attn_size

        # 1. Patch & position embedding
        self.patch_embedding = PatchEmbed(
            in_chans=config.in_channels,
            embed_dim=inner_dim,
            patch_size=config.patch_size,
            flatten=False,
        )

        # 2. Condition embeddings
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=config.freq_dim,
            text_embed_dim=config.text_dim,
            image_embed_dim=config.image_dim,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                CausalWanTransformerBlock(
                    inner_dim,
                    config.ffn_dim,
                    config.num_attention_heads,
                    config.local_attn_size,
                    config.sink_size,
                    config.qk_norm,
                    config.cross_attn_norm,
                    config.eps,
                    config.added_kv_proj_dim,
                    self._supported_attention_backends,
                    prefix=f"{config.prefix}.blocks.{i}",
                    quant_config=quant_config,
                    num_frames_per_block=config.num_frames_per_block,
                    sliding_window_num_frames=config.sliding_window_num_frames,
                    active_window_attention_mode=config.active_window_attention_mode,
                )
                for i in range(config.num_layers)
            ]
        )

        # 4. Output norm & projection
        self.norm_out = LayerNormScaleShift(
            inner_dim,
            eps=config.eps,
            elementwise_affine=False,
            dtype=torch.float32,
        )
        self.proj_out = nn.Linear(
            inner_dim, config.out_channels * math.prod(config.patch_size)
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim**0.5
        )

        self.gradient_checkpointing = False

        # Causal-specific
        self.block_mask = None
        self.num_frame_per_block = self.config.num_frames_per_block
        # Block size is bounded only by the causal block-mask construction, which
        # supports any positive value.
        assert self.num_frame_per_block >= 1
        self.independent_first_frame = False

        self.__post_init__()

        self.layer_names = [
            "blocks",
        ]

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str,
        num_frames: int = 21,
        frame_seqlen: int = 1560,
        num_frame_per_block=1,
        local_attn_size=-1,
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(
            total_length + padded_length, device=device, dtype=torch.long
        )

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device,
        )

        for tmp in frame_indices:
            ends[tmp : tmp + frame_seqlen * num_frame_per_block] = (
                tmp + frame_seqlen * num_frame_per_block
            )

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return (
                    (kv_idx < ends[q_idx])
                    & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))
                ) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(
            attention_mask,
            B=None,
            H=None,
            Q_LEN=total_length + padded_length,
            KV_LEN=total_length + padded_length,
            _compile=False,
            device=device,
        )

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames"
            )
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        kv_cache: list[CausalSelfAttentionKVCache] | None = None,
        crossattn_cache: list[CrossAttentionKVCache] | None = None,
        current_start: int = 0,
        cache_start: int = 0,
        start_frame: int = 0,
        updating_cache: bool = False,
    ) -> torch.Tensor:
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)
        """

        orig_dtype = hidden_states.dtype
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]
        if (
            isinstance(encoder_hidden_states_image, list)
            and len(encoder_hidden_states_image) > 0
        ):
            encoder_hidden_states_image = encoder_hidden_states_image[0]
        else:
            encoder_hidden_states_image = None

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        # Get rotary embeddings
        d = self.hidden_size // self.num_attention_heads
        rope_dim_list = [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)]
        freqs_cos, freqs_sin = get_rotary_pos_embed(
            (
                post_patch_num_frames * get_sp_world_size(),
                post_patch_height,
                post_patch_width,
            ),
            self.hidden_size,
            self.num_attention_heads,
            rope_dim_list,
            dtype=(
                torch.float64
                if current_platform.is_float64_supported()
                else torch.float32
            ),
            rope_theta=10000,
            start_frame=start_frame,  # Assume that start_frame is 0 when kv_cache is None
        )
        freqs_cos = freqs_cos.to(hidden_states.device)
        freqs_sin = freqs_sin.to(hidden_states.device)
        freqs_cis = (
            (freqs_cos.float(), freqs_sin.float()) if freqs_cos is not None else None
        )

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)

        (
            temb,
            timestep_proj,
            encoder_hidden_states,
            encoder_hidden_states_image,
        ) = self.condition_embedder(
            timestep.flatten(), encoder_hidden_states, encoder_hidden_states_image
        )
        timestep_proj = timestep_proj.unflatten(1, (6, self.hidden_size)).unflatten(
            dim=0, sizes=timestep.shape
        )

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat(
                [encoder_hidden_states_image, encoder_hidden_states], dim=1
            )

        encoder_hidden_states = (
            encoder_hidden_states.to(orig_dtype)
            if current_platform.is_mps()
            else encoder_hidden_states
        )  # cast to orig_dtype for MPS

        assert encoder_hidden_states.dtype == orig_dtype

        # 4. Transformer blocks
        for block_index, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                causal_kwargs = {
                    "kv_cache": kv_cache[block_index],
                    "current_start": current_start,
                    "cache_start": cache_start,
                    "block_mask": self.block_mask,
                    "updating_cache": updating_cache,
                    "post_patch_height": post_patch_height,
                    "post_patch_width": post_patch_width,
                }
                hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    timestep_proj,
                    freqs_cis,
                    **causal_kwargs,
                )
            else:
                causal_kwargs = {
                    "kv_cache": kv_cache[block_index],
                    "crossattn_cache": crossattn_cache[block_index],
                    "current_start": current_start,
                    "cache_start": cache_start,
                    "block_mask": self.block_mask,
                    "updating_cache": updating_cache,
                    "post_patch_height": post_patch_height,
                    "post_patch_width": post_patch_width,
                }
                hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    timestep_proj,
                    freqs_cis,
                    **causal_kwargs,
                )

        # 5. Output norm, projection & unpatchify
        temb = temb.unflatten(dim=0, sizes=timestep.shape).unsqueeze(2)
        shift, scale = (self.scale_shift_table.unsqueeze(1) + temb).chunk(2, dim=2)
        hidden_states = self.norm_out(hidden_states, shift, scale)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        return output


EntryClass = CausalWanTransformer3DModel
