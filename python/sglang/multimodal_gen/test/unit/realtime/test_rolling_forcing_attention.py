# SPDX-License-Identifier: Apache-2.0

import torch
from sglang.multimodal_gen.runtime.layers.kvcache.causal_attention_cache import (
    CausalSelfAttentionKVCache,
)
from sglang.multimodal_gen.runtime.models.dits import causal_wanvideo


class _RecordingAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.query = None
        self.key = None
        self.value = None

    def forward(self, query, key, value):
        self.query = query
        self.key = key
        self.value = value
        return query


def test_rolling_forcing_attention_sees_history_and_entire_active_window(
    monkeypatch,
):
    monkeypatch.setattr(
        causal_wanvideo,
        "_rope_latent_frames",
        lambda key, **_kwargs: key,
    )
    attention = causal_wanvideo.CausalWanSelfAttention(
        dim=4,
        num_heads=1,
        head_dim=4,
        num_frames_per_block=1,
        sliding_window_num_frames=7,
        rolling_forcing_attention_sink=True,
    )
    recorder = _RecordingAttention()
    attention.attn = recorder

    cache_key = torch.zeros(1, 7, 1, 4)
    cache_value = torch.zeros_like(cache_key)
    cache_key[:, 0] = 10
    cache_key[:, 1] = 20
    cache_value[:, 0] = 30
    cache_value[:, 1] = 40
    kv_cache = CausalSelfAttentionKVCache(
        k=cache_key,
        v=cache_value,
        global_end_index=torch.tensor(2),
        local_end_index=torch.tensor(2),
        global_end_index_int=2,
        local_end_index_int=2,
        cache_size=7,
        sink_tokens=1,
        attention_window_size=7,
    )

    active_query = torch.arange(20, dtype=torch.float32).reshape(1, 5, 1, 4)
    active_key = active_query + 100
    active_value = active_query + 200
    output = attention._forward_with_rolling_forcing_sink(
        k=active_key - 50,
        v=active_value,
        roped_query=active_query,
        roped_key=active_key,
        kv_cache=kv_cache,
        current_start=2,
        cache_start=2,
        updating_cache=False,
        tokens_per_frame=1,
        post_patch_height=1,
        post_patch_width=1,
    )

    assert torch.equal(output, active_query)
    assert recorder.key.shape[1] == 7
    assert torch.equal(recorder.key[:, :2], cache_key[:, :2])
    assert torch.equal(recorder.value[:, :2], cache_value[:, :2])
    assert torch.equal(recorder.key[:, -5:], active_key)
    assert torch.equal(recorder.value[:, -5:], active_value)
