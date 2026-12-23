# SPDX-License-Identifier: Apache-2.0
"""Clover GDN linear-attention backend supporting Multi-Block MBD & Async Block-PP."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode


class CloverGDNAttnBackend(GDNAttnBackend):
    """GDN backend specialized for Clover-35B-A3B Multi-Block & Async PP serving.

    Supports:
    - Pure prefill / TO_CACHE causal commit via inherited ``GDNAttnBackend``
    - Vertical Multi-Block BD-GDN (ragged block counts per request)
    - Horizontal Async Block-PP via optional stage-local ``frontier_ring``
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dllm_graph_block_size: int = 32
        # Attached by Async Block-PP runtime (Milestone C) when pp_size > 1
        self.transient_frontier_ring = None

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        self._dllm_graph_block_size = max(1, max_num_tokens // max(1, max_bs))

    def _capture_metadata(self, bs, req_pool_indices, forward_mode, spec_info):
        preview = forward_mode.is_dllm_extend()
        metadata = super()._capture_metadata(
            bs,
            req_pool_indices,
            ForwardMode.DECODE if preview else forward_mode,
            spec_info,
        )
        if preview:
            metadata.query_start_loc.copy_(
                self.cached_cuda_graph_decode_query_start_loc[: bs + 1]
                * self._dllm_graph_block_size
            )
        return metadata

    def _replay_metadata(
        self,
        bs,
        req_pool_indices,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding=None,
        in_capture=False,
        mamba_track_indices=None,
        ragged_verify_layout=None,
    ):
        preview = forward_mode.is_dllm_extend()
        metadata = super()._replay_metadata(
            bs,
            req_pool_indices,
            ForwardMode.DECODE if preview else forward_mode,
            spec_info,
            seq_lens_cpu,
            num_padding,
            in_capture,
            mamba_track_indices,
            ragged_verify_layout,
        )
        if preview:
            metadata.query_start_loc.copy_(
                self.cached_cuda_graph_decode_query_start_loc[: bs + 1]
                * self._dllm_graph_block_size
            )
        return metadata

    def get_frontier_ring_tensors(
        self, layer_id: int
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return (frontier_ssm_ring, frontier_conv_ring) for this layer if PP ring is active."""
        ring = self.transient_frontier_ring
        if ring is None:
            return None, None
        return ring.get_gdn_layer_rings(layer_id)
