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
        self._dllm_graph_req_width: int = 32
        self._dllm_graph_slots_per_req: int = 1
        # Static preallocated buffers for CUDA-Graph-captured pure-ACTIVE BD-GDN preview.
        self._cg_cu_blocks: Optional[torch.Tensor] = None
        self._cg_block_to_req: Optional[torch.Tensor] = None
        self._cg_block_prev_blk: Optional[torch.Tensor] = None
        self._cg_valid_mask: Optional[torch.Tensor] = None
        # Attached by Async Block-PP runtime (Milestone C) when pp_size > 1
        self.transient_frontier_ring = None

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        req_width = max(1, max_num_tokens // max(1, max_bs))
        blk_sz = int(
            getattr(self._model_runner.model_config.hf_config, "block_size", 32) or 32
        )
        if req_width < blk_sz or req_width % blk_sz != 0:
            blk_sz = req_width
        slots_per_req = max(1, req_width // blk_sz)
        self._dllm_graph_block_size = blk_sz
        self._dllm_graph_req_width = req_width
        self._dllm_graph_slots_per_req = slots_per_req

        total_blocks = max_bs * slots_per_req
        self._cg_cu_blocks = (
            torch.arange(max_bs + 1, dtype=torch.int32, device=self.device)
            * slots_per_req
        )
        self._cg_block_to_req = (
            torch.arange(max_bs, dtype=torch.int32, device=self.device)
            .repeat_interleave(slots_per_req)
        )
        self._cg_block_prev_blk = torch.full(
            (total_blocks,), -1, dtype=torch.int32, device=self.device
        )
        self._cg_valid_mask = torch.ones(
            (max_bs * req_width,), dtype=torch.bool, device=self.device
        )

    def _attach_clover_cg_metadata(self, metadata, bs: int) -> None:
        if self._cg_cu_blocks is None:
            return
        slots = self._dllm_graph_slots_per_req
        n_blks = bs * slots
        n_toks = bs * self._dllm_graph_req_width
        metadata.clover_cg_block_size = self._dllm_graph_block_size
        metadata.clover_cg_cu_blocks = self._cg_cu_blocks[: bs + 1]
        metadata.clover_cg_block_to_req = self._cg_block_to_req[:n_blks]
        metadata.clover_cg_block_prev_blk = self._cg_block_prev_blk[:n_blks]
        metadata.clover_cg_valid_mask = self._cg_valid_mask[:n_toks]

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
                * self._dllm_graph_req_width
            )
            self._attach_clover_cg_metadata(metadata, bs)
        return metadata

    def _zero_prefix_zero_slots(
        self, cache_indices: torch.Tensor, zero_rows: list[int]
    ) -> None:
        """Zero-initialize recycled MambaPool states for prompt_len < block_size rows.

        Zero-Write BD-GDN preview always reads clean_conv_states / clean_ssm_states
        without a has_initial_state mask; for requests with prefix_len == 0 that
        never ran causal prefill, clear their recycled slots before preview.
        """
        if not zero_rows:
            return
        rows_t = torch.tensor(zero_rows, dtype=torch.long, device=cache_indices.device)
        slots = cache_indices.index_select(0, rows_t)
        slots = slots[slots >= 0].to(torch.long)
        if slots.numel() == 0:
            return
        linear_layers = getattr(
            self._model_runner.model_config.hf_config, "linear_layer_ids", None
        )
        if not linear_layers:
            return
        for lid in linear_layers:
            try:
                cache = self.state_layer_cache(lid)
            except Exception:
                continue
            cache.conv[0].index_fill_(0, slots, 0)
            cache.temporal.index_fill_(0, slots, 0)

    def init_forward_metadata(self, forward_batch):
        super().init_forward_metadata(forward_batch)
        if (
            forward_batch.forward_mode.is_dllm_extend()
            and not getattr(forward_batch, "dllm_is_pure_prefill", False)
            and forward_batch.extend_prefix_lens_cpu is not None
        ):
            pre_cpu = forward_batch.extend_prefix_lens_cpu
            zero_rows = [i for i, p in enumerate(pre_cpu) if int(p) == 0]
            if zero_rows:
                retained = getattr(forward_batch, "retained_recurrent_state", None)
                if retained is not None:
                    ret_cpu = retained.tolist()
                    zero_rows = [i for i in zero_rows if not ret_cpu[i]]
                self._zero_prefix_zero_slots(
                    self.forward_metadata.mamba_cache_indices, zero_rows
                )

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
                * self._dllm_graph_req_width
            )
            self._attach_clover_cg_metadata(metadata, bs)
            if not in_capture and seq_lens_cpu is not None:
                live_n = bs - int(num_padding or 0)
                req_w = self._dllm_graph_req_width
                zero_rows = [
                    i
                    for i in range(min(live_n, len(seq_lens_cpu)))
                    if int(seq_lens_cpu[i]) <= req_w
                ]
                if zero_rows:
                    self._zero_prefix_zero_slots(
                        metadata.mamba_cache_indices, zero_rows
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
