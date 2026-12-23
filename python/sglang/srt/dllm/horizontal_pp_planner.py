# SPDX-License-Identifier: Apache-2.0
"""Block-Granular Horizontal Async PP Planner & Stage-Local Transient Frontier Ring.

Models two orthogonal dimensions of Multi-Block Diffusion LLM (MBD-LM) serving:

1. **Block-Granular Horizontal Wave Scheduling (Zero-Dummy PP)**:
   Given live requests with active block buffers (e.g., ``r0: [b0s3, b1s1, b2s0]``,
   ``r1: [b0s3, b1s1]``, ``r2: [b0s0]``), maps individual active blocks onto
   ``pp_size`` pipeline micro-batch lanes so that:
   - Zero dummy blocks are ever inserted;
   - Multiple requests pack into the same fixed-size block batch across stages
     (``L2: [b0s3r0, b0s3r1]``, ``L1: [b1s1r0, b1s1r1]``, ``L0: [b2s0r0, b0s0r2]``);
   - Even when ``num_live_reqs < pp_size`` (including ``bs=1``), a single request's
     ``R`` active blocks are spread across distinct pipeline stages concurrently,
     turning intra-request block parallelism into near-zero-bubble PP utilization.

2. **Stage-Local Transient Frontier Ring (Hybrid Linear-Attention / Clover)**:
   Stores per-request, per-block speculative BD-GDN / Conv1D frontier states
   strictly inside each pipeline stage's local GPU memory so inter-stage P2P
   transfers ONLY carry compact hidden-state activations (zero cross-GPU SSM or
   Conv state communication).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class BlockUnit:
    """One schedulable diffusion block belonging to a live request."""

    rid: str
    block_id: int
    slot_idx: int
    denoise_step: int
    is_to_cache: bool = False


@dataclass(frozen=True)
class StageWave:
    """One micro-batch wave entering pipeline stage 0 (zero dummy blocks)."""

    wave_id: int
    units: Tuple[BlockUnit, ...]

    @property
    def num_blocks(self) -> int:
        return len(self.units)

    @property
    def rids(self) -> Tuple[str, ...]:
        seen: list[str] = []
        for u in self.units:
            if u.rid not in seen:
                seen.append(u.rid)
        return tuple(seen)


class HorizontalBlockPPPlanner:
    """Plans zero-dummy block-granular micro-batch waves across ``pp_size`` stages.

    For each scheduling horizon:
    - Groups runnable blocks by their frontier slot depth (slot 0 = front-most
      block closest to commit, slot 1 = next active block, ...), prioritizing
      front blocks so committed tokens exit and trigger immediate re-enqueue.
    - Packs blocks from distinct requests at matching depth into the same wave
      (up to ``max_blocks_per_wave``), while spreading deeper slots of the same
      request into subsequent waves (``L2 -> L1 -> L0``) so all ``pp_size``
      stages stay busy even at ``bs=1``.
    """

    def __init__(
        self,
        *,
        pp_size: int,
        max_blocks_per_wave: int = 16,
    ) -> None:
        if pp_size <= 0:
            raise ValueError(f"pp_size must be positive, got {pp_size}")
        if max_blocks_per_wave <= 0:
            raise ValueError(
                f"max_blocks_per_wave must be positive, got {max_blocks_per_wave}"
            )
        self.pp_size = int(pp_size)
        self.max_blocks_per_wave = int(max_blocks_per_wave)

    def plan_waves(
        self,
        request_blocks: Dict[str, List[BlockUnit]],
        *,
        in_flight_units: Optional[set[Tuple[str, int]]] = None,
    ) -> List[StageWave]:
        """Build up to ``pp_size`` zero-dummy block waves from live request buffers.

        Args:
            request_blocks: Mapping ``rid -> ordered runnable BlockUnits`` (slot 0
                is the front-most block).
            in_flight_units: Set of ``(rid, block_id)`` currently executing inside
                the pipeline (excluded to prevent duplicate concurrent execution
                of the same block while allowing OTHER blocks of the same request
                to enter earlier pipeline stages!).
        """
        in_flight = in_flight_units or set()
        # Bucket runnable blocks by slot_idx (frontier depth: 0 = front-most).
        by_depth: Dict[int, List[BlockUnit]] = {}
        for _rid, units in request_blocks.items():
            for unit in units:
                if (unit.rid, unit.block_id) in in_flight:
                    continue
                by_depth.setdefault(unit.slot_idx, []).append(unit)

        if not by_depth:
            return []

        depths = sorted(by_depth.keys())
        waves: List[StageWave] = []
        wave_id = 0

        # Emit waves in front-to-back frontier order so front blocks finish and
        # commit first while deeper speculative blocks fill trailing PP stages.
        for depth in depths:
            bucket = by_depth[depth]
            idx = 0
            while idx < len(bucket) and len(waves) < self.pp_size:
                chunk = bucket[idx : idx + self.max_blocks_per_wave]
                waves.append(StageWave(wave_id=wave_id, units=tuple(chunk)))
                wave_id += 1
                idx += self.max_blocks_per_wave

        # If more requests exist than depths and waves < pp_size, rebalance large
        # waves across remaining idle PP stages to maximize pipeline utilization.
        if len(waves) < self.pp_size:
            waves = self._rebalance_across_stages(waves)
        return waves

    def _rebalance_across_stages(self, waves: List[StageWave]) -> List[StageWave]:
        """Split the largest wave when idle PP stages remain available."""
        out = list(waves)
        while len(out) < self.pp_size:
            # Find the largest wave with >= 2 units that can be split.
            largest_idx = -1
            largest_len = 1
            for i, w in enumerate(out):
                if w.num_blocks > largest_len:
                    largest_len = w.num_blocks
                    largest_idx = i
            if largest_idx < 0:
                break
            w = out[largest_idx]
            mid = (w.num_blocks + 1) // 2
            left = StageWave(wave_id=w.wave_id, units=w.units[:mid])
            right = StageWave(wave_id=len(out), units=w.units[mid:])
            out[largest_idx] = left
            out.append(right)
        return [StageWave(wave_id=i, units=w.units) for i, w in enumerate(out)]

    @staticmethod
    def pipeline_bubble_ratio(waves: Sequence[StageWave] | List[StageWave], pp_size: int) -> float:
        """Estimate steady-state stage bubble ratio in [0, 1] for ``waves``."""
        if pp_size <= 0:
            return 0.0
        active_stages = min(len(waves), pp_size)
        return max(0.0, 1.0 - active_stages / float(pp_size))


class TransientFrontierRing:
    """Stage-local ring buffer holding transient GDN/Conv frontier states per block.

    Each pipeline stage owns its own ``TransientFrontierRing`` covering ONLY its
    local hybrid linear-attention layers (``[start_layer, end_layer)``). When a
    request runs speculative multi-block waves across PP stages:
    - Committed clean states live in SGLang's persistent Mamba/GDN pool;
    - Speculative block-k frontier states live in this ring keyed by
      ``(req_pool_idx, block_id)`` with ring capacity ``ring_depth``;
    - Committing block-k promotes/retires its ring slot locally with ZERO
      cross-GPU state transfers.
    """

    def __init__(
        self,
        *,
        num_local_gdn_layers: int,
        ring_depth: int = 8,
    ) -> None:
        if num_local_gdn_layers < 0:
            raise ValueError("num_local_gdn_layers must be non-negative")
        if ring_depth <= 0:
            raise ValueError("ring_depth must be positive")
        self.num_local_gdn_layers = int(num_local_gdn_layers)
        self.ring_depth = int(ring_depth)
        # Key: (req_pool_idx, layer_local_idx, block_id % ring_depth) -> (block_id, ssm, conv)
        self._slots: Dict[
            Tuple[int, int, int],
            Tuple[int, Optional[torch.Tensor], Optional[torch.Tensor]],
        ] = {}

    def put(
        self,
        *,
        req_pool_idx: int,
        layer_local_idx: int,
        block_id: int,
        ssm_state: Optional[torch.Tensor],
        conv_state: Optional[torch.Tensor],
    ) -> None:
        key = (int(req_pool_idx), int(layer_local_idx), int(block_id) % self.ring_depth)
        self._slots[key] = (
            int(block_id),
            ssm_state.detach().clone() if ssm_state is not None else None,
            conv_state.detach().clone() if conv_state is not None else None,
        )

    def get(
        self,
        *,
        req_pool_idx: int,
        layer_local_idx: int,
        block_id: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        key = (int(req_pool_idx), int(layer_local_idx), int(block_id) % self.ring_depth)
        entry = self._slots.get(key)
        if entry is None or entry[0] != int(block_id):
            return None, None
        return entry[1], entry[2]

    def retire_up_to(self, *, req_pool_idx: int, committed_block_id: int) -> int:
        """Drop transient states for blocks <= committed_block_id (already in clean pool)."""
        rid_idx = int(req_pool_idx)
        limit = int(committed_block_id)
        to_del = [
            k
            for k, v in self._slots.items()
            if k[0] == rid_idx and v[0] <= limit
        ]
        for k in to_del:
            del self._slots[k]
        return len(to_del)

    def clear_request(self, req_pool_idx: int) -> int:
        rid_idx = int(req_pool_idx)
        to_del = [k for k in self._slots if k[0] == rid_idx]
        for k in to_del:
            del self._slots[k]
        return len(to_del)

    def __len__(self) -> int:
        return len(self._slots)


__all__ = [
    "BlockUnit",
    "HorizontalBlockPPPlanner",
    "StageWave",
    "TransientFrontierRing",
]
