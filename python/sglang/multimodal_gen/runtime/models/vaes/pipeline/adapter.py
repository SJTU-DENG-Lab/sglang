# SPDX-License-Identifier: Apache-2.0
"""Model-facing contract for safe sequential decoder units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn


@dataclass
class DecodeUnit:
    name: str
    module: nn.Module
    cache_slots: int
    cached_conv: bool = False


class DecodeShard(Protocol):
    def reset(self) -> None: ...
    def prelude(self, latents: torch.Tensor) -> torch.Tensor: ...
    def run_frame(
        self, x: torch.Tensor, *, first: bool, after_unit=None
    ) -> torch.Tensor: ...
    def epilogue(self, x: torch.Tensor) -> torch.Tensor: ...


class DecodeAdapter(Protocol):
    version: int
    units: list[DecodeUnit]

    def shard(
        self, start: int, end: int, *, first: bool, last: bool
    ) -> DecodeShard: ...


def create_adapter(vae) -> DecodeAdapter:
    """Adapter selection is the only model-specific entry into the runtime."""
    from sglang.multimodal_gen.runtime.models.vaes.pipeline.wan import WanDecodeAdapter

    return WanDecodeAdapter(vae)
