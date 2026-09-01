# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class CausalDMDRealtimeStageMixin:
    """Route causal DMD requests through the session-aware chunk path.

    Model-specific stages keep their one-shot ``forward`` implementation and opt
    into this mixin. Realtime requests use session-resident caches and derive the
    re-noising stream from the absolute chunk position, so monolithic and disagg
    execution do not depend on a Python generator crossing process boundaries.
    """

    @staticmethod
    def is_realtime_request(batch: Req) -> bool:
        return bool(
            getattr(batch, "session", None) is not None
            or getattr(batch, "realtime_session_id", None)
            or getattr(batch, "realtime_chunk_size", None) is not None
        )

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        if self.is_realtime_request(batch):
            return self.forward_realtime_chunk(batch, server_args)
        return super().forward(batch, server_args)

    def _chunk_noise_generator(
        self,
        batch: Req,
        *,
        device: torch.device,
        start_frame: int,
    ):
        if self.is_realtime_request(batch):
            return self._derived_chunk_noise_generator(
                batch,
                device=device,
                start_frame=start_frame,
            )
        return super()._chunk_noise_generator(
            batch,
            device=device,
            start_frame=start_frame,
        )
