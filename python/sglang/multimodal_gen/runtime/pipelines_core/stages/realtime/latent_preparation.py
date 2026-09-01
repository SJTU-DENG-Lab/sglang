# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.latent_preparation import (
    LatentPreparationSpec,
    LatentPreparationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class RealtimeChunkLatentPreparationStage(LatentPreparationStage):
    """Prepare one realtime causal DiT chunk from the encoded condition shape."""

    @staticmethod
    def _is_realtime_batch(batch: Req) -> bool:
        return bool(
            getattr(batch, "session", None) is not None
            or getattr(batch, "realtime_session_id", None)
            or getattr(batch, "realtime_chunk_size", None) is not None
        )

    @staticmethod
    def _dit_arch_config(server_args: ServerArgs):
        return server_args.pipeline_config.dit_config.arch_config

    def get_forward_latent_num_frames(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> int:
        if not self._is_realtime_batch(batch):
            return super().get_forward_latent_num_frames(batch, server_args)
        return int(
            batch.realtime_chunk_size
            or self._dit_arch_config(server_args).num_frames_per_block
        )

    def get_latent_preparation_spec(
        self,
        batch: Req,
        server_args: ServerArgs,
        batch_size: int,
        num_frames: int,
        device: torch.device | str,
    ) -> LatentPreparationSpec:
        if not self._is_realtime_batch(batch):
            return super().get_latent_preparation_spec(
                batch,
                server_args,
                batch_size,
                num_frames,
                device,
            )
        condition_latent = batch.image_latent
        if condition_latent is None:
            # T2V realtime chunks carry no condition latent; the spatial shape comes
            # from the requested height/width instead.
            return super().get_latent_preparation_spec(
                batch,
                server_args,
                batch_size,
                num_frames,
                device,
            )
        return LatentPreparationSpec(
            shape=(
                condition_latent.shape[0],
                self._dit_arch_config(server_args).out_channels,
                num_frames,
                condition_latent.shape[3],
                condition_latent.shape[4],
            ),
            dtype=condition_latent.dtype,
            device=device,
            prepare_latent_ids=False,
            pack_latents=False,
        )

    def should_scale_initial_noise(self, batch: Req, server_args: ServerArgs) -> bool:
        if self._is_realtime_batch(batch):
            return False
        return super().should_scale_initial_noise(batch, server_args)

    def requires_batch_height_width(self, batch: Req, server_args: ServerArgs) -> bool:
        if self._is_realtime_batch(batch):
            return batch.image_latent is None
        return super().requires_batch_height_width(batch, server_args)

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        if batch.image_latent is not None:
            result.add_check(
                "image_latent", batch.image_latent, [V.is_tensor, V.with_dims(5)]
            )
        result.add_check("generator", batch.generator, V.generator_or_list_generators)
        result.add_check("latents", batch.latents, V.none_or_tensor)
        return result


class RollingForcingRealtimeLatentPreparationStage(RealtimeChunkLatentPreparationStage):
    """Prepare RF's full mixed-noise frontier on the first session request."""

    def get_forward_latent_num_frames(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> int:
        block_frames = super().get_forward_latent_num_frames(batch, server_args)
        if not self._is_realtime_batch(batch):
            return block_frames
        if int(batch.block_idx or 0) != 0:
            return block_frames

        denoising_steps = server_args.pipeline_config.dmd_denoising_steps
        if not denoising_steps:
            raise ValueError("Rolling Forcing requires dmd_denoising_steps")
        return block_frames * len(denoising_steps)
