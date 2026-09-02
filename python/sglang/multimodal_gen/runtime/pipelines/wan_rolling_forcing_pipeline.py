# SPDX-License-Identifier: Apache-2.0
"""Rolling-window pipelines for long-video causal world-model inference."""

from __future__ import annotations

import os
from typing import ClassVar

import torch
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    RollingForcingWanT2V480PConfig,
    WaveForcingWanT2V480PConfig,
)
from sglang.multimodal_gen.configs.sample.wan import (
    RollingForcingWanT2V480PSamplingParams,
    WaveForcingWanT2V480PSamplingParams,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_self_forcing_flow_match import (
    SelfForcingFlowMatchScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    DMDTimestepPreparationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime import (
    CausalDMDRealtimeStageMixin,
    CausalVaeDecodingStage,
    RealtimeInputValidationStage,
    RealtimeTextEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.latent_preparation import (
    RollingForcingRealtimeLatentPreparationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.rolling_forcing_denoising import (
    RollingForcingDenoisingStage,
    load_rolling_forcing_generator_checkpoint,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def initialize_rolling_window_modules(
    pipeline: ComposedPipelineBase,
    server_args: ServerArgs,
) -> None:
    """Install the DMD scheduler and load the configured generator weights."""
    pcfg = server_args.pipeline_config
    pipeline.modules["scheduler"] = SelfForcingFlowMatchScheduler(
        num_inference_steps=1000,
        shift=pcfg.flow_shift,
        sigma_min=0.0,
        extra_one_step=True,
    )

    transformer = pipeline.get_module("transformer")
    if transformer is None:
        if server_args.disagg_role in (RoleType.MONOLITHIC, RoleType.DENOISER):
            raise RuntimeError("Rolling-window denoiser has no transformer module")
        return

    checkpoint_path = pcfg.rolling_forcing_checkpoint_path
    if not checkpoint_path:
        raise ValueError(
            "Rolling-window generation requires a DMD generator checkpoint. "
            "Set pipeline_config.rolling_forcing_checkpoint_path."
        )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"DMD generator checkpoint not found: {checkpoint_path}"
        )
    load_rolling_forcing_generator_checkpoint(
        transformer,
        checkpoint_path,
        use_ema=pcfg.rolling_forcing_use_ema,
    )


class WanRollingWindowDenoisingStage(
    CausalDMDRealtimeStageMixin,
    RollingForcingDenoisingStage,
):
    """Run or advance a mixed-noise rolling-window frontier."""

    def _get_causal_dmd_scheduler(self, batch: Req, server_args: ServerArgs):
        del server_args
        scheduler = batch.scheduler
        if scheduler is None:
            raise ValueError(
                "Rolling-window generation requires prepared DMD timesteps. "
                "Ensure DMDTimestepPreparationStage runs before denoising."
            )
        return scheduler

    def _prepare_causal_dmd_timesteps(
        self,
        batch: Req,
        server_args: ServerArgs,
        scheduler,
        device: torch.device,
    ) -> torch.Tensor:
        del server_args, scheduler
        if batch.timesteps is None:
            raise ValueError("Rolling-window request has no DMD timesteps")
        return batch.timesteps.to(device)

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        del server_args
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.with_dims(1)])
        result.add_check("scheduler", batch.scheduler, V.not_none)
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        return result


class WanRollingForcingPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "WanRollingForcingPipeline"
    is_video_pipeline = True
    pipeline_config_cls = RollingForcingWanT2V480PConfig
    sampling_params_cls = RollingForcingWanT2V480PSamplingParams

    _required_config_modules: ClassVar[list[str]] = [
        "text_encoder",
        "tokenizer",
        "vae",
        "transformer",
        "scheduler",
    ]

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        initialize_rolling_window_modules(self, server_args)

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_stage_factory(
            RoleType.ENCODER,
            RealtimeInputValidationStage,
            "RealtimeInputValidationStage",
        )
        self.add_stage_factory(
            RoleType.ENCODER,
            lambda: RealtimeTextEncodingStage(
                text_encoders=[self.get_module("text_encoder")],
                tokenizers=[self.get_module("tokenizer")],
            ),
            "RealtimeTextEncodingStage",
        )
        self.add_stage_factory(
            RoleType.ENCODER,
            lambda: DMDTimestepPreparationStage(self.get_module("scheduler")),
            "DMDTimestepPreparationStage",
        )
        self.add_stage_factory(
            RoleType.ENCODER,
            lambda: RollingForcingRealtimeLatentPreparationStage(
                scheduler=self.get_module("scheduler"),
                transformer=self.get_module("transformer", None),
            ),
            "RollingForcingRealtimeLatentPreparationStage",
        )
        self.add_stage_factory(
            RoleType.DENOISER,
            lambda: WanRollingWindowDenoisingStage(
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
            ),
            "WanRollingWindowDenoisingStage",
        )
        self.add_stage_factory(
            RoleType.DECODER,
            lambda: CausalVaeDecodingStage(
                vae=self.get_module("vae"),
                pipeline=self,
            ),
            "CausalVaeDecodingStage",
        )


class WanWaveForcingPipeline(WanRollingForcingPipeline):
    """Single-GPU Wave Forcing on the shared rolling-window stage graph."""

    pipeline_name = "WanWaveForcingPipeline"
    pipeline_config_cls = WaveForcingWanT2V480PConfig
    sampling_params_cls = WaveForcingWanT2V480PSamplingParams


EntryClass = [WanRollingForcingPipeline, WanWaveForcingPipeline]
