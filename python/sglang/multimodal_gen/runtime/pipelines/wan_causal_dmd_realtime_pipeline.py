# SPDX-License-Identifier: Apache-2.0
"""Self-Forcing Wan causal DMD realtime pipeline.

One request denoises one causal chunk. The DiT KV / cross-attention caches and the
causal VAE decoder cache live on the ``RealtimeSession``, so consecutive chunk
requests continue the same video instead of restarting it. ``WanCausalDMDPipeline``
remains the one-shot whole-video path.
"""

from __future__ import annotations

import torch
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    SelfForcingWanRealtimeConfig,
)
from sglang.multimodal_gen.configs.sample.wan import (
    SelfForcingWanRealtimeSamplingParams,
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
from sglang.multimodal_gen.runtime.pipelines_core.stages.causal_denoising import (
    CausalDMDDenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime import (
    CausalDMDRealtimeStageMixin,
    CausalVaeDecodingStage,
    RealtimeChunkLatentPreparationStage,
    RealtimeInputValidationStage,
    RealtimeTextEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class WanCausalDMDRealtimeDenoisingStage(
    CausalDMDRealtimeStageMixin,
    CausalDMDDenoisingStage,
):
    """Per-chunk causal DMD denoising against session-resident caches."""

    def _get_causal_dmd_scheduler(self, batch: Req, server_args: ServerArgs):
        scheduler = batch.scheduler
        assert scheduler is not None, (
            "Wan causal DMD realtime denoising requires prepared DMD timesteps. "
            "Ensure DMDTimestepPreparationStage runs before this stage."
        )
        return scheduler

    def _prepare_causal_dmd_timesteps(
        self,
        batch: Req,
        server_args: ServerArgs,
        scheduler,
        device: torch.device,
    ) -> torch.Tensor:
        # Warping the DMD schedule is session-static; recomputing it per chunk would
        # re-log and re-index the 1000-step scheduler on every request.
        timesteps = batch.timesteps
        assert timesteps is not None
        return timesteps.to(device)

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.with_dims(1)])
        result.add_check("scheduler", batch.scheduler, V.not_none)
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        return result


class WanCausalDMDRealtimePipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "WanCausalDMDRealtimePipeline"
    is_video_pipeline = True
    # Must be the realtime config so get_realtime_model_adapter() resolves the
    # Self-Forcing adapter (the realtime registry keys on SelfForcingWanRealtimeConfig).
    pipeline_config_cls = SelfForcingWanRealtimeConfig
    sampling_params_cls = SelfForcingWanRealtimeSamplingParams

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "vae",
        "transformer",
        "scheduler",
    ]

    def initialize_pipeline(self, server_args: ServerArgs):
        # The checkpoint's own scheduler is a sampler for 50-step inference; causal DMD
        # needs the 1000-step flow-match schedule that warp_denoising_step indexes into.
        self.modules["scheduler"] = SelfForcingFlowMatchScheduler(
            num_inference_steps=1000,
            shift=server_args.pipeline_config.flow_shift,
            sigma_min=0.0,
            extra_one_step=True,
        )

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
            lambda: RealtimeChunkLatentPreparationStage(
                scheduler=self.get_module("scheduler"),
                transformer=self.get_module("transformer"),
            ),
            "RealtimeChunkLatentPreparationStage",
        )
        self.add_stage_factory(
            RoleType.DENOISER,
            lambda: WanCausalDMDRealtimeDenoisingStage(
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
            ),
            "WanCausalDMDRealtimeDenoisingStage",
        )
        self.add_stage_factory(
            RoleType.DECODER,
            lambda: CausalVaeDecodingStage(
                vae=self.get_module("vae"),
                pipeline=self,
            ),
            "CausalVaeDecodingStage",
        )


EntryClass = WanCausalDMDRealtimePipeline
