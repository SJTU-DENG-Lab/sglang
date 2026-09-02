# SPDX-License-Identifier: Apache-2.0
"""Realtime deployment profile for the unified Wan Rolling Forcing pipeline."""

from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    RollingForcingWanRealtimeConfig,
    WaveForcingWanRealtimeConfig,
)
from sglang.multimodal_gen.configs.sample.wan import (
    RollingForcingWanRealtimeSamplingParams,
    WaveForcingWanRealtimeSamplingParams,
)
from sglang.multimodal_gen.runtime.pipelines.wan_rolling_forcing_pipeline import (
    WanRollingForcingPipeline,
    WanWaveForcingPipeline,
)


class WanRollingForcingRealtimePipeline(WanRollingForcingPipeline):
    """Compatibility entry point with a realtime-optimized deployment config."""

    pipeline_name = "WanRollingForcingRealtimePipeline"
    pipeline_config_cls = RollingForcingWanRealtimeConfig
    sampling_params_cls = RollingForcingWanRealtimeSamplingParams


class WanWaveForcingRealtimePipeline(WanWaveForcingPipeline):
    """Realtime deployment profile for single-GPU Wave Forcing."""

    pipeline_name = "WanWaveForcingRealtimePipeline"
    pipeline_config_cls = WaveForcingWanRealtimeConfig
    sampling_params_cls = WaveForcingWanRealtimeSamplingParams


EntryClass = [WanRollingForcingRealtimePipeline, WanWaveForcingRealtimePipeline]
