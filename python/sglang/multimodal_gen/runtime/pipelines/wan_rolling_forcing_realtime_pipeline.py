# SPDX-License-Identifier: Apache-2.0
"""Realtime deployment profile for the unified Wan Rolling Forcing pipeline."""

from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    RollingForcingWanRealtimeConfig,
)
from sglang.multimodal_gen.configs.sample.wan import (
    RollingForcingWanRealtimeSamplingParams,
)
from sglang.multimodal_gen.runtime.pipelines.wan_rolling_forcing_pipeline import (
    WanRollingForcingPipeline,
)


class WanRollingForcingRealtimePipeline(WanRollingForcingPipeline):
    """Compatibility entry point with a realtime-optimized deployment config."""

    pipeline_name = "WanRollingForcingRealtimePipeline"
    pipeline_config_cls = RollingForcingWanRealtimeConfig
    sampling_params_cls = RollingForcingWanRealtimeSamplingParams


EntryClass = WanRollingForcingRealtimePipeline
