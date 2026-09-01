# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.causal_prompt_realtime_adapter import (
    CausalPromptRealtimeAdapter,
)


class WanRollingForcingRealtimeAdapter(CausalPromptRealtimeAdapter):
    """Prompt-driven realtime adapter for Rolling Forcing Wan."""

    model_label = "Rolling Forcing Wan"
