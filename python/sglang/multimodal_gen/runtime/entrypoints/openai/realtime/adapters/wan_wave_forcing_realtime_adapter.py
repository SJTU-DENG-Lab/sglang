# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.causal_prompt_realtime_adapter import (
    CausalPromptRealtimeAdapter,
)


class WanWaveForcingRealtimeAdapter(CausalPromptRealtimeAdapter):
    """Prompt-driven realtime adapter for Wave Forcing Wan."""

    model_label = "Wave Forcing Wan"
