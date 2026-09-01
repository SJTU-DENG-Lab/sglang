# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.causal_prompt_realtime_adapter import (
    CausalPromptRealtimeAdapter,
)


class WanSelfForcingRealtimeAdapter(CausalPromptRealtimeAdapter):
    """Prompt-driven realtime adapter for Self-Forcing Wan causal DMD."""

    model_label = "Self-Forcing Wan"
