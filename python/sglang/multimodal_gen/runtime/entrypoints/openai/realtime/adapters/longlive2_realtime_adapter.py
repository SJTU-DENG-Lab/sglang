# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.causal_prompt_realtime_adapter import (
    CausalPromptRealtimeAdapter,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_adapter import (
    RealtimeChunkInputs,
    save_realtime_first_frame,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.longlive2 import (
    LONG_LIVE2_DEFAULT_SCENE_CUT_PREFIX,
    LONG_LIVE2_REALTIME_SCENE_CUT_CONDITION,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
        GenerateSession,
    )


class LongLive2RealtimeAdapter(CausalPromptRealtimeAdapter):
    model_label = "LongLive2"

    async def on_init(
        self,
        session: GenerateSession,
        request: RealtimeVideoGenerationsRequest,
    ) -> None:
        await super().on_init(session, request)
        if request.guidance_scale not in (None, 1.0):
            raise ValueError("LongLive2 realtime generation currently requires CFG=1")
        await save_realtime_first_frame(session, request)

    def _build_chunk_inputs(
        self,
        prompt: str,
        *,
        prompt_changed: bool,
    ) -> RealtimeChunkInputs:
        if not prompt_changed:
            return RealtimeChunkInputs(prompt=prompt)
        return RealtimeChunkInputs(
            prompt=LONG_LIVE2_DEFAULT_SCENE_CUT_PREFIX + prompt,
            condition_inputs={LONG_LIVE2_REALTIME_SCENE_CUT_CONDITION: True},
        )
