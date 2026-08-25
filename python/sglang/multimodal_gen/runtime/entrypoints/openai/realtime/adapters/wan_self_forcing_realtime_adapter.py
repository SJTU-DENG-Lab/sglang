# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_adapter import (
    BaseRealtimeModelAdapter,
    RealtimeChunkInputs,
    build_realtime_sampling_params,
)
from sglang.multimodal_gen.runtime.realtime.states import (
    RealtimePromptControlState,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
        GenerateSession,
        RealtimeChunkContext,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


class WanSelfForcingRealtimeAdapter(BaseRealtimeModelAdapter):
    """Realtime adapter for Self-Forcing Wan causal DMD text-to-video.

    Text-to-video has no per-frame control stream: a session carries a prompt that
    the client may replace between chunks, and nothing else. Everything causal
    (KV cache, VAE cache, chunk ordering) is handled by the pipeline stages against
    the worker-side ``RealtimeSession``.
    """

    def create_state(self) -> RealtimePromptControlState:
        return RealtimePromptControlState()

    def _state(self, session: GenerateSession) -> RealtimePromptControlState:
        state = session.adapter_state
        if not isinstance(state, RealtimePromptControlState):
            raise TypeError(
                "Wan Self-Forcing realtime adapter state is not initialized"
            )
        return state

    async def on_init(
        self,
        session: GenerateSession,
        request: RealtimeVideoGenerationsRequest,
    ) -> None:
        if not request.prompt:
            raise ValueError("Self-Forcing Wan realtime generation requires a prompt")

    def ingest_event(
        self,
        session: GenerateSession,
        event: RealtimeEvent,
    ) -> str:
        if event.kind != "prompt":
            raise ValueError(f"unsupported event kind: {event.kind}")
        state = self._state(session)
        prompt = state.validate_prompt_payload(event.payload)
        state.receive_prompt(prompt, event_id=event.event_id)
        return f"kind=prompt, prompt_len={len(prompt)}"

    def sample_chunk_inputs(
        self,
        session: GenerateSession,
        server_args: ServerArgs,
        chunk: RealtimeChunkContext,
        chunk_size: int,
    ) -> RealtimeChunkInputs:
        request = session.request
        if request is None:
            raise ValueError("realtime request is not initialized")

        state = self._state(session)
        if chunk.index > 0 and state.has_prompt():
            # A prompt swap only invalidates the text cache; the causal KV cache keeps
            # rolling, so the video continues from the frames already generated.
            request.prompt = state.sample_prompt()
        return RealtimeChunkInputs(prompt=request.prompt)

    def build_sampling_params(
        self,
        session: GenerateSession,
        server_args: ServerArgs,
        chunk: RealtimeChunkContext,
        chunk_inputs: RealtimeChunkInputs,
        chunk_size: int,
    ) -> Any:
        request = session.request
        if request is None:
            raise ValueError("realtime request is not initialized")

        return build_realtime_sampling_params(
            chunk.request_id,
            request=request,
            chunk_inputs=chunk_inputs,
            num_frames=self._chunk_num_frames(
                server_args=server_args,
                chunk_size=chunk_size,
            ),
            num_inference_steps=self._num_denoising_steps(request, server_args),
            chunk_size=chunk_size,
        )

    @staticmethod
    def _chunk_num_frames(*, server_args: ServerArgs, chunk_size: int) -> int:
        """Pixel frames one causal chunk decodes to."""
        temporal_ratio = int(
            server_args.pipeline_config.vae_config.arch_config.temporal_compression_ratio
        )
        return (chunk_size - 1) * temporal_ratio + 1

    @staticmethod
    def _num_denoising_steps(
        request: RealtimeVideoGenerationsRequest,
        server_args: ServerArgs,
    ) -> int:
        # The distilled DMD schedule is fixed by the checkpoint, not by the request.
        dmd_denoising_steps = server_args.pipeline_config.dmd_denoising_steps
        if dmd_denoising_steps:
            return len(dmd_denoising_steps)
        return request.num_inference_steps

    def get_realtime_event_id(self, session: GenerateSession) -> int | None:
        return self._state(session).latest_sampled_event_id

    def clear_state(self, session: GenerateSession) -> None:
        state = session.adapter_state
        if isinstance(state, RealtimePromptControlState):
            state.clear()
