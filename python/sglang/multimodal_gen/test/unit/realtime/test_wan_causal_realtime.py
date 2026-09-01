# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
import torch
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    SelfForcingWanRealtimeConfig,
    SelfForcingWanT2V480PConfig,
)
from sglang.multimodal_gen.configs.quantization.qvg_kv import QVGKVQuantArgs
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.wan_self_forcing_realtime_adapter import (
    WanSelfForcingRealtimeAdapter,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
    GenerateSession,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    get_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.pipelines.wan_causal_dmd_realtime_pipeline import (
    WanCausalDMDRealtimeDenoisingStage,
    WanCausalDMDRealtimePipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.causal_denoising import (
    CausalDMDDenoisingStage,
    CausalDMDForwardContext,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.latent_preparation import (
    RealtimeChunkLatentPreparationStage,
)
from sglang.multimodal_gen.runtime.realtime.session import (
    RealtimeSession,
)
from sglang.multimodal_gen.runtime.realtime.states import RealtimePromptControlState

NUM_TRANSFORMER_BLOCKS = 2
NUM_TOKEN_PER_FRAME = 4
CHUNK_LATENT_FRAMES = 3


def _make_realtime_stage() -> CausalDMDDenoisingStage:
    """A CausalDMDDenoisingStage with just the attributes the realtime path reads."""
    stage = CausalDMDDenoisingStage.__new__(CausalDMDDenoisingStage)
    stage.causal_kv_cache = None
    stage.crossattn_cache = None
    stage.num_transformer_blocks = NUM_TRANSFORMER_BLOCKS
    stage.num_frames_per_block = CHUNK_LATENT_FRAMES
    stage.num_token_per_frame = NUM_TOKEN_PER_FRAME
    stage.local_attn_size = -1
    stage.sliding_window_num_frames = 6
    stage.sink_size = 0
    stage.transformer = SimpleNamespace(num_attention_heads=1, attention_head_dim=2)
    return stage


def test_encoder_role_builds_only_encoder_stages_without_transformer_or_vae():
    pipeline = WanCausalDMDRealtimePipeline.__new__(WanCausalDMDRealtimePipeline)
    pipeline.modules = {
        "text_encoder": object(),
        "tokenizer": object(),
        "scheduler": object(),
    }
    pipeline._disagg_role = RoleType.ENCODER
    pipeline._stages = []
    pipeline._stage_name_mapping = {}

    pipeline.create_pipeline_stages(SimpleNamespace())

    assert [stage.__class__.__name__ for stage in pipeline.stages] == [
        "RealtimeInputValidationStage",
        "RealtimeTextEncodingStage",
        "DMDTimestepPreparationStage",
        "RealtimeChunkLatentPreparationStage",
    ]
    assert all(stage.role_affinity == RoleType.ENCODER for stage in pipeline.stages)


def _make_server_args() -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_quant_config=QVGKVQuantArgs(),
        pipeline_config=SimpleNamespace(
            realtime_causal_sink_size=None,
            realtime_causal_kv_cache_num_frames=None,
            text_encoder_configs=(
                SimpleNamespace(arch_config=SimpleNamespace(text_len=8)),
            ),
        ),
    )


def _make_forward_context(latents: torch.Tensor) -> CausalDMDForwardContext:
    b, c, t, h, w = latents.shape
    return CausalDMDForwardContext(
        target_dtype=torch.float32,
        autocast_enabled=False,
        device=torch.device("cpu"),
        scheduler=object(),
        timesteps=torch.tensor([1000, 750, 500, 250]),
        latents=latents,
        prompt_embeds=None,
        image_kwargs={},
        pos_cond_kwargs={},
        batch_size=b,
        channels=c,
        num_frames=t,
        height=h,
        width=w,
    )


def _make_chunk_batch(*, session: RealtimeSession | None, block_idx: int):
    return SimpleNamespace(
        session=session,
        block_idx=block_idx,
        condition_inputs={},
        latents=None,
        raw_latent_shape=None,
    )


def _drive_realtime_chunks(
    stage: CausalDMDDenoisingStage,
    server_args,
    *,
    session: RealtimeSession | None,
    num_chunks: int,
    start_block_idx: int = 0,
) -> list[int]:
    """Run forward_realtime_chunk num_chunks times; return the start frame per chunk."""
    latents = torch.zeros(1, 2, CHUNK_LATENT_FRAMES, 2, 2)
    observed_start_frames: list[int] = []

    def fake_denoise(batch, server_args, *, ctx, cache_ctx, chunk_latents, **kwargs):
        observed_start_frames.append(cache_ctx.current_start_frame)
        # The generic T2V path must feed the chunk through untouched.
        assert kwargs["prepare_model_input"](chunk_latents) is chunk_latents
        assert kwargs["prepare_context_input"](chunk_latents) is chunk_latents
        return chunk_latents + 1

    stage._prepare_causal_dmd_forward_context = lambda batch, server_args: (
        _make_forward_context(latents)
    )
    stage._denoise_realtime_causal_chunk = fake_denoise

    for offset in range(num_chunks):
        batch = _make_chunk_batch(session=session, block_idx=start_block_idx + offset)
        stage.forward_realtime_chunk(batch, server_args)
        assert batch.raw_latent_shape == latents.shape

    return observed_start_frames


def test_realtime_chunks_advance_session_cache_monotonically():
    stage = _make_realtime_stage()
    session = RealtimeSession()

    start_frames = _drive_realtime_chunks(
        stage,
        _make_server_args(),
        session=session,
        num_chunks=4,
    )

    assert start_frames == [0, 3, 6, 9]


def test_realtime_first_chunk_rebuilds_session_cache():
    stage = _make_realtime_stage()
    session = RealtimeSession()
    server_args = _make_server_args()

    _drive_realtime_chunks(stage, server_args, session=session, num_chunks=3)
    from sglang.multimodal_gen.runtime.realtime.states import (
        get_realtime_causal_dit_state,
    )

    cache_state = get_realtime_causal_dit_state(session)
    assert cache_state.chunk_idx == 3
    assert cache_state.current_chunk_start_frame == 9
    kv_cache_before = cache_state.kv_cache

    # A fresh block_idx == 0 on the same session means the client restarted the video.
    start_frames = _drive_realtime_chunks(
        stage,
        server_args,
        session=session,
        num_chunks=1,
    )

    assert start_frames == [0]
    assert cache_state.chunk_idx == 1
    assert cache_state.kv_cache is not kv_cache_before


def test_realtime_chunk_without_session_does_not_persist_state():
    stage = _make_realtime_stage()

    # block_idx > 0 with no session: state is per-request, so it always restarts at 0.
    start_frames = _drive_realtime_chunks(
        stage,
        _make_server_args(),
        session=None,
        num_chunks=2,
        start_block_idx=5,
    )

    assert start_frames == [0, 0]


def _make_latent_prep_stage() -> RealtimeChunkLatentPreparationStage:
    stage = RealtimeChunkLatentPreparationStage.__new__(
        RealtimeChunkLatentPreparationStage
    )
    stage.scheduler = None
    stage.transformer = SimpleNamespace(
        config=SimpleNamespace(
            num_frames_per_block=CHUNK_LATENT_FRAMES, out_channels=16
        )
    )
    return stage


def test_t2v_realtime_latent_spec_derives_shape_from_height_width():
    stage = _make_latent_prep_stage()
    batch = SimpleNamespace(
        image_latent=None,
        realtime_chunk_size=CHUNK_LATENT_FRAMES,
        height=480,
        width=832,
        prompt_embeds=[torch.zeros(1, dtype=torch.bfloat16)],
    )
    server_args = SimpleNamespace(pipeline_config=SelfForcingWanRealtimeConfig())

    num_frames = stage.get_forward_latent_num_frames(batch, server_args)
    spec = stage.get_latent_preparation_spec(
        batch,
        server_args,
        batch_size=1,
        num_frames=num_frames,
        device="cpu",
    )

    assert num_frames == CHUNK_LATENT_FRAMES
    assert spec.shape == (1, 16, CHUNK_LATENT_FRAMES, 60, 104)
    # Without a condition latent the stage needs height/width from the request.
    assert stage.requires_batch_height_width(batch, server_args) is True


def test_i2v_realtime_latent_spec_still_follows_condition_latent():
    stage = _make_latent_prep_stage()
    condition_latent = torch.zeros(1, 36, 6, 30, 52)
    batch = SimpleNamespace(
        image_latent=condition_latent,
        realtime_chunk_size=CHUNK_LATENT_FRAMES,
        height=None,
        width=None,
    )
    server_args = SimpleNamespace(pipeline_config=SelfForcingWanRealtimeConfig())

    spec = stage.get_latent_preparation_spec(
        batch,
        server_args,
        batch_size=1,
        num_frames=CHUNK_LATENT_FRAMES,
        device="cpu",
    )

    assert spec.shape == (1, 16, CHUNK_LATENT_FRAMES, 30, 52)
    assert stage.requires_batch_height_width(batch, server_args) is False


def _make_adapter_session() -> tuple[WanSelfForcingRealtimeAdapter, GenerateSession]:
    adapter = WanSelfForcingRealtimeAdapter()
    session = GenerateSession()
    session.set_adapter(adapter)
    session.set_request(
        RealtimeVideoGenerationsRequest(
            type="init",
            prompt="a corgi running on a beach",
            size="832x480",
            max_chunks=32,
        )
    )
    return adapter, session


def _adapter_server_args() -> SimpleNamespace:
    pipeline_config = SelfForcingWanRealtimeConfig()
    return SimpleNamespace(pipeline_config=pipeline_config)


def test_adapter_is_registered_for_the_realtime_config_only():
    realtime = get_realtime_model_adapter(
        SimpleNamespace(pipeline_config=SelfForcingWanRealtimeConfig())
    )
    assert isinstance(realtime, WanSelfForcingRealtimeAdapter)

    with pytest.raises(ValueError):
        get_realtime_model_adapter(
            SimpleNamespace(pipeline_config=SelfForcingWanT2V480PConfig())
        )


def test_adapter_requires_a_prompt():
    adapter = WanSelfForcingRealtimeAdapter()
    session = GenerateSession()
    session.set_adapter(adapter)

    with pytest.raises(ValueError):
        asyncio.run(
            adapter.on_init(
                session,
                RealtimeVideoGenerationsRequest(type="init", prompt=""),
            )
        )


def test_adapter_chunk_size_and_frames_follow_the_causal_block():
    adapter, session = _make_adapter_session()
    server_args = _adapter_server_args()
    pipeline_config = server_args.pipeline_config
    chunk = session.new_chunk()

    chunk_size = adapter.get_chunk_size(session, server_args, chunk)
    assert chunk_size == pipeline_config.dit_config.arch_config.num_frames_per_block

    temporal_ratio = pipeline_config.vae_config.arch_config.temporal_compression_ratio
    assert (
        adapter._chunk_num_frames(server_args=server_args, chunk_size=chunk_size)
        == (chunk_size - 1) * temporal_ratio + 1
    )
    # The distilled schedule is fixed by the checkpoint, not by the request.
    assert adapter._num_denoising_steps(session.request, server_args) == len(
        pipeline_config.dmd_denoising_steps
    )


def test_adapter_swaps_prompt_only_after_the_first_chunk():
    adapter, session = _make_adapter_session()
    server_args = _adapter_server_args()

    adapter.ingest_event(
        session,
        RealtimeEvent(
            type="event", kind="prompt", payload="a husky in the snow", event_id=7
        ),
    )

    first = adapter.sample_chunk_inputs(session, server_args, session.new_chunk(), 3)
    assert first.prompt == "a corgi running on a beach"
    assert adapter.get_realtime_event_id(session) is None
    session.generate_chunk_completed()

    second = adapter.sample_chunk_inputs(session, server_args, session.new_chunk(), 3)
    assert second.prompt == "a husky in the snow"
    assert adapter.get_realtime_event_id(session) == 7
    session.generate_chunk_completed()

    # No further prompt event: the swapped prompt sticks.
    third = adapter.sample_chunk_inputs(session, server_args, session.new_chunk(), 3)
    assert third.prompt == "a husky in the snow"


def test_adapter_rejects_unknown_event_kinds():
    adapter, session = _make_adapter_session()

    with pytest.raises(ValueError):
        adapter.ingest_event(
            session,
            RealtimeEvent(
                type="event", kind="camera_actions", payload=[["w"]], event_id=1
            ),
        )


def test_adapter_clear_state_drops_pending_prompt():
    adapter, session = _make_adapter_session()
    adapter.ingest_event(
        session,
        RealtimeEvent(type="event", kind="prompt", payload="new prompt", event_id=3),
    )
    assert isinstance(session.adapter_state, RealtimePromptControlState)
    assert session.adapter_state.has_prompt()

    adapter.clear_state(session)

    assert not session.adapter_state.has_prompt()
    assert session.adapter_state.latest_sampled_event_id is None


def test_realtime_denoising_stage_uses_the_derived_generator():
    stage = WanCausalDMDRealtimeDenoisingStage.__new__(
        WanCausalDMDRealtimeDenoisingStage
    )
    device = torch.device("cpu")
    batch = SimpleNamespace(
        session=None,
        realtime_session_id="session-1",
        realtime_chunk_size=3,
        seeds=[7],
        generator=None,
    )

    from_seam = stage._chunk_noise_generator(batch, device=device, start_frame=9)
    from_helper = stage._derived_chunk_noise_generator(
        batch, device=device, start_frame=9
    )

    assert torch.equal(
        torch.randn(4, generator=from_seam), torch.randn(4, generator=from_helper)
    )
