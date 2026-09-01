# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
import torch
from sglang.multimodal_gen.configs.pipeline_configs.longlive2 import (
    LongLive2T2VConfig,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.longlive2_realtime_adapter import (
    LongLive2RealtimeAdapter,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
    GenerateSession,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    get_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.pipelines.longlive2_pipeline import (
    LongLive2Pipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.longlive2 import (
    LONG_LIVE2_DEFAULT_SCENE_CUT_PREFIX,
    LONG_LIVE2_REALTIME_SCENE_CUT_CONDITION,
    LongLive2CausalDenoisingStage,
)


def _server_args():
    return SimpleNamespace(pipeline_config=LongLive2T2VConfig())


def _adapter_session():
    adapter = LongLive2RealtimeAdapter()
    session = GenerateSession()
    session.set_adapter(adapter)
    request = RealtimeVideoGenerationsRequest(
        type="init",
        prompt="a sunrise over the ocean",
        guidance_scale=1.0,
    )
    session.set_request(request)
    asyncio.run(adapter.on_init(session, request))
    return adapter, session


def test_longlive2_encoder_role_builds_without_transformer():
    pipeline = LongLive2Pipeline.__new__(LongLive2Pipeline)
    pipeline.modules = {
        "text_encoder": object(),
        "tokenizer": object(),
        "vae": object(),
        "scheduler": object(),
    }
    pipeline._disagg_role = RoleType.ENCODER
    pipeline._stages = []
    pipeline._stage_name_mapping = {}

    pipeline.create_pipeline_stages(SimpleNamespace())

    assert list(pipeline._stage_name_mapping) == [
        "InputValidationStage",
        "LongLive2TextEncodingStage",
        "LongLive2ImageVAEEncodingStage",
        "LongLive2LatentPreparationStage",
    ]
    assert all(stage.role_affinity == RoleType.ENCODER for stage in pipeline.stages)


def test_longlive2_adapter_is_registered():
    adapter = get_realtime_model_adapter(_server_args())
    assert isinstance(adapter, LongLive2RealtimeAdapter)


def test_longlive2_prompt_change_marks_a_scene_cut():
    adapter, session = _adapter_session()
    server_args = _server_args()
    first_chunk = session.new_chunk()
    chunk_size = adapter.get_chunk_size(session, server_args, first_chunk)

    first = adapter.sample_chunk_inputs(
        session,
        server_args,
        first_chunk,
        chunk_size,
    )
    assert first.prompt == "a sunrise over the ocean"
    assert first.condition_inputs == {}
    session.generate_chunk_completed()

    adapter.ingest_event(
        session,
        RealtimeEvent(
            type="event",
            kind="prompt",
            payload="a storm reaches the coast",
            event_id=5,
        ),
    )
    second = adapter.sample_chunk_inputs(
        session,
        server_args,
        session.new_chunk(),
        chunk_size,
    )

    assert second.prompt == (
        LONG_LIVE2_DEFAULT_SCENE_CUT_PREFIX + "a storm reaches the coast"
    )
    assert second.condition_inputs == {LONG_LIVE2_REALTIME_SCENE_CUT_CONDITION: True}
    assert adapter.get_realtime_event_id(session) == 5


def test_longlive2_realtime_rejects_cfg():
    adapter = LongLive2RealtimeAdapter()
    session = GenerateSession()
    session.set_adapter(adapter)
    request = RealtimeVideoGenerationsRequest(
        type="init",
        prompt="a city street",
        guidance_scale=3.0,
    )
    session.set_request(request)

    with pytest.raises(ValueError, match="requires CFG=1"):
        asyncio.run(adapter.on_init(session, request))


def test_longlive2_realtime_uses_position_derived_noise():
    stage = LongLive2CausalDenoisingStage.__new__(LongLive2CausalDenoisingStage)
    batch = SimpleNamespace(
        session=None,
        realtime_session_id="session-1",
        realtime_chunk_size=3,
        seeds=[17],
        generator=None,
    )

    actual = stage._chunk_noise_generator(
        batch,
        device=torch.device("cpu"),
        start_frame=6,
    )
    expected = stage._derived_chunk_noise_generator(
        batch,
        device=torch.device("cpu"),
        start_frame=6,
    )

    assert torch.equal(
        torch.randn(4, generator=actual),
        torch.randn(4, generator=expected),
    )


def test_longlive2_realtime_enables_global_sink_cache():
    stage = LongLive2CausalDenoisingStage.__new__(LongLive2CausalDenoisingStage)
    stage.sink_size = 2
    stage.num_token_per_frame = 4
    batch = SimpleNamespace(
        session=None,
        realtime_session_id="session-1",
        realtime_chunk_size=3,
        multi_shot_sink=True,
    )

    assert stage._causal_kv_cache_kwargs_for_batch(batch) == {"global_sink_tokens": 8}
