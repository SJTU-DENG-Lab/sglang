# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
from sglang.multimodal_gen.runtime.pipelines_core.stages.rolling_forcing_denoising import (
    build_shared_timestep,
    compute_rolling_window_blocks,
    slice_window_timestep,
)


def test_compute_rolling_window_blocks_matches_reference():
    num_blocks = 7
    rolling_window_length_blocks = 5
    starts, ends, window_num = compute_rolling_window_blocks(
        num_blocks, rolling_window_length_blocks
    )
    assert window_num == num_blocks + rolling_window_length_blocks - 1
    assert len(starts) == window_num
    assert len(ends) == window_num

    expected_starts = [0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6]
    expected_ends = [0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6]
    assert starts == expected_starts
    assert ends == expected_ends


def test_build_shared_timestep_progressive_noise():
    denoising_step_list = torch.tensor([1000, 800, 600, 400, 200])
    shared = build_shared_timestep(
        denoising_step_list,
        batch_size=2,
        num_frame_per_block=3,
        rolling_window_length_blocks=5,
        device=torch.device("cpu"),
    )
    assert shared.shape == (2, 15)
    assert torch.all(shared[:, 0:3] == 200)
    assert torch.all(shared[:, 3:6] == 400)
    assert torch.all(shared[:, 12:15] == 1000)


def test_slice_window_timestep_edges():
    shared = build_shared_timestep(
        torch.tensor([1000, 800, 600, 400, 200]),
        batch_size=1,
        num_frame_per_block=3,
        rolling_window_length_blocks=5,
        device=torch.device("cpu"),
    )
    full = slice_window_timestep(
        shared,
        current_num_frames=15,
        current_start_frame=0,
        num_frames=21,
        rolling_window_length_blocks=5,
        num_frame_per_block=3,
    )
    assert torch.equal(full, shared)

    tail = slice_window_timestep(
        shared,
        current_num_frames=9,
        current_start_frame=12,
        num_frames=21,
        rolling_window_length_blocks=5,
        num_frame_per_block=3,
    )
    assert tail.shape == (1, 9)
    assert torch.equal(tail, shared[:, :9])


def test_rolling_forcing_config_uses_latent_frame_count():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        RollingForcingWanT2V480PConfig,
        WanT2V480PConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.latent_preparation import (
        LatentPreparationStage,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    rf_config = RollingForcingWanT2V480PConfig()
    assert rf_config.vae_config.use_temporal_scaling_frames is False

    vanilla_config = WanT2V480PConfig()
    assert vanilla_config.vae_config.use_temporal_scaling_frames is True

    server_args = ServerArgs(
        model_path="/data/ckpts/Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        pipeline_config=rf_config,
    )
    batch = Req(prompt="test", num_frames=81, height=480, width=832)
    latent_frames = LatentPreparationStage.adjust_video_length(
        LatentPreparationStage.__new__(LatentPreparationStage),
        batch,
        server_args,
    )
    assert latent_frames == 81


def test_rolling_forcing_config_uses_full_active_window_attention():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        RollingForcingWanT2V480PConfig,
    )

    rf_config = RollingForcingWanT2V480PConfig()
    arch = rf_config.dit_config.arch_config
    assert arch.sink_size == 3
    assert arch.num_frames_per_block == 3
    assert arch.sliding_window_num_frames == 21
    assert arch.active_window_attention_mode == "full_active_window"
    assert rf_config.dit_config.model_class_name_override == (
        "CausalWanTransformer3DModel"
    )


def test_wave_forcing_config_reuses_window_with_block_causal_attention():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        WaveForcingWanT2V480PConfig,
    )

    config = WaveForcingWanT2V480PConfig()
    arch = config.dit_config.arch_config

    assert config.dmd_denoising_steps == [1000, 750, 500, 250]
    assert arch.active_window_attention_mode == "block_causal"
    assert arch.num_frames_per_block == 3
    assert arch.sliding_window_num_frames == 21
    assert arch.sink_size == 3


def test_realtime_rolling_forcing_prepares_frontier_then_one_block():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        RollingForcingWanRealtimeConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.latent_preparation import (
        RollingForcingRealtimeLatentPreparationStage,
    )

    config = RollingForcingWanRealtimeConfig()
    server_args = SimpleNamespace(pipeline_config=config)
    stage = RollingForcingRealtimeLatentPreparationStage.__new__(
        RollingForcingRealtimeLatentPreparationStage
    )
    batch = SimpleNamespace(
        block_idx=0,
        realtime_chunk_size=3,
        session=object(),
        realtime_session_id="rf-test",
    )
    assert stage.get_forward_latent_num_frames(batch, server_args) == 15

    batch.block_idx = 1
    assert stage.get_forward_latent_num_frames(batch, server_args) == 3


def test_rolling_forcing_latent_preparation_preserves_one_shot_length():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        RollingForcingWanT2V480PConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.latent_preparation import (
        RollingForcingRealtimeLatentPreparationStage,
    )

    server_args = SimpleNamespace(pipeline_config=RollingForcingWanT2V480PConfig())
    stage = RollingForcingRealtimeLatentPreparationStage.__new__(
        RollingForcingRealtimeLatentPreparationStage
    )
    batch = Req(prompt="test", num_frames=81, height=480, width=832)

    assert stage.get_forward_latent_num_frames(batch, server_args) == 81


def test_realtime_pipeline_reuses_unified_stage_graph():
    from sglang.multimodal_gen.runtime.pipelines.wan_rolling_forcing_pipeline import (
        WanRollingForcingPipeline,
    )
    from sglang.multimodal_gen.runtime.pipelines.wan_rolling_forcing_realtime_pipeline import (
        WanRollingForcingRealtimePipeline,
    )

    assert issubclass(WanRollingForcingRealtimePipeline, WanRollingForcingPipeline)
    assert (
        WanRollingForcingRealtimePipeline.create_pipeline_stages
        is WanRollingForcingPipeline.create_pipeline_stages
    )


def test_wave_forcing_pipeline_reuses_rolling_window_stage_graph():
    from sglang.multimodal_gen.runtime.pipelines.wan_rolling_forcing_pipeline import (
        WanRollingForcingPipeline,
        WanWaveForcingPipeline,
    )
    from sglang.multimodal_gen.runtime.pipelines.wan_rolling_forcing_realtime_pipeline import (
        WanWaveForcingRealtimePipeline,
    )

    assert issubclass(WanWaveForcingPipeline, WanRollingForcingPipeline)
    assert (
        WanWaveForcingPipeline.create_pipeline_stages
        is WanRollingForcingPipeline.create_pipeline_stages
    )
    assert issubclass(WanWaveForcingRealtimePipeline, WanWaveForcingPipeline)
    assert (
        WanWaveForcingRealtimePipeline.create_pipeline_stages
        is WanRollingForcingPipeline.create_pipeline_stages
    )


def test_realtime_rolling_forcing_adapter_is_registered():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        RollingForcingWanRealtimeConfig,
        RollingForcingWanT2V480PConfig,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.wan_rolling_forcing_realtime_adapter import (
        WanRollingForcingRealtimeAdapter,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
        get_realtime_model_adapter,
    )

    for config in (
        RollingForcingWanT2V480PConfig(),
        RollingForcingWanRealtimeConfig(),
    ):
        server_args = SimpleNamespace(pipeline_config=config)
        adapter = get_realtime_model_adapter(server_args)
        assert isinstance(adapter, WanRollingForcingRealtimeAdapter)


def test_realtime_wave_forcing_adapter_is_registered():
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        WaveForcingWanRealtimeConfig,
        WaveForcingWanT2V480PConfig,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.wan_wave_forcing_realtime_adapter import (
        WanWaveForcingRealtimeAdapter,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
        get_realtime_model_adapter,
    )

    for config in (
        WaveForcingWanT2V480PConfig(),
        WaveForcingWanRealtimeConfig(),
    ):
        server_args = SimpleNamespace(pipeline_config=config)
        adapter = get_realtime_model_adapter(server_args)
        assert isinstance(adapter, WanWaveForcingRealtimeAdapter)


def test_realtime_window_emits_only_the_clean_head_block():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.rolling_forcing_denoising import (
        RollingForcingDenoisingStage,
    )

    class AddNoiseScheduler:
        @staticmethod
        def add_noise(sample, noise, timestep):
            del timestep
            return sample + noise

    stage = RollingForcingDenoisingStage.__new__(RollingForcingDenoisingStage)
    stage.num_frames_per_block = 1
    batch = SimpleNamespace(seeds=[17])
    denoised = torch.zeros(1, 2, 5, 1, 1)
    schedule = torch.tensor([1000, 800, 600, 400, 200])
    mixed_timestep = torch.tensor([[200, 400, 600, 800, 1000]])

    active_window, clean_block = stage._advance_realtime_noisy_window(
        batch,
        denoised_pred=denoised,
        current_timestep=mixed_timestep,
        denoising_step_list=schedule,
        scheduler=AddNoiseScheduler(),
        device=torch.device("cpu"),
        current_start_frame=0,
    )

    assert clean_block is not None
    assert clean_block.shape == (1, 2, 1, 1, 1)
    assert active_window.shape == (1, 2, 4, 1, 1)


def test_realtime_window_accepts_dense_attention_without_metadata():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.rolling_forcing_denoising import (
        _REALTIME_ACTIVE_WINDOW_KEY,
        RollingForcingDenoisingStage,
    )

    stage = RollingForcingDenoisingStage.__new__(RollingForcingDenoisingStage)
    stage.num_frames_per_block = 1
    stage.num_token_per_frame = 1

    latents = torch.arange(5, dtype=torch.float32).reshape(1, 1, 5, 1, 1)
    ctx = SimpleNamespace(
        latents=latents,
        timesteps=torch.tensor([1000, 800, 600, 400, 200]),
        batch_size=1,
        scheduler=object(),
        prompt_embeds=[],
        device=torch.device("cpu"),
        image_kwargs={},
        pos_cond_kwargs={},
        target_dtype=torch.float32,
        autocast_enabled=False,
    )
    cache_state = SimpleNamespace(runtime_cache={})
    cache_ctx = SimpleNamespace(
        cache_state=cache_state,
        kv_cache=[],
        crossattn_cache=[],
        current_start_frame=0,
        persist_state=True,
    )
    stage._prepare_causal_dmd_forward_context = lambda *_: ctx
    stage._prepare_realtime_causal_caches = lambda *_: cache_ctx

    def run_window(*_args, active_window, **_kwargs):
        if active_window.shape[2] < 5:
            return active_window, None, None
        return active_window[:, :, 1:], active_window[:, :, :1], None

    stage._run_realtime_window = run_window
    committed = {}
    stage._update_causal_context_cache = lambda *_args, **kwargs: committed.update(
        kwargs
    )
    stage._advance_realtime_causal_cache = lambda *_args, **_kwargs: None

    batch = SimpleNamespace(session=object(), block_idx=0)
    result = stage.forward_realtime_chunk(batch, SimpleNamespace())

    assert result.latents.shape == (1, 1, 1, 1, 1)
    assert committed["attn_metadata"] is None
    assert cache_state.runtime_cache[_REALTIME_ACTIVE_WINDOW_KEY].shape[2] == 4
