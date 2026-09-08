# SPDX-License-Identifier: Apache-2.0
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.multimodal_gen.runtime.disaggregation import orchestrator
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.vae_pipeline.request_state import Admission
from sglang.multimodal_gen.runtime.managers.vae_pipeline.service import (
    VaePipelineService,
)
from sglang.multimodal_gen.runtime.server_args.vae_pipeline import (
    configure_parallelism,
)


def args(**overrides):
    values = {
        "enable_async_vae": True,
        "vae_pipeline_parallel_size": 3,
        "num_gpus": 3,
        "nnodes": 1,
        "disagg_role": RoleType.DECODER,
        "tp_size": None,
        "sp_degree": None,
        "dp_size": 1,
        "ulysses_degree": None,
        "ring_degree": None,
        "cfg_parallel_degree": None,
        "kv_gather_degree": None,
        "decoder_sp": None,
        "enable_cfg_parallel": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_pp_reserves_gpus_before_automatic_sp():
    config = args()
    configure_parallelism(config)
    assert (
        config.sp_degree,
        config.tp_size,
        config.dp_size,
        config.cfg_parallel_degree,
    ) == (1, 1, 1, 1)
    assert not config.enable_cfg_parallel
    assert not config.use_fsdp_inference


@pytest.mark.parametrize(
    "override",
    [
        {"sp_degree": 3},
        {"tp_size": 3},
        {"dp_size": 3},
        {"decoder_sp": 3},
        {"enable_cfg_parallel": True},
        {"num_gpus": 2},
        {"nnodes": 2},
        {"disagg_role": RoleType.DENOISER},
        {"enable_async_vae": False},
        {"vae_pipeline_parallel_size": 0},
    ],
)
def test_invalid_topologies_fail_before_worker_launch(override):
    with pytest.raises(ValueError):
        configure_parallelism(args(**override))


def test_disabled_feature_preserves_parallel_configuration():
    config = args(enable_async_vae=False, vae_pipeline_parallel_size=1, sp_degree=3)
    before = vars(config).copy()
    configure_parallelism(config)
    assert vars(config) == before


def test_stage_failure_completes_every_ticket_once():
    service = object.__new__(VaePipelineService)
    service.rank = 0
    service.failed = None
    service.failure_lock = threading.Lock()
    service.admission = Admission(4)
    tickets = [service.admission.accept("s", f"r{i}", i) for i in range(4)]
    service.drains = {("s", 1): threading.Event()}
    service.stopped = threading.Event()
    service.finished = threading.Event()
    events = []
    service.event_sink = lambda kind, data: events.append((kind, data))
    service._fail(RuntimeError("test failure"))
    service._fail(RuntimeError("duplicate failure"))
    completed = [data for kind, data in events if kind == "completed"]
    assert [event.ticket for event in completed] == tickets
    assert all("test failure" in event.error for event in completed)
    assert len([kind for kind, _ in events if kind == "failed"]) == 1
    assert service.admission.pending == {}
    assert service.finished.is_set()
    assert service.drains[("s", 1)].is_set()


def test_decoder_result_recycles_preallocation_and_credit_only_once(monkeypatch):
    server = object.__new__(orchestrator.DiffusionServer)
    record = SimpleNamespace(decoder_instance=0)
    records = {"r": record}
    server._tracker = SimpleNamespace(
        get=records.get,
        transition=Mock(),
        remove=lambda rid: records.pop(rid, None),
    )
    server._decoder_free_slots = [0]
    server._transfer_state = {"r": object()}
    server._recycle_prealloc_slot = Mock()
    server._pending = {"r": b"client"}
    server._lock = threading.Lock()
    server._frontend = SimpleNamespace(send_multipart=Mock())
    monkeypatch.setattr(
        orchestrator, "unpack_tensors", lambda *a, **kw: ({}, {"request_id": "r"})
    )
    frames = [json.dumps({"scalar_fields": {"request_id": "r"}}).encode()]
    server._handle_decoder_result_frames(frames)
    server._handle_decoder_result_frames(frames)
    assert server._decoder_free_slots == [1]
    server._recycle_prealloc_slot.assert_called_once()
    server._frontend.send_multipart.assert_called_once()


def test_cpu_rgb_tensors_pack_without_npu_extension():
    import torch

    from sglang.multimodal_gen.runtime.disaggregation.transport.codec import (
        pack_tensors,
        unpack_tensors,
    )

    original = torch.arange(36, dtype=torch.uint8).reshape(3, 3, 4)
    metadata, wrappers = pack_tensors({"rgb": [original]}, {"request_id": "r"})
    tensors, fields = unpack_tensors([metadata] + [bytes(w._view) for w in wrappers])
    assert fields["request_id"] == "r"
    assert torch.equal(tensors["rgb"][0], original)


def _receive_manager():
    from sglang.multimodal_gen.runtime.disaggregation.transport.manager import (
        DiffusionTransferManager,
    )

    slot = SimpleNamespace(offset=0, size=64)
    buffer = Mock(pool_data_ptr=4096, pool_size=1024)
    buffer.allocate.return_value = slot
    manager = DiffusionTransferManager(Mock(session_id="test"), buffer)
    return manager, buffer, slot


def test_receive_manager_frees_owned_storage_once():
    manager, buffer, slot = _receive_manager()
    manager.allocate_receive_slot("owned", 64)
    manager.free_receive_slot("unknown")
    buffer.free.assert_not_called()
    manager.free_receive_slot("owned")
    manager.free_receive_slot("owned")
    buffer.free.assert_called_once_with(slot)
    with pytest.raises(ValueError, match="no pending receive"):
        manager.load_tensors_async("owned", {})


def test_receive_manager_preserves_and_reuses_borrowed_storage():
    manager, buffer, slot = _receive_manager()
    for request_id in ("first", "second"):
        pending = manager.register_prealloc_as_receive(request_id, slot)
        assert pending.slot is slot
        manager.free_receive_slot(request_id)
        manager.free_receive_slot(request_id)
        with pytest.raises(ValueError, match="no pending receive"):
            manager.load_tensors_async(request_id, {})
    buffer.allocate.assert_not_called()
    buffer.free.assert_not_called()


def test_vae_input_release_waits_for_load_completion():
    from sglang.multimodal_gen.runtime.disaggregation.vae_decoder import release_input

    events = []
    manager = Mock()
    manager.free_receive_slot.side_effect = lambda request_id: events.append(
        ("release", request_id)
    )
    event = Mock()
    event.synchronize.side_effect = lambda: events.append("loaded")
    scheduler = SimpleNamespace(_transfer_manager=manager)
    release_input(scheduler, "request", load_event=event)
    assert events == ["loaded", ("release", "request")]


def test_decoder_profile_shape_and_input_dtype_use_configuration(monkeypatch):
    import torch

    from sglang.multimodal_gen.runtime.disaggregation import vae_decoder

    stage = object.__new__(vae_decoder.CausalVaeDecodingStage)
    vae = Mock()
    vae.to.return_value = vae
    vae.modules.return_value = []
    stage.vae = vae
    stage.load_model = Mock()
    pipeline = SimpleNamespace(stages=[stage], add_module=Mock())
    worker = SimpleNamespace(pipeline=pipeline, local_rank=0)
    config = SimpleNamespace(
        dit_config=SimpleNamespace(arch_config=SimpleNamespace(num_frames_per_block=2)),
        vae_config=SimpleNamespace(
            arch_config=SimpleNamespace(z_dim=16, spatial_compression_ratio=4)
        ),
        dit_precision="fp32",
    )
    server_args = SimpleNamespace(
        pipeline_config=config,
        warmup_resolutions=["96x64"],
        vae_pipeline_parallel_size=1,
        disagg_max_slots_per_instance=4,
        dist_timeout=60,
    )
    scheduler = SimpleNamespace(worker=worker, server_args=server_args, gpu_id=0)
    service = SimpleNamespace(shard=object())
    constructor = Mock(return_value=service)
    monkeypatch.setattr(vae_decoder, "VaePipelineService", constructor)
    monkeypatch.setattr(
        vae_decoder,
        "get_model_sampling_defaults",
        lambda args: SimpleNamespace(width=128, height=128),
    )
    monkeypatch.setattr(
        vae_decoder, "resolve_decode_precision", lambda *args: torch.bfloat16
    )

    vae_decoder.initialize_service(scheduler)

    kwargs = constructor.call_args.kwargs
    assert kwargs["shape"] == (1, 16, 2, 16, 24)
    assert kwargs["input_dtype"] == torch.float32
    assert kwargs["dtype"] == torch.bfloat16
    pipeline.add_module.assert_called_once_with("vae", service.shard)
    assert stage.vae is service.shard
    assert worker.vae_pipeline is scheduler._vae_service is service


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("borrowed", [False, True])
def test_scheduler_receive_paths_use_manager_ownership(prefetch, borrowed):
    from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
        SchedulerDisaggMixin,
    )

    manager, buffer, slot = _receive_manager()
    request = SimpleNamespace()
    api = SimpleNamespace(
        register_prealloc_as_receive=manager.register_prealloc_as_receive,
        load_tensors_async=lambda *args, **kwargs: ({}, None),
        free_receive_slot=Mock(wraps=manager.free_receive_slot),
    )
    scheduler = SimpleNamespace(
        _running=True,
        _disagg_role=RoleType.DECODER,
        _disagg_metrics=None,
        _preallocated_slots={1: slot},
        _transfer_manager=api,
        _transfer_stream=None,
        _build_disagg_req=lambda *args: request,
        _is_multi_rank=lambda: False,
        _disagg_decoder_compute=Mock(),
        _cleanup_disagg=Mock(),
        _consecutive_error_count=0,
        _max_consecutive_errors=1,
        worker=SimpleNamespace(local_rank=0),
        gpu_id=0,
    )
    if not borrowed:
        manager.allocate_receive_slot("r", 64)
    if prefetch:
        if borrowed:
            manager.register_prealloc_as_receive("r", slot)

        def receive_once(**kwargs):
            scheduler._running = False
            return "transfer_compute", (request, None, "r", 1 if borrowed else None)

        scheduler._compute_ready_queue = SimpleNamespace(get=receive_once)
        SchedulerDisaggMixin._disagg_prefetch_event_loop(scheduler, "decoder")
    else:
        SchedulerDisaggMixin._handle_transfer_ready(
            scheduler,
            {
                "request_id": "r",
                "manifest": {},
                "scalar_fields": {"_prealloc_slot_id": 1} if borrowed else {},
            },
        )

    api.free_receive_slot.assert_called_once_with("r")
    scheduler._disagg_decoder_compute.assert_called_once_with(request, "r")
    if borrowed:
        buffer.free.assert_not_called()
    else:
        buffer.free.assert_called_once_with(slot)
