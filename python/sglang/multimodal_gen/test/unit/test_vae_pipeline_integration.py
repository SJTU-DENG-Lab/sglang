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
