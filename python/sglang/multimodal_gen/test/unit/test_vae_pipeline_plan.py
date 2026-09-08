# SPDX-License-Identifier: Apache-2.0
import itertools
import math

import pytest

from sglang.multimodal_gen.runtime.managers.vae_pipeline.plan import (
    balanced_partition,
)
from sglang.multimodal_gen.runtime.managers.vae_pipeline.request_state import Admission


@pytest.mark.parametrize("stages", [1, 2, 3, 4])
def test_plan_matches_exhaustive_search_with_link_costs(stages):
    costs = [1, 8, 2, 7, 3, 1]
    links = [[0, 2 + s, 11, 1, 6, 2, 0] for s in range(stages - 1)]
    plan = balanced_partition(costs, stages, links, 3, 5)
    best = math.inf
    for middle in itertools.combinations(range(1, len(costs)), stages - 1):
        cuts = (0, *middle, len(costs))
        times = [
            sum(costs[cuts[s] : cuts[s + 1]])
            + (3 if s == 0 else 0)
            + (5 if s == stages - 1 else links[s][cuts[s + 1]])
            for s in range(stages)
        ]
        best = min(best, max(times))
    assert max(plan.stage_ms) == best
    plan.validate(len(costs), stages)


@pytest.mark.parametrize(
    "costs,stages", [([], 1), ([1], 0), ([1], 2), ([float("nan")], 1), ([-1], 1)]
)
def test_invalid_plans_rejected(costs, stages):
    with pytest.raises(ValueError):
        balanced_partition(costs, stages)


def test_capacity_retry_does_not_advance_session():
    state = Admission(2)
    a = state.accept("s", "a", 0)
    b = state.accept("s", "b", 1)
    assert state.accept("s", "c", 2) is None
    assert state.next_chunk == 2
    assert state.complete(a)
    assert not state.complete(a)
    c = state.accept("s", "c", 2)
    assert c.chunk_idx == 2
    assert state.complete(b) and state.complete(c)


def test_order_reset_and_drain():
    state = Admission(2)
    with pytest.raises(ValueError):
        state.accept("s", "missing", 1)
    a = state.accept("s", "a", 0)
    for sid, rid, idx in [
        ("s", "a", 1),
        ("s", "skip", 2),
        ("other", "b", 0),
        ("s", "reset", 0),
    ]:
        with pytest.raises(ValueError):
            state.accept(sid, rid, idx)
    key = state.begin_drain("s")
    with pytest.raises(ValueError):
        state.accept("s", "b", 1)
    with pytest.raises(RuntimeError):
        state.finish_drain(*key)
    state.complete(a)
    state.finish_drain(*key)
    b = state.accept("s", "b", 0)
    assert b.epoch > a.epoch
    assert not state.complete(a)
    assert state.fail("peer failed") == [b]
    with pytest.raises(RuntimeError, match="peer failed"):
        state.accept("s", "c", 1)


def _stub_startup_measurements(monkeypatch, stages):
    from types import SimpleNamespace

    import torch

    from sglang.multimodal_gen.runtime.managers.vae_pipeline import profiler

    calls = {"units": [], "transfers": []}
    last_transfer = [None]
    adapter = SimpleNamespace(units=[SimpleNamespace(name=n) for n in ("a", "b", "c")])
    shapes = [
        [1, 16, 1, 2, 2],
        [1, 8, 1, 2, 2],
        [1, 4, 2, 2, 2],
        [1, 3, 4, 2, 2],
    ]

    def measure_units(model, shape, device, *, input_dtype):
        calls["units"].append((model, shape, device, input_dtype))
        scale = float(len(calls["units"]))
        return {
            "names": [unit.name for unit in model.units],
            "unit_ms": [scale, 2 * scale, 3 * scale],
            "prelude_ms": 0.1,
            "epilogue_ms": 0.2,
            "shapes": {"first": shapes, "steady": shapes},
        }

    def measure_transfer(src, dst, group, shape, dtype, rank, device):
        calls["transfers"].append((src, dst, group, shape, dtype))
        last_transfer[0] = len(calls["transfers"]) / 100
        return last_transfer[0] if rank == src else None

    def broadcast(packet, *, src, group):
        if packet[0] is None:
            assert src != 0
            packet[0] = last_transfer[0]

    def gather(names, name, *, group):
        names[:] = [name] * stages

    monkeypatch.setattr(profiler, "measure_units", measure_units)
    monkeypatch.setattr(profiler, "measure_transfer", measure_transfer)
    monkeypatch.setattr(profiler.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(profiler.dist, "all_gather_object", gather)
    monkeypatch.setattr(
        profiler.current_platform, "get_device_name", lambda index: "GPU-A"
    )
    kwargs = dict(
        adapter=adapter,
        shape=(1, 16, 3, 8, 8),
        dtype=torch.bfloat16,
        rank=0,
        size=stages,
        groups=("metadata", [f"edge-{i}" for i in range(stages - 1)], "result"),
        device=torch.device("cuda:0"),
        input_dtype=torch.float16,
    )
    return profiler, kwargs, calls


@pytest.mark.parametrize("stages", [1, 2])
def test_each_startup_uses_fresh_compute_and_link_measurements(monkeypatch, stages):
    import torch

    profiler, kwargs, calls = _stub_startup_measurements(monkeypatch, stages)
    first_plan, first = profiler.prepare_plan(**kwargs)
    second_plan, second = profiler.prepare_plan(**kwargs)

    assert len(calls["units"]) == 2
    assert first["unit_ms"] == [1.0, 2.0, 3.0]
    assert second["unit_ms"] == [2.0, 4.0, 6.0]
    assert first_plan.digest != second_plan.digest
    assert all(call[-1] == torch.float16 for call in calls["units"])
    assert len(calls["transfers"]) == 2 * ((stages - 1) * 2 + int(stages > 1))
    if stages == 1:
        assert second["boundary_ms"] == [] and second["return_ms"] == 0.0
    else:
        transfers = calls["transfers"][:3]
        assert [call[:3] for call in transfers] == [
            (0, 1, "edge-0"),
            (0, 1, "edge-0"),
            (1, 0, "result"),
        ]
        assert [call[-1] for call in transfers] == [
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
        ]


def test_heterogeneous_gpus_rejected_before_measurement(monkeypatch):
    profiler, kwargs, calls = _stub_startup_measurements(monkeypatch, 2)

    def gather(names, name, *, group):
        names[:] = ["GPU-A", "GPU-B"]

    monkeypatch.setattr(profiler.dist, "all_gather_object", gather)
    with pytest.raises(ValueError, match="homogeneous GPUs"):
        profiler.prepare_plan(**kwargs)
    assert calls == {"units": [], "transfers": []}


def test_startup_rejects_a_different_partition_digest(monkeypatch):
    profiler, kwargs, _ = _stub_startup_measurements(monkeypatch, 2)
    original_broadcast = profiler.dist.broadcast_object_list

    def broadcast(packet, **kwargs):
        original_broadcast(packet, **kwargs)
        if isinstance(packet[0], dict) and "cuts" in packet[0]:
            packet[0]["stage_ms"] = [value + 1 for value in packet[0]["stage_ms"]]

    monkeypatch.setattr(profiler.dist, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="partition digest"):
        profiler.prepare_plan(**kwargs)
