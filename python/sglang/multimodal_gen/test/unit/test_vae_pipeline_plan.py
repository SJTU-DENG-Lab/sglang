# SPDX-License-Identifier: Apache-2.0
import itertools
import math

import pytest
from sglang.multimodal_gen.runtime.models.vaes.pipeline.plan import (
    balanced_partition,
    load_profile,
    save_profile,
)
from sglang.multimodal_gen.runtime.models.vaes.pipeline.protocol import Admission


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


def test_profile_signature_and_corruption(tmp_path):
    path = tmp_path / "profile.json"
    save_profile(path, {"shape": [1, 16, 3, 60, 104]}, {"unit_ms": [1, 2]})
    assert load_profile(path, {"shape": [1, 16, 3, 60, 104]}) == {"unit_ms": [1, 2]}
    assert load_profile(path, {"shape": [1, 16, 3, 90, 160]}) is None
    path.write_text(path.read_text().replace("2\n", "9\n"))
    assert load_profile(path, {"shape": [1, 16, 3, 60, 104]}) is None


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
