# SPDX-License-Identifier: Apache-2.0
"""CUDA-independent contiguous partition planning and profile persistence."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA_VERSION = 1


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class PartitionPlan:
    cuts: tuple[int, ...]
    stage_ms: tuple[float, ...]

    @property
    def digest(self) -> str:
        return digest(asdict(self))

    def validate(self, num_units: int, stages: int) -> None:
        if (
            len(self.cuts) != stages + 1
            or self.cuts[0] != 0
            or self.cuts[-1] != num_units
            or any(a >= b for a, b in zip(self.cuts, self.cuts[1:]))
            or len(self.stage_ms) != stages
        ):
            raise ValueError("Invalid non-empty VAE pipeline partition")
        if any(not math.isfinite(t) or t < 0 for t in self.stage_ms):
            raise ValueError("Invalid stage latency")


def balanced_partition(
    unit_ms: list[float],
    stages: int,
    boundary_ms: list[list[float]] | None = None,
    prelude_ms: float = 0.0,
    epilogue_ms: float = 0.0,
) -> PartitionPlan:
    """Minimize maximum compute + pinned work + outgoing transfer per stage.

    boundary_ms[s][i] is the cost of sending unit i-1's output on edge s.
    Result return to rank zero is included in epilogue_ms by the profiler.
    """
    n = len(unit_ms)
    if not 1 <= stages <= n:
        raise ValueError(f"VAE stages must be in [1, {n}], got {stages}")
    edges = (
        boundary_ms
        if boundary_ms is not None
        else [[0.0] * (n + 1) for _ in range(stages - 1)]
    )
    if len(edges) != stages - 1 or any(len(row) != n + 1 for row in edges):
        raise ValueError("Boundary costs must have shape (stages-1, units+1)")
    values = (
        list(unit_ms) + [prelude_ms, epilogue_ms] + [x for row in edges for x in row]
    )
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Profile costs must be finite and nonnegative")
    prefix = [0.0]
    for t in unit_ms:
        prefix.append(prefix[-1] + t)

    def cost(s, j, i):
        return (
            prefix[i]
            - prefix[j]
            + (prelude_ms if s == 0 else 0.0)
            + (epilogue_ms if s == stages - 1 else edges[s][i])
        )

    dp = [[math.inf] * (n + 1) for _ in range(stages + 1)]
    prev = [[-1] * (n + 1) for _ in range(stages + 1)]
    dp[0][0] = 0.0
    for k in range(1, stages + 1):
        for i in range(k, n - (stages - k) + 1):
            for j in range(k - 1, i):
                candidate = max(dp[k - 1][j], cost(k - 1, j, i))
                if candidate < dp[k][i]:
                    dp[k][i], prev[k][i] = candidate, j
    cuts = [n]
    i = n
    for k in range(stages, 0, -1):
        i = prev[k][i]
        cuts.append(i)
    cuts.reverse()
    plan = PartitionPlan(
        tuple(cuts), tuple(cost(s, cuts[s], cuts[s + 1]) for s in range(stages))
    )
    plan.validate(n, stages)
    return plan


def save_profile(path: Path, key: dict, profile: dict) -> None:
    payload = {"version": SCHEMA_VERSION, "key": key, "profile": profile}
    payload["digest"] = digest(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    import os

    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def load_profile(path: Path, key: dict) -> dict | None:
    try:
        payload = json.loads(path.read_text())
        checksum = payload.pop("digest")
        if (
            payload["version"] != SCHEMA_VERSION
            or payload["key"] != key
            or digest(payload) != checksum
        ):
            return None
        return payload["profile"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
