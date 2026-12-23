"""Scheduling helpers for the dLLM block-chunk (PP) scheduler mode.

The first version is deliberately feedback-driven (no latency predictor):
prefill chooses a block count from the recent step latency and queue pressure,
and decode chunking packs runnable blocks under a per-round block budget.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PrefillChunkPolicy:
    min_blocks: int = 1
    max_blocks: int = 8
    initial_blocks: int = 1
    decrease_ratio: float = 1.08
    increase_ratio: float = 0.85

    def __post_init__(self) -> None:
        if self.min_blocks <= 0:
            raise ValueError("min_blocks must be positive")
        if self.max_blocks < self.min_blocks:
            raise ValueError("max_blocks must be >= min_blocks")
        if not self.min_blocks <= self.initial_blocks <= self.max_blocks:
            raise ValueError("initial_blocks must lie in [min_blocks, max_blocks]")
        if self.increase_ratio >= self.decrease_ratio:
            raise ValueError("increase_ratio must be below decrease_ratio")
        self._current_blocks = int(self.initial_blocks)

    @property
    def current_blocks(self) -> int:
        return self._current_blocks

    def select(
        self,
        *,
        waiting_blocks: int,
        last_step_ms: float | None,
        target_step_ms: float,
    ) -> int:
        if waiting_blocks <= 0:
            self._current_blocks = self.min_blocks
            return 0
        if target_step_ms <= 0:
            raise ValueError("target_step_ms must be positive")
        if last_step_ms is None:
            selected = min(self._current_blocks, self.max_blocks)
        elif last_step_ms > target_step_ms * self.decrease_ratio:
            selected = max(self.min_blocks, self._current_blocks // 2)
        elif (
            last_step_ms < target_step_ms * self.increase_ratio
            and waiting_blocks > self._current_blocks
        ):
            selected = min(self.max_blocks, self._current_blocks * 2)
        else:
            selected = self._current_blocks
        selected = max(self.min_blocks, min(selected, self.max_blocks, waiting_blocks))
        self._current_blocks = selected
        return selected


def allocate_block_chunks(
    runnable_blocks: dict[str, int],
    *,
    block_budget: int,
    max_blocks_per_request: int,
) -> dict[str, int]:
    """Allocate a per-round block budget across requests in caller order."""
    if block_budget < 0:
        raise ValueError("block_budget must be non-negative")
    if max_blocks_per_request <= 0:
        raise ValueError("max_blocks_per_request must be positive")
    remaining = int(block_budget)
    allocation: dict[str, int] = {}

    for request_id, available in runnable_blocks.items():
        available = int(available)
        if available <= 0 or remaining <= 0:
            allocation[request_id] = 0
            continue
        take = min(available, max_blocks_per_request, remaining)
        allocation[request_id] = take
        remaining -= take

    # Round-robin the remainder across requests that still have runnable blocks.
    while remaining > 0:
        progressed = False
        for request_id, available in runnable_blocks.items():
            if remaining <= 0:
                break
            available = int(available)
            current = allocation.get(request_id, 0)
            if current >= available or current >= max_blocks_per_request:
                continue
            allocation[request_id] = current + 1
            remaining -= 1
            progressed = True
        if not progressed:
            break
    return allocation


__all__ = ["PrefillChunkPolicy", "allocate_block_chunks"]
