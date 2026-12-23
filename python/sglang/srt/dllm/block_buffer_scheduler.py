"""Pure block-chunk (PP) scheduler scaffold for Block Buffer sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .block_buffer_session import BlockBufferSession
from .chunk_policy import PrefillChunkPolicy, allocate_block_chunks


@dataclass(frozen=True)
class RoundPlan:
    decode_blocks: dict[str, int]
    prefill_blocks: int


class BlockBufferScheduler:
    """Request-level scheduler around BlockBufferSession.

    The dummy-block-buffer mode runs the whole per-request window; the PP
    block-chunk mode uses ``decode_blocks`` per request to decide how many
    runnable blocks fit in this round.
    """

    def __init__(self, prefill_policy: PrefillChunkPolicy | None = None) -> None:
        self.sessions: dict[str, BlockBufferSession] = {}
        self.paused: set[str] = set()
        self.prefill_policy = prefill_policy

    def add_request(self, request_id: str, session: BlockBufferSession) -> None:
        if request_id in self.sessions:
            raise ValueError(f"duplicate request_id {request_id}")
        self.sessions[request_id] = session

    def pause(self, request_id: str) -> None:
        if request_id not in self.sessions:
            raise KeyError(request_id)
        self.paused.add(request_id)

    def resume(self, request_id: str) -> None:
        self.paused.discard(request_id)

    def remove_request(self, request_id: str) -> BlockBufferSession | None:
        self.paused.discard(request_id)
        return self.sessions.pop(request_id, None)

    @staticmethod
    def runnable_blocks(session: BlockBufferSession) -> int:
        blocks = len(session.active_block_ids) + len(session.to_cache_block_ids)
        if blocks == 0 and session.buffer.num_dummy > 0:
            return 1
        return blocks

    def plan_round(
        self,
        *,
        block_budget: int,
        max_blocks_per_request: int,
        waiting_prefill_blocks: int = 0,
        last_step_ms: float | None = None,
        target_step_ms: float | None = None,
    ) -> RoundPlan:
        if block_budget < 0:
            raise ValueError("block_budget must be non-negative")
        prefill_blocks = 0
        if (
            self.prefill_policy is not None
            and waiting_prefill_blocks > 0
            and target_step_ms is not None
        ):
            prefill_blocks = self.prefill_policy.select(
                waiting_blocks=waiting_prefill_blocks,
                last_step_ms=last_step_ms,
                target_step_ms=target_step_ms,
            )
            prefill_blocks = min(prefill_blocks, block_budget)

        runnable = {
            request_id: (
                0
                if request_id in self.paused
                else self.runnable_blocks(session)
            )
            for request_id, session in self.sessions.items()
        }
        decode_budget = block_budget - prefill_blocks
        decode_blocks = allocate_block_chunks(
            runnable,
            block_budget=decode_budget,
            max_blocks_per_request=max_blocks_per_request,
        )
        return RoundPlan(
            decode_blocks=decode_blocks,
            prefill_blocks=prefill_blocks,
        )

    def active_request_ids(self) -> Iterable[str]:
        return (
            request_id
            for request_id in self.sessions
            if request_id not in self.paused
        )


__all__ = ["BlockBufferScheduler", "RoundPlan"]
