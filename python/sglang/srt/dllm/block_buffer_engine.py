"""Pure multi-request Block Buffer engine for control-plane simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from .block_buffer_scheduler import BlockBufferScheduler, RoundPlan
from .block_buffer_session import BlockBufferSession, BufferQuery


LogitsFn = Callable[[str, BufferQuery], Mapping[int, Sequence[Sequence[float]]]]


@dataclass
class EngineStats:
    rounds: int = 0
    committed_blocks: dict[str, int] = field(default_factory=dict)


class BlockBufferEngine:
    """Drives reference sessions through the block-chunk scheduler.

    A forward writes every slot that was TO_CACHE before the step; after the
    step those written blocks retire, while newly marked TO_CACHE blocks wait
    for the next round.
    """

    def __init__(
        self,
        scheduler: BlockBufferScheduler,
        *,
        block_size: int,
        buffer_size: int,
        mask_id: int,
    ) -> None:
        self.scheduler = scheduler
        self.block_size = int(block_size)
        self.buffer_size = int(buffer_size)
        self.mask_id = int(mask_id)
        self.stats = EngineStats()

    def submit(
        self,
        request_id: str,
        prompt_tokens: Sequence[int],
        **session_kwargs,
    ) -> BlockBufferSession:
        session = BlockBufferSession(
            block_size=self.block_size,
            buffer_size=self.buffer_size,
            mask_id=self.mask_id,
            prompt_tokens=prompt_tokens,
            **session_kwargs,
        )
        self.scheduler.add_request(request_id, session)
        self.stats.committed_blocks.setdefault(request_id, 0)
        return session

    def step_round(
        self,
        *,
        block_budget: int,
        max_blocks_per_request: int,
        logits_fn: LogitsFn,
        waiting_prefill_blocks: int = 0,
        last_step_ms: float | None = None,
        target_step_ms: float | None = None,
    ) -> tuple[RoundPlan, dict[str, list[list[int]]]]:
        plan = self.scheduler.plan_round(
            block_budget=block_budget,
            max_blocks_per_request=max_blocks_per_request,
            waiting_prefill_blocks=waiting_prefill_blocks,
            last_step_ms=last_step_ms,
            target_step_ms=target_step_ms,
        )
        committed_by_req: dict[str, list[list[int]]] = {}
        for request_id, allocation in plan.decode_blocks.items():
            if allocation <= 0:
                continue
            session = self.scheduler.sessions[request_id]
            to_cache_before = set(session.to_cache_block_ids)
            if not session.active_block_ids and not to_cache_before:
                if session.activate_next() is None:
                    continue
            query = session.snapshot()
            logits_by_slot = dict(logits_fn(request_id, query))
            result = session.step(logits_by_slot)
            committed = session.finish_forward(to_cache_before)
            if committed:
                committed_by_req[request_id] = committed
                self.stats.committed_blocks[request_id] = (
                    self.stats.committed_blocks.get(request_id, 0) + len(committed)
                )
            if not result.to_cache_block_ids and not session.active_block_ids:
                # Nothing runnable this round (e.g. an allocation was consumed
                # by a block that already finished).
                continue
        self.stats.rounds += 1
        return plan, committed_by_req


__all__ = ["BlockBufferEngine", "EngineStats", "LogitsFn"]
