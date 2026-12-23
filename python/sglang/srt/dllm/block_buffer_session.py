"""Pure-Python end-to-end session for the dummy Block Buffer control loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .block_buffer import BlockStatus, DllmBlockBuffer
from .block_buffer_step import (
    SlotJointThresholdState,
    apply_joint_threshold_to_buffer,
)


@dataclass(frozen=True)
class BufferQuery:
    input_ids: list[int]
    positions: list[int]
    attention_mask: list[list[bool]]
    dummy_block_indices: tuple[int, ...]
    active_block_ids: tuple[int, ...]
    to_cache_block_ids: tuple[int, ...]


@dataclass(frozen=True)
class BufferStepResult:
    done_by_slot: list[bool]
    to_cache_block_ids: tuple[int, ...]


class BlockBufferSession:
    """Reference control loop for one request using JointThreshold.

    This mirrors the target SGLang/SGLang runtime contract:
    step -> mark TO_CACHE -> next forward includes TO_CACHE -> retire/pop.
    """

    def __init__(
        self,
        *,
        block_size: int,
        buffer_size: int,
        mask_id: int,
        prompt_tokens: Sequence[int],
        threshold: float = 0.5,
        edit_threshold: float = 0.0,
        max_post_edit_steps: int = 16,
        penalty_lambda: float = 0.0,
    ) -> None:
        self.block_size = int(block_size)
        self.buffer_size = int(buffer_size)
        self.mask_id = int(mask_id)
        self.threshold = float(threshold)
        self.edit_threshold = float(edit_threshold)
        self.max_post_edit_steps = int(max_post_edit_steps)
        self.penalty_lambda = float(penalty_lambda)

        prompt = [int(t) for t in prompt_tokens]
        remainder = len(prompt) % self.block_size
        padded_len = (
            (len(prompt) + self.block_size - 1) // self.block_size
        ) * self.block_size
        padded_prompt = prompt + [self.mask_id] * (padded_len - len(prompt))
        if remainder:
            buffer_start = padded_len - self.block_size
            self.buffer = DllmBlockBuffer.from_prompt(
                self.block_size,
                self.buffer_size,
                len(prompt),
            )
            self.committed_tokens = padded_prompt[:buffer_start]
            first_tokens = padded_prompt[buffer_start:padded_len]
        else:
            self.buffer = DllmBlockBuffer.from_prompt(
                self.block_size,
                self.buffer_size,
                len(prompt),
            )
            self.committed_tokens = padded_prompt
            first_tokens = [self.mask_id] * self.block_size

        self.slot_tokens = [first_tokens]
        self.slot_states = [
            SlotJointThresholdState(
                prompt_mask=tuple(
                    i < remainder for i in range(self.block_size)
                )
            )
        ]
        while len(self.slot_tokens) < self.buffer_size:
            self.slot_tokens.append([self.mask_id] * self.block_size)
            self.slot_states.append(
                SlotJointThresholdState(
                    prompt_mask=(False,) * self.block_size
                )
            )

    @property
    def active_block_ids(self) -> tuple[int, ...]:
        return tuple(
            b.block_id for b in self.buffer.blocks if b.status == BlockStatus.ACTIVE
        )

    @property
    def to_cache_block_ids(self) -> tuple[int, ...]:
        return tuple(
            b.block_id for b in self.buffer.blocks if b.status == BlockStatus.TO_CACHE
        )

    @property
    def finished_tokens(self) -> list[int]:
        return list(self.committed_tokens)

    def is_dummy_slot(self, slot: int) -> bool:
        return self.buffer.blocks[slot].is_dummy

    def activate_next(self):
        block = self.buffer.activate_next()
        if block is None:
            return None
        slot = self.buffer.blocks.index(block)
        self.slot_tokens[slot] = [self.mask_id] * self.block_size
        self.slot_states[slot] = SlotJointThresholdState(
            prompt_mask=(False,) * self.block_size
        )
        return block

    def snapshot(self) -> BufferQuery:
        tokens_by_slot = {
            slot: self.slot_tokens[slot]
            for slot, block in enumerate(self.buffer.blocks)
            if not block.is_dummy
        }
        input_ids, positions = self.buffer.build_query(
            tokens_by_slot,
            dummy_token_id=self.mask_id,
        )
        return BufferQuery(
            input_ids=input_ids,
            positions=positions,
            attention_mask=self.buffer.attention_mask(),
            dummy_block_indices=self.buffer.dummy_block_indices,
            active_block_ids=self.active_block_ids,
            to_cache_block_ids=self.to_cache_block_ids,
        )

    def step(self, logits_by_slot: dict[int, Sequence[Sequence[float]]]) -> BufferStepResult:
        logits = []
        for slot in range(self.buffer_size):
            if slot in logits_by_slot:
                logits.append(logits_by_slot[slot])
            else:
                logits.append([[0.0] for _ in range(self.block_size)])
        updated_ids, updated_states, done = apply_joint_threshold_to_buffer(
            self.buffer,
            self.slot_tokens,
            logits,
            self.slot_states,
            mask_id=self.mask_id,
            threshold=self.threshold,
            edit_threshold=self.edit_threshold,
            max_post_edit_steps=self.max_post_edit_steps,
            penalty_lambda=self.penalty_lambda,
        )
        self.slot_tokens = updated_ids
        self.slot_states = updated_states
        marked = self.buffer.prepare_to_cache()
        return BufferStepResult(
            done_by_slot=done,
            to_cache_block_ids=tuple(marked),
        )

    def finish_forward(self, written_block_ids: set[int] | None = None) -> list[list[int]]:
        """Retire TO_CACHE blocks after their KV-writing forward."""
        if written_block_ids is None:
            written_block_ids = set(self.to_cache_block_ids)
        written = {int(i) for i in written_block_ids}
        committed_blocks = self.buffer.commit_written_to_cache(written)
        if not committed_blocks:
            return []
        committed_tokens: list[list[int]] = []
        for _ in committed_blocks:
            committed_tokens.append(list(self.slot_tokens[0]))
            self.committed_tokens.extend(self.slot_tokens[0])
            self.slot_tokens.pop(0)
            self.slot_states.pop(0)
            self.slot_tokens.append([self.mask_id] * self.block_size)
            self.slot_states.append(
                SlotJointThresholdState(
                    prompt_mask=(False,) * self.block_size
                )
            )
        return committed_tokens


__all__ = ["BlockBufferSession", "BufferQuery", "BufferStepResult"]
