"""Fixed-capacity block buffer FSM for block-diffusion serving.

The buffer mirrors Diffulex's Block Buffer semantics without depending on
PyTorch or SGLang runtime objects.  A request owns ``buffer_size`` ordered
slots; token storage stays in the request and is referenced by absolute
half-open positions ``[start, end)``.

Commit protocol (two phases):

1. Sampling marks a complete front block ``ACTIVE -> TO_CACHE``; its KV is not
   written yet.
2. On the next forward the ``TO_CACHE`` block participates in the query and
   writes its final K/V.  ``commit_written_to_cache`` then retires it
   (``TO_CACHE -> IN_CACHE``), pops the front slot, and appends a DUMMY slot.

Status layout inside the buffer is always ``TO_CACHE* ACTIVE* DUMMY*``.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class BlockStatus(str, enum.Enum):
    DUMMY = "dummy"
    ACTIVE = "active"
    TO_CACHE = "to_cache"
    IN_CACHE = "in_cache"


@dataclass
class BufferBlock:
    block_id: int
    start: int
    end: int
    block_size: int
    status: BlockStatus
    editable_start: int = 0
    commit_ready: bool = False
    progress: float = 0.0
    stability: float = 1.0

    @property
    def is_dummy(self) -> bool:
        return self.status == BlockStatus.DUMMY

    @property
    def is_active(self) -> bool:
        return self.status == BlockStatus.ACTIVE

    @property
    def is_to_cache(self) -> bool:
        return self.status == BlockStatus.TO_CACHE

    @property
    def is_in_cache(self) -> bool:
        return self.status == BlockStatus.IN_CACHE

    @property
    def num_tokens(self) -> int:
        return self.end - self.start


class DllmBlockBuffer:
    """Per-request sliding block buffer state machine."""

    def __init__(
        self,
        block_size: int,
        buffer_size: int,
        *,
        add_block_threshold: float = 0.5,
        token_stability_threshold: float = 0.5,
        max_to_cache_shadow_slots: int = 0,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if buffer_size <= 0:
            raise ValueError(f"buffer_size must be positive, got {buffer_size}")
        if max_to_cache_shadow_slots < 0:
            raise ValueError(
                f"max_to_cache_shadow_slots must be non-negative, got {max_to_cache_shadow_slots}"
            )
        self.block_size = int(block_size)
        self.buffer_size = int(buffer_size)
        self.add_block_threshold = float(add_block_threshold)
        self.token_stability_threshold = float(token_stability_threshold)
        self.max_to_cache_shadow_slots = int(max_to_cache_shadow_slots)
        self.blocks: list[BufferBlock] = []
        self.initialized = False

    @classmethod
    def from_prompt(
        cls,
        block_size: int,
        buffer_size: int,
        prompt_len: int,
        *,
        tail_is_active: bool = False,
        tail_editable_start: int | None = None,
        add_block_threshold: float = 0.5,
        token_stability_threshold: float = 0.5,
        max_to_cache_shadow_slots: int = 0,
        exact_prompt_prefill: bool = False,
    ) -> DllmBlockBuffer:
        buf = cls(
            block_size,
            buffer_size,
            add_block_threshold=add_block_threshold,
            token_stability_threshold=token_stability_threshold,
            max_to_cache_shadow_slots=max_to_cache_shadow_slots,
        )
        buf.initialize_from_prompt(
            prompt_len,
            tail_is_active=tail_is_active,
            tail_editable_start=tail_editable_start,
            exact_prompt_prefill=exact_prompt_prefill,
        )
        return buf

    def initialize_from_prompt(
        self,
        prompt_len: int,
        *,
        tail_is_active: bool = False,
        tail_editable_start: int | None = None,
        exact_prompt_prefill: bool = False,
    ) -> None:
        if prompt_len < 0:
            raise ValueError(f"prompt_len must be non-negative, got {prompt_len}")
        block_size = self.block_size
        if exact_prompt_prefill:
            # Official Clover-35B causal prefill covers the entire [0, prompt_len)
            # prompt (even when prompt_len < block_size or unaligned); every
            # diffusion block starts cleanly at prompt_len with editable_start=0.
            blocks: list[BufferBlock] = []
            next_start = prompt_len
            while len(blocks) < self.buffer_size:
                blocks.append(
                    BufferBlock(
                        block_id=next_start // block_size,
                        start=next_start,
                        end=next_start + block_size,
                        block_size=block_size,
                        status=BlockStatus.DUMMY,
                    )
                )
                next_start += block_size
            self.blocks = blocks
            self.initialized = True
            self._check_invariants()
            return
        padded_len = ((prompt_len + block_size - 1) // block_size) * block_size
        remainder = prompt_len % block_size

        blocks: list[BufferBlock] = []
        if remainder:
            # The last prompt block is padded with masks and stays editable.
            tail_start = padded_len - block_size
            blocks.append(
                BufferBlock(
                    block_id=tail_start // block_size,
                    start=tail_start,
                    end=padded_len,
                    block_size=block_size,
                    status=BlockStatus.ACTIVE,
                    editable_start=remainder,
                )
            )
            next_start = padded_len
        elif tail_is_active:
            if prompt_len < block_size:
                raise ValueError(
                    "tail_is_active requires prompt_len >= block_size when aligned"
                )
            tail_start = prompt_len - block_size
            editable = 0 if tail_editable_start is None else int(tail_editable_start)
            if not 0 <= editable <= block_size:
                raise ValueError(f"tail_editable_start out of range: {editable}")
            blocks.append(
                BufferBlock(
                    block_id=tail_start // block_size,
                    start=tail_start,
                    end=prompt_len,
                    block_size=block_size,
                    status=BlockStatus.ACTIVE,
                    editable_start=editable,
                )
            )
            next_start = prompt_len
        else:
            next_start = padded_len

        while len(blocks) < self.buffer_size:
            blocks.append(
                BufferBlock(
                    block_id=next_start // block_size,
                    start=next_start,
                    end=next_start + block_size,
                    block_size=block_size,
                    status=BlockStatus.DUMMY,
                )
            )
            next_start += block_size

        if len(blocks) != self.buffer_size:
            raise AssertionError("buffer construction produced wrong slot count")
        if tail_editable_start is not None and remainder and tail_editable_start != remainder:
            raise ValueError(
                "tail_editable_start is only valid for aligned prompts; "
                f"prompt remainder is {remainder}"
            )
        self.blocks = blocks
        self.initialized = True
        self._check_invariants()

    @property
    def query_len(self) -> int:
        return self.buffer_size * self.block_size

    @property
    def prefix_len(self) -> int:
        """Absolute start of the buffer; all earlier tokens are cached prefix."""
        return self.blocks[0].start

    @property
    def buffer_end(self) -> int:
        return self.blocks[-1].end

    @property
    def dummy_block_indices(self) -> tuple[int, ...]:
        return tuple(i for i, b in enumerate(self.blocks) if b.is_dummy)

    @property
    def active_block_indices(self) -> tuple[int, ...]:
        return tuple(i for i, b in enumerate(self.blocks) if b.is_active)

    @property
    def to_cache_block_indices(self) -> tuple[int, ...]:
        return tuple(i for i, b in enumerate(self.blocks) if b.is_to_cache)

    @property
    def num_active(self) -> int:
        return sum(block.is_active for block in self.blocks)

    @property
    def num_dummy(self) -> int:
        return sum(block.is_dummy for block in self.blocks)

    def build_query(
        self,
        tokens_by_slot: dict[int, list[int]] | None = None,
        *,
        dummy_token_id: int,
    ) -> tuple[list[int], list[int]]:
        """Return flattened query token ids and absolute positions for a forward.

        DUMMY slots use ``dummy_token_id`` placeholders; the caller must mask
        them with ``attention_mask()`` and ignore their outputs.
        """
        tokens_by_slot = tokens_by_slot or {}
        input_ids: list[int] = []
        positions: list[int] = []
        for slot, block in enumerate(self.blocks):
            if block.is_dummy:
                ids = [int(dummy_token_id)] * block.block_size
            else:
                ids = [int(tok) for tok in tokens_by_slot[slot]]
                if len(ids) != block.block_size:
                    raise ValueError(
                        f"slot {slot} expected {block.block_size} tokens, got {len(ids)}"
                    )
            input_ids.extend(ids)
            positions.extend(range(block.start, block.end))
        return input_ids, positions

    def attention_mask(self) -> list[list[bool]]:
        from .block_causal import block_causal_mask

        return block_causal_mask(
            self.block_size,
            self.prefix_len,
            self.query_len,
            dummy_blocks=self.dummy_block_indices,
        )

    def get(self, block_id: int) -> BufferBlock:
        for block in self.blocks:
            if block.block_id == block_id:
                return block
        raise KeyError(f"unknown block_id {block_id}")

    def activate_next(self) -> BufferBlock | None:
        for block in self.blocks:
            if block.is_dummy:
                block.status = BlockStatus.ACTIVE
                block.commit_ready = False
                block.editable_start = 0
                block.progress = 0.0
                block.stability = 1.0
                self._check_invariants()
                return block
        return None

    def update_block(
        self,
        block_id: int,
        *,
        progress: float | None = None,
        stability: float | None = None,
        commit_ready: bool | None = None,
    ) -> BufferBlock:
        block = self.get(block_id)
        if block.is_dummy or block.is_to_cache:
            raise ValueError(f"cannot update block {block_id} in state {block.status}")
        if progress is not None:
            if not 0.0 <= progress <= 1.0:
                raise ValueError(f"progress must be in [0, 1], got {progress}")
            block.progress = float(progress)
        if stability is not None:
            if not 0.0 <= stability <= 1.0:
                raise ValueError(f"stability must be in [0, 1], got {stability}")
            block.stability = float(stability)
        if commit_ready is not None:
            block.commit_ready = bool(commit_ready)
        self._check_invariants()
        return block

    def invalidate_commit_ready(self, block_id: int) -> None:
        block = self.get(block_id)
        if block.is_active:
            block.commit_ready = False

    def should_activate_next_ignoring_dummy(self) -> bool:
        """Readiness check ignoring whether a DUMMY slot currently exists."""
        active = [b for b in self.blocks if b.is_active]
        if not active:
            return True
        last = active[-1]
        return (
            last.progress >= self.add_block_threshold
            and last.stability >= self.token_stability_threshold
        )

    def should_activate_next(self) -> bool:
        """Conservative readiness check based on the last active block."""
        active = [b for b in self.blocks if b.is_active]
        if not active or not any(b.is_dummy for b in self.blocks):
            return False
        last = active[-1]
        return (
            last.progress >= self.add_block_threshold
            and last.stability >= self.token_stability_threshold
        )

    def admit_early_behind_to_cache(
        self,
        *,
        max_active: int,
        max_block_end: int | None = None,
    ) -> BufferBlock | None:
        """Cache-Store Pipelined Early Admission behind an in-flight TO_CACHE block.

        Once a leading TO_CACHE block has been launched into PP stage L0, the
        next ACTIVE block may enter on the very next tick (stage-by-stage FIFO
        guarantees zero KV/GDN hazard). Temporarily expands ``len(self.blocks)``
        by up to ``min(num_to_cache, max_to_cache_shadow_slots)`` while keeping
        ``num_active <= max_active``.
        """
        if self.max_to_cache_shadow_slots <= 0:
            return None
        num_tc = len(self.to_cache_block_indices)
        if num_tc <= 0:
            return None
        if self.num_active >= max_active:
            return None
        if not self.should_activate_next_ignoring_dummy():
            return None
        if any(b.is_dummy for b in self.blocks):
            return self.activate_next()
        max_slots = self.buffer_size + min(num_tc, self.max_to_cache_shadow_slots)
        if len(self.blocks) >= max_slots:
            return None
        next_start = self.blocks[-1].end
        next_end = next_start + self.block_size
        if max_block_end is not None and next_end > max_block_end:
            return None
        blk = BufferBlock(
            block_id=next_start // self.block_size,
            start=next_start,
            end=next_end,
            block_size=self.block_size,
            status=BlockStatus.ACTIVE,
            editable_start=0,
            commit_ready=False,
            progress=0.0,
            stability=1.0,
        )
        self.blocks.append(blk)
        self._check_invariants()
        return blk

    def try_activate_next(self) -> BufferBlock | None:
        if not self.should_activate_next():
            return None
        return self.activate_next()

    def prepare_to_cache(self) -> list[int]:
        """Phase 1: mark front-ready ACTIVE blocks as TO_CACHE (no KV yet)."""
        marked: list[int] = []
        for block in self.blocks:
            if block.is_to_cache:
                continue
            if block.is_active and block.commit_ready and block.progress >= 1.0:
                block.status = BlockStatus.TO_CACHE
                marked.append(block.block_id)
                continue
            break
        self._check_invariants()
        return marked

    def commit_written_to_cache(self, written_block_ids: set[int] | frozenset[int]) -> list[BufferBlock]:
        """Phase 2: retire leading TO_CACHE blocks whose KV was written."""
        written = {int(i) for i in written_block_ids}
        committed: list[BufferBlock] = []
        while self.blocks and self.blocks[0].is_to_cache:
            front = self.blocks[0]
            if front.block_id not in written:
                break
            front.status = BlockStatus.IN_CACHE
            self.blocks.pop(0)
            committed.append(front)
            if len(self.blocks) < self.buffer_size:
                prev_end = self.blocks[-1].end if self.blocks else front.end
                self.blocks.append(
                    BufferBlock(
                        block_id=prev_end // self.block_size,
                        start=prev_end,
                        end=prev_end + self.block_size,
                        block_size=self.block_size,
                        status=BlockStatus.DUMMY,
                    )
                )
        self._check_invariants()
        return committed

    def _check_invariants(self) -> None:
        num_tc = sum(1 for b in self.blocks if b.is_to_cache)
        max_slots = self.buffer_size + min(num_tc, self.max_to_cache_shadow_slots)
        if not (self.buffer_size <= len(self.blocks) <= max_slots):
            raise AssertionError(
                f"expected slot count in [{self.buffer_size}, {max_slots}], "
                f"got {len(self.blocks)}"
            )
        seen_active = False
        seen_dummy = False
        for slot, block in enumerate(self.blocks):
            expected_start = self.blocks[0].start + slot * self.block_size
            if block.start != expected_start or block.end != expected_start + self.block_size:
                raise AssertionError(
                    f"non-contiguous buffer slot {slot}: {block.start}..{block.end}, "
                    f"expected {expected_start}..{expected_start + self.block_size}"
                )
            if block.block_id != block.start // self.block_size:
                raise AssertionError(f"block_id mismatch at slot {slot}")
            if block.is_in_cache:
                raise AssertionError("IN_CACHE blocks must be retired from the buffer")
            if block.is_to_cache:
                if seen_active or seen_dummy:
                    raise AssertionError("TO_CACHE must form a leading prefix")
                if not block.commit_ready:
                    raise AssertionError("TO_CACHE block must remain commit_ready")
            elif block.is_active:
                if seen_dummy:
                    raise AssertionError("ACTIVE block cannot follow DUMMY")
                seen_active = True
            elif block.is_dummy:
                if block.commit_ready:
                    raise AssertionError("DUMMY block cannot be commit_ready")
                seen_dummy = True
            else:
                raise AssertionError(f"unexpected block status {block.status}")


__all__ = [
    "BlockStatus",
    "BufferBlock",
    "DllmBlockBuffer",
]
