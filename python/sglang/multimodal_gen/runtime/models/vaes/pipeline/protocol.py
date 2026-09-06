# SPDX-License-Identifier: Apache-2.0
"""Request identity and single-session admission, independent of CUDA."""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class Ticket:
    session_id: str
    epoch: int
    request_id: str
    chunk_idx: int


class Admission:
    """Use the decoder's existing request capacity, never a second CLI limit."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("Decoder capacity must be positive")
        self.capacity = capacity
        self.session_id = None
        self.epoch = 0
        self.next_chunk = 0
        self.closing = False
        self.poisoned = None
        self.pending: dict[str, Ticket] = {}
        self.lock = threading.RLock()

    def accept(self, session_id: str, request_id: str, chunk_idx: int) -> Ticket | None:
        with self.lock:
            if self.poisoned:
                raise RuntimeError(self.poisoned)
            if (
                not isinstance(session_id, str)
                or not isinstance(request_id, str)
                or not session_id
                or not request_id
                or chunk_idx < 0
            ):
                raise ValueError(
                    "A causal VAE request needs session/request IDs and a nonnegative chunk index"
                )
            if request_id in self.pending:
                raise ValueError(f"Duplicate VAE request {request_id}")
            if self.closing:
                raise ValueError("VAE session is draining")
            if self.session_id not in (None, session_id):
                raise ValueError(
                    "Async VAE supports one active session; release it first"
                )
            restarting = chunk_idx == 0 and self.session_id is not None
            if restarting and self.pending:
                raise ValueError("Cannot reset a VAE session with pending chunks")
            if self.session_id is None and chunk_idx != 0:
                raise ValueError("A VAE session must start at chunk zero")
            if (
                self.session_id is not None
                and not restarting
                and chunk_idx != self.next_chunk
            ):
                raise ValueError(
                    f"Expected VAE chunk {self.next_chunk}, got {chunk_idx}"
                )
            if len(self.pending) >= self.capacity:
                return None
            if self.session_id is None or restarting:
                self.epoch += 1
                self.session_id = session_id
                self.next_chunk = 0
            ticket = Ticket(session_id, self.epoch, request_id, chunk_idx)
            self.pending[request_id] = ticket
            self.next_chunk += 1
            return ticket

    def complete(self, ticket: Ticket) -> bool:
        with self.lock:
            if self.pending.get(ticket.request_id) != ticket:
                return False
            del self.pending[ticket.request_id]
            return True

    def begin_drain(self, session_id: str) -> tuple[str, int] | None:
        with self.lock:
            if self.session_id != session_id:
                return None
            self.closing = True
            return session_id, self.epoch

    def finish_drain(self, session_id: str, epoch: int) -> None:
        with self.lock:
            if (session_id, epoch) != (self.session_id, self.epoch):
                return
            if self.pending:
                raise RuntimeError(
                    "VAE drain acknowledged before accepted chunks completed"
                )
            self.session_id = None
            self.next_chunk = 0
            self.closing = False

    def fail(self, error: str) -> list[Ticket]:
        with self.lock:
            self.poisoned = error
            tickets = list(self.pending.values())
            self.pending.clear()
            return tickets
