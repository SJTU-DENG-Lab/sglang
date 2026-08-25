# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang.multimodal_gen.runtime.realtime.control_signals import ControlSignalQueue


class RealtimePromptControlState:
    """Session-local prompt-update buffer shared by realtime model adapters.

    A prompt is a one-shot discrete signal, so only the newest queued value
    matters: ``receive_prompt`` appends and ``sample_prompt`` drains to the
    latest. Adapters that also carry camera or motion controls compose this
    alongside their own state rather than subclassing it.
    """

    PROMPT_KIND = "prompt"

    def __init__(self) -> None:
        self.prompt_queue = ControlSignalQueue(max_events={self.PROMPT_KIND: 1})
        self.latest_sampled_event_id: int | None = None

    def clear(self) -> None:
        self.prompt_queue.clear()
        self.latest_sampled_event_id = None

    @staticmethod
    def validate_prompt_payload(payload: object) -> str:
        if not isinstance(payload, str) or not payload:
            raise ValueError("prompt event payload must be a non-empty string")
        return payload

    def receive_prompt(self, prompt: str, *, event_id: int | None = None) -> None:
        self.prompt_queue.push(self.PROMPT_KIND, prompt, event_id=event_id)

    def has_prompt(self) -> bool:
        return self.prompt_queue.has_events(self.PROMPT_KIND)

    def sample_prompt(self) -> str:
        prompt = self.prompt_queue.pop_latest(self.PROMPT_KIND)
        if not isinstance(prompt, str):
            raise ValueError("prompt event payload must be a string")
        self.latest_sampled_event_id = self.prompt_queue.last_sampled_seq_id(
            self.PROMPT_KIND
        )
        return prompt
