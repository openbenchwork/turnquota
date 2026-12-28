"""Independent instrumentation for model entries and real tool executions."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


def _message_view(message: BaseMessage) -> dict[str, Any]:
    view: dict[str, Any] = {
        "type": message.type,
        "content": message.content,
    }
    if isinstance(message, AIMessage):
        view["tool_calls"] = [
            {"id": call.get("id"), "name": call.get("name"), "args": call.get("args")}
            for call in message.tool_calls
        ]
    if isinstance(message, ToolMessage):
        view["tool_call_id"] = message.tool_call_id
        view["name"] = message.name
    return view


def messages_signature(messages: list[BaseMessage]) -> str:
    """Hash the semantic request history, excluding random message ids/timestamps."""

    canonical = json.dumps(
        [_message_view(message) for message in messages],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Recorder:
    """Records every actual fake-model entry and every real tool action for one run.

    The fake model calls :meth:`on_model_entry` from its real ``_generate`` method.
    The real in-memory tool calls :meth:`on_tool_action` from its tool body.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.current_turn = 0
        self.entries: list[dict[str, Any]] = []
        self._seen_signatures: set[str] = set()
        self.retried_requests = 0
        self.tool_actions: list[dict[str, Any]] = []
        self._seen_tool_call_ids: set[str] = set()
        self._seen_notes: set[str] = set()
        self.duplicate_actions = 0

    def set_turn(self, turn: int) -> None:
        self.current_turn = turn

    def on_model_entry(self, messages: list[BaseMessage]) -> None:
        signature = messages_signature(messages)
        if signature in self._seen_signatures:
            self.retried_requests += 1
        self._seen_signatures.add(signature)
        self.entries.append(
            {
                "turn": self.current_turn,
                "signature": signature[:16],
                "history_len": len(messages),
            }
        )

    def on_tool_action(self, tool_call_id: str, note: str) -> None:
        duplicate = tool_call_id in self._seen_tool_call_ids or note in self._seen_notes
        if duplicate:
            self.duplicate_actions += 1
        self._seen_tool_call_ids.add(tool_call_id)
        self._seen_notes.add(note)
        self.tool_actions.append(
            {
                "turn": self.current_turn,
                "tool_call_id": tool_call_id,
                "note": note,
            }
        )

    def count_turn(self, turn: int) -> int:
        return sum(1 for entry in self.entries if entry["turn"] == turn)

    def actions_turn(self, turn: int) -> int:
        return sum(1 for action in self.tool_actions if action["turn"] == turn)

    def total_entries(self) -> int:
        return len(self.entries)

    def total_actions(self) -> int:
        return len(self.tool_actions)
