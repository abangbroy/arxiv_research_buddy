"""Provider-agnostic LLM contract: ToolSpec/ToolCall/AssistantReply + message helpers.

The agent loop speaks ONLY this internal format; provider adapters translate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssistantReply:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class LLMClient(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantReply: ...


# --- message constructors (internal wire format) ---


def system_msg(content: str) -> dict[str, Any]:
    return {"role": "system", "content": content}


def user_msg(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def assistant_msg(reply: AssistantReply) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": reply.text,
        "tool_calls": [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in reply.tool_calls
        ],
    }


def tool_msg(tool_call_id: str, name: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": name,
        "content": json.dumps(result, ensure_ascii=False),
    }
