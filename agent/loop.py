"""THE agent: a hand-rolled tool-use loop. No framework, on purpose.

Mechanism: send messages + tool defs -> model replies with tool calls or a final
message -> execute tools (failures become tool results, never crashes) -> feed
results back -> repeat until a valid Digest or a hard cap.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from agent.prompts import SYSTEM_PROMPT, user_prompt, validation_retry_prompt
from agent.schema import Digest, DigestParseError, digest_from_llm_text
from config import AppConfig, load_config
from llm.client import (
    AssistantReply,
    ToolSpec,
    assistant_msg,
    system_msg,
    tool_msg,
    user_msg,
)
from llm.providers import get_client
from tools.registry import TOOL_SPECS, dispatch

log = logging.getLogger(__name__)

StepCallback = Callable[[int, str], None]


class StepCapError(RuntimeError):
    """The loop hit max_steps without a valid final answer."""

    def __init__(self, steps: int) -> None:
        super().__init__(f"agent hit the step cap ({steps}) without a valid digest")
        self.steps = steps


class SchemaError(RuntimeError):
    """The model's final answer kept violating the Digest contract."""

    def __init__(self, last_error: str) -> None:
        super().__init__(f"digest schema violations exhausted retries: {last_error}")
        self.last_error = last_error


def _run_tool(name: str, args: dict[str, Any], cfg: AppConfig) -> dict[str, Any]:
    """Dispatch a tool call; any crash is converted to an error tool-result."""
    try:
        return dispatch(name, args, cfg)
    except Exception as exc:  # noqa: BLE001
        log.error("tool %s crashed: %s: %s", name, type(exc).__name__, exc)
        return {"error": f"tool crashed: {type(exc).__name__}: {exc}"}


def run_agent(
    topic: str,
    cfg: AppConfig | None = None,
    client: Any | None = None,
    on_step: StepCallback | None = None,
) -> Digest:
    """One code path for CLI, UI button, and cron. Returns a validated Digest."""
    cfg = cfg or load_config()
    client = client or get_client(cfg)

    def emit(step: int, message: str) -> None:
        log.info("step %d: %s", step, message)
        if on_step:
            on_step(step, message)

    messages: list[dict[str, Any]] = [system_msg(SYSTEM_PROMPT), user_msg(user_prompt(topic))]
    parse_failures = 0
    last_error = "no final message produced"

    for step in range(1, cfg.max_steps + 1):
        reply: AssistantReply = client.chat(messages, TOOL_SPECS)

        if reply.has_tool_calls:
            messages.append(assistant_msg(reply))
            for tc in reply.tool_calls:
                emit(step, f"tool call: {tc.name}({tc.arguments})")
                result = _run_tool(tc.name, tc.arguments, cfg)
                messages.append(tool_msg(tc.id, tc.name, result))
                if "error" in result:
                    emit(step, f"tool error -> {result['error']}")
                else:
                    count = result.get("count", "ok")
                    emit(step, f"tool result: {tc.name} -> {count}")
            continue

        text = (reply.text or "").strip()
        emit(step, "final message received; validating digest")
        try:
            digest = digest_from_llm_text(text)
        except DigestParseError as exc:
            parse_failures += 1
            last_error = str(exc)
            emit(step, f"schema violation ({parse_failures}/{cfg.schema_retries}): {last_error}")
            if parse_failures > cfg.schema_retries:
                raise SchemaError(last_error) from exc
            messages.append(user_msg(validation_retry_prompt(last_error)))
            continue

        if digest.topic.strip().lower() != topic.strip().lower():
            digest = digest.model_copy(update={"topic": topic})  # trust the user's topic
        emit(step, f"digest valid: {len(digest.papers)} papers")
        return digest

    raise StepCapError(cfg.max_steps)


def run_tool_loop_safely(name: str, args: dict[str, Any], cfg: AppConfig) -> dict[str, Any]:
    """Public wrapper kept for tests/debugging of a single tool call."""
    return _run_tool(name, args, cfg)


__all__ = [
    "run_agent",
    "StepCapError",
    "SchemaError",
    "TOOL_SPECS",
    "ToolSpec",
]
