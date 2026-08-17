"""Shared offline fixtures: config factory, canned Atom feed, ScriptedClient."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import AppConfig
from llm.client import AssistantReply, ToolCall

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _reset_arxiv_throttle():
    """Isolate the module-level throttle clock between tests."""
    import tools.arxiv as ax

    saved = ax._last_call
    ax._last_call = 0.0
    yield
    ax._last_call = saved


@pytest.fixture()
def atom_text() -> str:
    return (FIXTURES / "atom_feed.xml").read_text(encoding="utf-8")


@pytest.fixture()
def cfg(tmp_path: Path) -> AppConfig:
    return AppConfig(
        provider="stub",
        root=tmp_path,
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "data" / ".cache",
        max_steps=8,
        schema_retries=2,
        throttle_seconds=0.0,
        digest_topics=["retrieval-augmented generation"],
    )


class ScriptedClient:
    """Pops pre-scripted replies and records every messages list it saw."""

    def __init__(self, replies: list[AssistantReply]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools) -> AssistantReply:
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError("ScriptedClient ran out of scripted replies")
        return self.replies.pop(0)


def make_digest_json(topic: str = "retrieval-augmented generation", n: int = 3) -> str:
    import json

    papers = [
        {
            "id": f"2401.1234{i}",
            "title": f"Paper {i} on {topic}",
            "authors": ["A. Author", "B. Author"],
            "tldr": f"Paper {i} does something useful for {topic}.",
            "why_it_matters": f"It advances the state of the art in {topic}.",
            "url": f"https://arxiv.org/abs/2401.1234{i}",
        }
        for i in range(1, n + 1)
    ]
    return json.dumps(
        {
            "topic": topic,
            "date": "2026-08-16",
            "papers": papers,
            "why_this_matters": "Together these papers move the field forward.",
        }
    )


def search_tool_call(query: str, call_id: str = "call_1") -> AssistantReply:
    return AssistantReply(
        tool_calls=[
            ToolCall(id=call_id, name="arxiv_search", arguments={"query": query, "max_results": 5})
        ]
    )


def final_reply(text: str) -> AssistantReply:
    return AssistantReply(text=text)
