"""The agent loop: happy path, tool errors, schema retry, step cap, stub integration."""

from __future__ import annotations

import json

import pytest

import tools.arxiv as ax
from agent.loop import SchemaError, StepCapError, run_agent
from llm.client import AssistantReply, ToolCall
from tests.conftest import ScriptedClient, final_reply, make_digest_json, search_tool_call

TOPIC = "retrieval-augmented generation"


def _mock_http(atom_text, monkeypatch):
    counter = {"n": 0}

    def fake(url, params):
        counter["n"] += 1
        return atom_text

    monkeypatch.setattr(ax, "_http_get", fake)
    return counter


def test_happy_path_tool_then_digest(cfg, atom_text, monkeypatch):
    http = _mock_http(atom_text, monkeypatch)
    client = ScriptedClient([search_tool_call(TOPIC), final_reply(make_digest_json(TOPIC))])
    steps: list[str] = []

    digest = run_agent(TOPIC, cfg=cfg, client=client, on_step=lambda s, m: steps.append(m))

    assert digest.topic == TOPIC
    assert len(digest.papers) == 3
    assert http["n"] == 1
    # transcript shape at the final chat call: system, user, assistant(tool_call), tool result
    roles = [m["role"] for m in client.calls[-1]]
    assert roles == ["system", "user", "assistant", "tool"]
    tool_result = json.loads(client.calls[-1][3]["content"])
    assert tool_result["count"] == 3
    assert any("tool call: arxiv_search" in s for s in steps)
    assert any("digest valid" in s for s in steps)


def test_tool_error_is_a_result_not_a_crash(cfg, monkeypatch):
    def boom(url, params):
        raise RuntimeError("arxiv down")

    monkeypatch.setattr(ax, "_http_get", boom)
    client = ScriptedClient([search_tool_call(TOPIC), final_reply(make_digest_json(TOPIC, n=1))])

    digest = run_agent(TOPIC, cfg=cfg, client=client)

    assert digest.papers  # agent still completed after the failure
    tool_result = json.loads(client.calls[-1][3]["content"])
    assert "error" in tool_result


def test_unknown_tool_returns_error_result(cfg):
    client = ScriptedClient(
        [
            AssistantReply(
                tool_calls=[ToolCall(id="c1", name="not_a_tool", arguments={"x": 1})]
            ),
            final_reply(make_digest_json()),
        ]
    )
    digest = run_agent(TOPIC, cfg=cfg, client=client)
    tool_result = json.loads(client.calls[-1][3]["content"])
    assert tool_result == {"error": "unknown tool: not_a_tool"}
    assert digest.papers


def test_schema_retry_then_success(cfg, monkeypatch):
    _mock_http("<feed></feed>", monkeypatch)
    bad_payload = make_digest_json()
    bad = json.loads(bad_payload)
    bad["papers"][0]["tldr"] = "z" * 300  # violates the 200-char contract
    client = ScriptedClient(
        [
            search_tool_call(TOPIC),
            final_reply("Sure! Here you go: " + json.dumps(bad)),  # 1st attempt invalid
            final_reply(bad_payload),  # corrected after the re-prompt
        ]
    )
    digest = run_agent(TOPIC, cfg=cfg, client=client)
    assert digest.papers[0].tldr.startswith("Paper 1")
    # the corrective prompt was sent
    last_user = [m for m in client.calls[-1] if m["role"] == "user"][-1]
    assert "violated the output contract" in last_user["content"]


def test_schema_exhaustion_raises(cfg, monkeypatch):
    _mock_http("<feed></feed>", monkeypatch)
    invalid = json.dumps({"topic": TOPIC, "papers": "nope"})
    client = ScriptedClient(
        [
            search_tool_call(TOPIC),
            final_reply(invalid),
            final_reply(invalid),
            final_reply(invalid),
        ]
    )
    with pytest.raises(SchemaError, match="papers"):
        run_agent(TOPIC, cfg=cfg, client=client)


def test_step_cap_raises(cfg):
    endless = [search_tool_call(TOPIC, call_id=f"c{i}") for i in range(10)]
    client = ScriptedClient(endless)
    with pytest.raises(StepCapError, match="step cap"):
        run_agent(TOPIC, cfg=cfg, client=client)
    assert len(client.calls) == cfg.max_steps


def test_stub_client_end_to_end_offline(cfg, atom_text, monkeypatch):
    """Default StubClient: search tool call -> digest built from tool results."""
    _mock_http(atom_text, monkeypatch)
    from llm.providers import StubClient

    digest = run_agent(TOPIC, cfg=cfg, client=StubClient())
    assert digest.topic == TOPIC
    assert len(digest.papers) == 3
    assert digest.papers[0].id.startswith("2401.12345")
    assert digest.why_this_matters.startswith("Stub-mode digest")


def test_topic_is_canonicalized(cfg, monkeypatch):
    _mock_http("<feed></feed>", monkeypatch)
    payload = json.loads(make_digest_json(topic="totally different topic"))
    client = ScriptedClient([final_reply(json.dumps(payload))])
    digest = run_agent(TOPIC, cfg=cfg, client=client)
    assert digest.topic == TOPIC  # user's topic wins over model paraphrase
