"""Provider adapters: pure translation functions (no SDK imports needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from llm.client import AssistantReply, ToolCall, assistant_msg, system_msg, tool_msg, user_msg
from llm.providers import (
    from_anthropic_content,
    from_gemini_parts,
    from_openai_message,
    to_anthropic_messages,
    to_gemini_contents,
    to_gemini_schema,
    to_openai_messages,
)


def sample_messages():
    reply = AssistantReply(
        text="thinking...",
        tool_calls=[ToolCall(id="call_1", name="arxiv_search", arguments={"query": "rag"})],
    )
    return [
        system_msg("be a buddy"),
        user_msg("Research topic: rag"),
        assistant_msg(reply),
        tool_msg("call_1", "arxiv_search", {"count": 2, "results": []}),
        assistant_msg(AssistantReply(text='{"topic": "rag"}')),
    ]


# --- Gemini ---


def test_gemini_schema_uppercases_types():
    schema = to_gemini_schema(
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query"],
        }
    )
    assert schema["type"] == "OBJECT"
    assert schema["properties"]["query"]["type"] == "STRING"
    assert schema["properties"]["max_results"]["minimum"] == 1  # passthrough
    assert schema["properties"]["tags"]["items"]["type"] == "STRING"


def test_gemini_contents_translation():
    contents = to_gemini_contents(sample_messages())
    assert contents[0] == {"role": "user", "parts": [{"text": "Research topic: rag"}]}
    model = contents[1]
    assert model["role"] == "model"
    assert {"text": "thinking..."} in model["parts"]
    assert {"function_call": {"name": "arxiv_search", "args": {"query": "rag"}}} in model["parts"]
    fn = contents[2]
    assert fn["role"] == "function"
    assert fn["parts"][0]["function_response"]["name"] == "arxiv_search"
    assert fn["parts"][0]["function_response"]["response"]["count"] == 2


def test_gemini_reply_from_parts():
    parts = [
        SimpleNamespace(text="hello ", function_call=None),
        SimpleNamespace(
            text=None,
            function_call=SimpleNamespace(name="arxiv_search", args={"query": "x"}),
        ),
        SimpleNamespace(text="world", function_call=None),
    ]
    reply = from_gemini_parts(parts)
    assert reply.text == "hello world"
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].arguments == {"query": "x"}


def test_gemini_tool_content_non_dict_becomes_result():
    contents = to_gemini_contents([tool_msg("c1", "t", {"error": "x"})])  # dict: fine
    assert contents[0]["parts"][0]["function_response"]["response"] == {"error": "x"}


# --- Anthropic ---


def test_anthropic_messages_group_tool_results():
    msgs = sample_messages()
    msgs.insert(
        4,
        tool_msg("call_2", "arxiv_get_abstract", {"arxiv_id": "2401.1"}),
    )  # second consecutive tool result
    out = to_anthropic_messages(msgs)
    assert out[0] == {"role": "user", "content": "Research topic: rag"}
    assistant = out[1]
    assert assistant["role"] == "assistant"
    assert {"type": "text", "text": "thinking..."} in assistant["content"]
    tool_use = [b for b in assistant["content"] if b["type"] == "tool_use"][0]
    assert tool_use["id"] == "call_1"
    # both tool results land in ONE user message, right after tool_use
    grouped = out[2]
    assert grouped["role"] == "user"
    results = [b for b in grouped["content"] if b["type"] == "tool_result"]
    assert len(results) == 2
    assert results[0]["tool_use_id"] == "call_1"


def test_anthropic_reply_from_blocks():
    blocks = [
        SimpleNamespace(type="text", text="hi"),
        SimpleNamespace(type="tool_use", id="t1", name="arxiv_search", input={"q": 1}),
    ]
    reply = from_anthropic_content(blocks)
    assert reply.text == "hi"
    assert reply.tool_calls[0].name == "arxiv_search"


# --- OpenAI ---


def test_openai_messages_translation():
    out = to_openai_messages(sample_messages())
    assert out[0] == {"role": "system", "content": "be a buddy"}
    assistant = out[2]
    assert assistant["tool_calls"][0]["function"]["name"] == "arxiv_search"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"query": "rag"}
    assert out[3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": out[3]["content"],
    }
    assert out[3]["tool_call_id"] == "call_1"


def test_openai_reply_parsing_and_bad_json_args():
    ok = SimpleNamespace(
        content="done",
        tool_calls=[
            SimpleNamespace(
                id="o1", function=SimpleNamespace(name="arxiv_search", arguments='{"query": "z"}')
            )
        ],
    )
    reply = from_openai_message(ok)
    assert reply.tool_calls[0].arguments == {"query": "z"}
    bad = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(id="o2", function=SimpleNamespace(name="t", arguments="{broken"))
        ],
    )
    reply2 = from_openai_message(bad)
    assert reply2.tool_calls[0].arguments == {"_raw": "{broken"}
