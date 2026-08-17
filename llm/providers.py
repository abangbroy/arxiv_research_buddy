"""Provider adapters: Gemini / Anthropic / OpenAI / Stub.

Pure translation helpers (no SDK imports) are module-level and unit-tested offline;
network client classes lazy-import their SDK and are thin by design.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from config import AppConfig, llm_api_key
from llm.client import AssistantReply, ToolCall, ToolSpec

log = logging.getLogger(__name__)


class MissingKeyError(Exception):
    pass


# ---------------------------------------------------------------------------
# Gemini (google-generativeai)
# ---------------------------------------------------------------------------

_GEMINI_TYPES = {
    "object": "OBJECT",
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
    "array": "ARRAY",
}


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON-schema types to Gemini's uppercase protos; recurse properties/items."""
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            out["type"] = _GEMINI_TYPES.get(value.lower(), "STRING")
        elif key == "properties" and isinstance(value, dict):
            out["properties"] = {k: to_gemini_schema(v) for k, v in value.items()}
        elif key == "items" and isinstance(value, dict):
            out["items"] = to_gemini_schema(value)
        else:
            out[key] = value
    return out


def to_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Internal messages -> Gemini contents (function responses ride as 'function' role)."""
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            continue  # system goes to system_instruction, handled by the client
        if role == "user":
            contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
        elif role == "assistant":
            parts: list[dict[str, Any]] = []
            if msg.get("content"):
                parts.append({"text": msg["content"]})
            for tc in msg.get("tool_calls", []):
                parts.append({"function_call": {"name": tc["name"], "args": tc["arguments"]}})
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
        elif role == "tool":
            try:
                response = json.loads(msg.get("content", "{}"))
                if not isinstance(response, dict):
                    response = {"result": response}
            except json.JSONDecodeError:
                response = {"result": msg.get("content", "")}
            contents.append(
                {
                    "role": "function",
                    "parts": [
                        {"function_response": {"name": msg.get("name", ""), "response": response}}
                    ],
                }
            )
    return contents


def from_gemini_parts(parts: list[Any]) -> AssistantReply:
    """Gemini response parts -> AssistantReply (parts have .text or .function_call)."""
    reply = AssistantReply()
    texts: list[str] = []
    for i, part in enumerate(parts):
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            args = dict(getattr(fc, "args", {}) or {})
            reply.tool_calls.append(ToolCall(id=f"gemini_{i}", name=fc.name, arguments=args))
        elif getattr(part, "text", None):
            texts.append(part.text)
    if texts:
        reply.text = "".join(texts)
    return reply


class GeminiClient:
    def __init__(self, cfg: AppConfig) -> None:
        key = llm_api_key(cfg)
        if not key:
            raise MissingKeyError("GEMINI_API_KEY missing - copy .env.example to .env and set it")
        import google.generativeai as genai

        genai.configure(api_key=key)
        self.model = genai.GenerativeModel(cfg.resolved_model())
        self._genai = genai

    def chat(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantReply:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        declarations = [
            {
                "name": t.name,
                "description": t.description,
                "parameters": to_gemini_schema(t.parameters),
            }
            for t in tools
        ]
        resp = self.model.generate_content(
            contents=to_gemini_contents(messages),
            tools=[{"function_declarations": declarations}],
            system_instruction=system or None,
        )
        parts = resp.candidates[0].content.parts if resp.candidates else []
        return from_gemini_parts(parts)


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Internal -> Anthropic format. Consecutive tool results merge into ONE user
    message (Anthropic requires tool_result blocks grouped right after tool_use)."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            continue
        if role == "user":
            out.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.get("content"):
                blocks.append({"type": "text", "text": msg["content"]})
            for tc in msg.get("tool_calls", []):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": tc["arguments"],
                    }
                )
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": msg.get("content", ""),
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return out


def from_anthropic_content(blocks: list[Any]) -> AssistantReply:
    reply = AssistantReply()
    texts: list[str] = []
    for block in blocks:
        btype = getattr(block, "type", None)
        if btype == "text":
            texts.append(getattr(block, "text", ""))
        elif btype == "tool_use":
            reply.tool_calls.append(
                ToolCall(
                    id=getattr(block, "id", ""),
                    name=getattr(block, "name", ""),
                    arguments=dict(getattr(block, "input", {}) or {}),
                )
            )
    if texts:
        reply.text = "".join(texts)
    return reply


class AnthropicClient:
    def __init__(self, cfg: AppConfig) -> None:
        key = llm_api_key(cfg)
        if not key:
            raise MissingKeyError("ANTHROPIC_API_KEY missing - add it to .env")
        from anthropic import Anthropic

        self.client = Anthropic(api_key=key)
        self.model = cfg.resolved_model()

    def chat(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantReply:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        resp = self.client.messages.create(
            model=self.model,
            system=system or None,
            max_tokens=4096,
            messages=to_anthropic_messages(messages),
            tools=[
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ],
        )
        return from_anthropic_content(resp.content)


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            out.append({"role": "system", "content": msg["content"]})
        elif role == "user":
            out.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
            if msg.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in msg["tool_calls"]
                ]
            out.append(entry)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id", ""),
                    "content": msg.get("content", ""),
                }
            )
    return out


def from_openai_message(message: Any) -> AssistantReply:
    reply = AssistantReply(text=getattr(message, "content", None))
    for tc in getattr(message, "tool_calls", None) or []:
        raw = getattr(tc.function, "arguments", "{}")
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                args = {"_raw": raw}
        except json.JSONDecodeError:
            args = {"_raw": raw}
        reply.tool_calls.append(
            ToolCall(id=tc.id, name=getattr(tc.function, "name", ""), arguments=args)
        )
    return reply


class OpenAIClient:
    def __init__(self, cfg: AppConfig) -> None:
        key = llm_api_key(cfg)
        if not key:
            raise MissingKeyError("OPENAI_API_KEY missing - add it to .env")
        from openai import OpenAI

        self.client = OpenAI(api_key=key)
        self.model = cfg.resolved_model()

    def chat(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantReply:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=to_openai_messages(messages),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ],
        )
        return from_openai_message(resp.choices[0].message)


# ---------------------------------------------------------------------------
# Stub (offline demo + deterministic tests - no key, no network)
# ---------------------------------------------------------------------------

_TOPIC_RE = re.compile(r"Research topic:\s*(.+)")


class StubClient:
    """Scriptable, or (unscripted) a deterministic demo agent:

    turn 1 -> call arxiv_search(topic); turn 2 -> build a valid Digest from the results.
    """

    def __init__(self, script: list[AssistantReply] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantReply:
        self.calls.append(messages)
        if self.script:
            return self.script.pop(0)
        return self._demo_reply(messages)

    def _demo_reply(self, messages: list[dict[str, Any]]) -> AssistantReply:
        from agent.schema import date_str

        topic = ""
        for msg in messages:
            if msg["role"] == "user":
                m = _TOPIC_RE.search(msg.get("content", ""))
                if m:
                    topic = m.group(1).strip()
        tool_results = [
            m
            for m in messages
            if m["role"] == "tool"
            and m.get("name") == "arxiv_search"
            and m.get("tool_call_id") == "stub_1"
        ]
        if not tool_results:
            args = {"query": topic, "max_results": 5}
            return AssistantReply(
                tool_calls=[ToolCall(id="stub_1", name="arxiv_search", arguments=args)]
            )
        try:
            data = json.loads(tool_results[-1]["content"])
            results = data.get("results", [])
        except json.JSONDecodeError:
            results = []
        papers = []
        for r in results[:5]:
            papers.append(
                {
                    "id": r["arxiv_id"],
                    "title": r["title"],
                    "authors": r.get("authors", [])[:4],
                    "tldr": (r.get("abstract", "") or "No abstract available.")[:180].rstrip()
                    + "...",
                    "why_it_matters": f"Recent work relevant to {topic}.",
                    "url": r.get("url", ""),
                }
            )
        digest = {
            "topic": topic,
            "date": date_str(),
            "papers": papers,
            "why_this_matters": (
                f"Stub-mode digest of {len(papers)} arXiv results for '{topic}'. "
                "Set llm.provider to gemini/anthropic/openai with a key for real summaries."
            ),
        }
        return AssistantReply(text=json.dumps(digest, ensure_ascii=False))


def get_client(cfg: AppConfig) -> Any:
    provider = cfg.provider
    if provider == "gemini":
        return GeminiClient(cfg)
    if provider == "anthropic":
        return AnthropicClient(cfg)
    if provider == "openai":
        return OpenAIClient(cfg)
    if provider == "stub":
        return StubClient()
    raise ValueError(f"unknown llm provider: {provider}")
