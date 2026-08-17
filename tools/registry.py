"""Tool registry: JSON-schema specs shown to the LLM + a never-raising dispatch."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from config import AppConfig
from llm.client import ToolSpec
from tools import arxiv

log = logging.getLogger(__name__)


class SearchArgs(BaseModel):
    query: str = Field(min_length=1)
    max_results: int = Field(default=10, ge=1, le=20)


class AbstractArgs(BaseModel):
    arxiv_id: str = Field(min_length=3)


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="arxiv_search",
        description=(
            "Search arXiv for papers matching a free-text query. Returns "
            '{"query", "count", "results": [{arxiv_id, title, authors, published, '
            'abstract, url}]}.'
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "free-text search query"},
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "how many results to fetch (default 10)",
                },
            },
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="arxiv_get_abstract",
        description=(
            "Fetch one paper's full metadata by arXiv id (e.g. '2401.12345'). "
            'Returns the paper object or {"error": ...}.'
        ),
        parameters={
            "type": "object",
            "properties": {
                "arxiv_id": {"type": "string", "description": "arXiv identifier"}
            },
            "required": ["arxiv_id"],
        },
    ),
]


def dispatch(name: str, args: dict[str, Any], cfg: AppConfig) -> dict[str, Any]:
    """Execute a tool call. Always returns a dict; failures become {"error": ...}."""
    if name == "arxiv_search":
        try:
            parsed = SearchArgs.model_validate(args or {})
        except ValidationError as exc:
            return {"error": f"invalid arguments: {exc.errors()[0]['msg']}"}
        return arxiv.arxiv_search(parsed.query, parsed.max_results, cfg)
    if name == "arxiv_get_abstract":
        try:
            parsed = AbstractArgs.model_validate(args or {})
        except ValidationError as exc:
            return {"error": f"invalid arguments: {exc.errors()[0]['msg']}"}
        return arxiv.arxiv_get_abstract(parsed.arxiv_id, cfg)
    return {"error": f"unknown tool: {name}"}
