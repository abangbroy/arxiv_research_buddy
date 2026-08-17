"""Tool registry: spec shapes and never-raising dispatch."""

from __future__ import annotations

from llm.client import ToolSpec
from tools.registry import TOOL_SPECS, dispatch


def test_specs_have_contract_shape():
    assert [t.name for t in TOOL_SPECS] == ["arxiv_search", "arxiv_get_abstract"]
    for spec in TOOL_SPECS:
        assert isinstance(spec, ToolSpec)
        assert spec.parameters["type"] == "object"
        assert spec.parameters.get("required"), f"{spec.name} must declare required args"
        assert spec.description


def test_dispatch_unknown_tool():
    assert dispatch("nope", {}, None) == {"error": "unknown tool: nope"}  # type: ignore[arg-type]


def test_dispatch_invalid_args(cfg):
    result = dispatch("arxiv_search", {"query": ""}, cfg)
    assert "error" in result
    result2 = dispatch("arxiv_get_abstract", {"arxiv_id": "x"}, cfg)
    assert "error" in result2
    result3 = dispatch("arxiv_search", None, cfg)
    assert "error" in result3


def test_dispatch_routes_to_arxiv(cfg, atom_text, monkeypatch):
    import tools.arxiv as ax

    monkeypatch.setattr(ax, "_http_get", lambda url, params: atom_text)
    result = dispatch("arxiv_search", {"query": "rag", "max_results": 3}, cfg)
    assert result["count"] == 3
