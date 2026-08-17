"""arXiv tool wrapper: feed parsing, cache hits, throttle, error paths."""

from __future__ import annotations

import feedparser  # noqa: F401  (availability check: base dependency)

import tools.arxiv as ax


def test_parse_feed_fields(atom_text):
    papers = ax.parse_feed(atom_text)
    assert len(papers) == 3
    p = papers[0]
    assert p.arxiv_id == "2401.12345v2"
    assert p.title.startswith("Self-RAG")
    assert len(p.authors) == 8  # capped at 8
    assert "  " not in p.abstract  # whitespace collapsed
    assert p.url == "https://arxiv.org/abs/2401.12345"
    assert papers[2].url == "https://arxiv.org/abs/cs/0501001"  # old-style id


def test_parse_feed_empty():
    assert ax.parse_feed("<feed></feed>") == []


def test_search_uses_cache_after_first_call(cfg, atom_text, monkeypatch):
    calls = {"n": 0}

    def fake_http(url, params):
        calls["n"] += 1
        return atom_text

    monkeypatch.setattr(ax, "_http_get", fake_http)
    first = ax.arxiv_search("rag test", 5, cfg)
    second = ax.arxiv_search("rag test", 5, cfg)

    assert calls["n"] == 1  # second call served from cache
    assert first["count"] == 3 == second["count"]
    assert first["results"][0]["arxiv_id"] == "2401.12345v2"


def test_search_http_failure_returns_error(cfg, monkeypatch):
    import httpx

    sleeps: list[float] = []
    monkeypatch.setattr(ax, "_sleep", sleeps.append)

    def boom(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(httpx, "get", boom)  # real _http_get retry loop runs
    result = ax.arxiv_search("anything", 5, cfg)
    assert "error" in result
    assert result["error"].startswith("arxiv unavailable")
    assert len(sleeps) == 2  # backoff between the 3 attempts


def test_search_validates_and_clamps(cfg, monkeypatch):
    seen = {}

    def fake_http(url, params):
        seen.update(params)
        return "<feed></feed>"

    monkeypatch.setattr(ax, "_http_get", fake_http)
    assert "error" in ax.arxiv_search("", 5, cfg)  # empty query rejected, no HTTP
    ax.arxiv_search("q", 99, cfg)
    assert seen["max_results"] == 20  # clamped to cap
    assert seen["search_query"] == "all:q"


def test_throttle_enforces_gap(monkeypatch):
    clock = {"t": 100.0}
    sleeps: list[float] = []
    ax._last_call = 0.0  # isolate from other tests' real wall-clock state
    monkeypatch.setattr(ax, "_now", lambda: clock["t"])
    monkeypatch.setattr(ax, "_sleep", lambda s: sleeps.append(s) or clock.update(t=clock["t"] + s))
    ax._throttle(3.0)
    assert sleeps == []  # first call: no wait
    ax._throttle(3.0)
    assert len(sleeps) == 1 and sleeps[0] == 3.0  # second call waited the full gap


def test_get_abstract_happy_and_missing(cfg, atom_text, monkeypatch):
    monkeypatch.setattr(ax, "_http_get", lambda url, params: atom_text)
    result = ax.arxiv_get_abstract("2401.12345", cfg)
    assert result["arxiv_id"] == "2401.12345v2"

    monkeypatch.setattr(ax, "_http_get", lambda url, params: "<feed></feed>")
    missing = ax.arxiv_get_abstract("9999.00001", cfg)
    assert "error" in missing


def test_get_abstract_rejects_short_id(cfg):
    assert "error" in ax.arxiv_get_abstract("", cfg)
    assert "error" in ax.arxiv_get_abstract("x", cfg)
