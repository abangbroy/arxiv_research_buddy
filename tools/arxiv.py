"""arXiv API tools: typed wrappers with throttle, disk cache, and retry/backoff.

These functions NEVER raise on failure - they return {"error": ...} so the agent
loop can treat failures as tool results the model reasons over.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from agent.schema import PaperLite
from config import AppConfig
from tools.cache import Cache

log = logging.getLogger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
MAX_RESULTS_CAP = 20
HTTP_ATTEMPTS = 3

_last_call = 0.0
_lock = threading.Lock()
_sleep = time.sleep  # patchable in tests
_now = time.time  # patchable in tests


def _throttle(seconds: float) -> None:
    """arXiv etiquette: at least `seconds` between real HTTP calls (global)."""
    global _last_call
    with _lock:
        wait = _last_call + seconds - _now()
        if wait > 0:
            _sleep(wait)
        _last_call = _now()


def _http_get(url: str, params: dict[str, Any]) -> str:
    import httpx

    last_exc: Exception | None = None
    for attempt in range(HTTP_ATTEMPTS):
        try:
            resp = httpx.get(
                url,
                params=params,
                timeout=30,
                headers={
                    "User-Agent": "arxiv-research-buddy/0.1 "
                    "(research digest tool; github.com/abangbroy)"
                },
            )
            if resp.status_code in (429, 503):
                raise httpx.HTTPStatusError(
                    f"arxiv returned {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            return resp.text
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log.warning("arxiv http attempt %d/%d failed: %s", attempt + 1, HTTP_ATTEMPTS, exc)
            if attempt < HTTP_ATTEMPTS - 1:
                _sleep(float(2**attempt))
    raise last_exc  # type: ignore[misc]


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def _base_id(arxiv_id: str) -> str:
    """'2401.12345v2' -> '2401.12345'; old-style 'cs/0501001v1' -> 'cs/0501001'."""
    head, _, tail = arxiv_id.rpartition("v")
    if head and tail.isdigit():
        return head
    return arxiv_id


def parse_feed(atom_text: str) -> list[PaperLite]:
    import feedparser

    feed = feedparser.parse(atom_text)
    papers: list[PaperLite] = []
    for entry in feed.entries:
        raw_id = str(entry.get("id", ""))
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
        if not arxiv_id:
            continue
        authors = [a.get("name", "") for a in entry.get("authors", []) if a.get("name")]
        papers.append(
            PaperLite(
                arxiv_id=arxiv_id,
                title=_clean(entry.get("title", "")),
                authors=authors[:8],
                published=entry.get("published", ""),
                abstract=_clean(entry.get("summary", ""))[:1500],
                url=f"https://arxiv.org/abs/{_base_id(arxiv_id)}",
            )
        )
    return papers


def arxiv_search(query: str, max_results: int, cfg: AppConfig) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        return {"error": "query must be a non-empty string"}
    try:
        max_results = max(1, min(MAX_RESULTS_CAP, int(max_results)))
    except (TypeError, ValueError):
        max_results = 10

    cache = Cache(cfg.cache_dir, ttl_hours=cfg.cache_ttl_hours)
    key = {"op": "search", "query": query, "max": max_results}
    hit = cache.get(key)
    if hit is not None:
        log.info("arxiv_search cache hit: %r", query)
        return hit

    _throttle(cfg.throttle_seconds)
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    try:
        text = _http_get(ARXIV_API, params)
    except Exception as exc:  # noqa: BLE001
        log.error("arxiv_search failed after retries: %s", exc)
        return {"error": f"arxiv unavailable: {type(exc).__name__}"}
    papers = [p.model_dump() for p in parse_feed(text)]
    result: dict[str, Any] = {"query": query, "count": len(papers), "results": papers}
    cache.set(key, result)
    return result


def arxiv_get_abstract(arxiv_id: str, cfg: AppConfig) -> dict[str, Any]:
    arxiv_id = (arxiv_id or "").strip()
    if len(arxiv_id) < 3:
        return {"error": "arxiv_id must be a non-empty arXiv identifier"}

    cache = Cache(cfg.cache_dir, ttl_hours=cfg.cache_ttl_hours)
    key = {"op": "abstract", "id": arxiv_id}
    hit = cache.get(key)
    if hit is not None:
        return hit

    _throttle(cfg.throttle_seconds)
    params = {"id_list": arxiv_id, "max_results": 1}
    try:
        text = _http_get(ARXIV_API, params)
    except Exception as exc:  # noqa: BLE001
        log.error("arxiv_get_abstract failed after retries: %s", exc)
        return {"error": f"arxiv unavailable: {type(exc).__name__}"}
    entries = parse_feed(text)
    if not entries:
        return {"error": f"no paper found for id {arxiv_id}"}
    result = entries[0].model_dump()
    cache.set(key, result)
    return result
