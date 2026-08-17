"""Append-only digest store + UI usage counter (atomic writes, no DB by design)."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date
from pathlib import Path

from agent.schema import Digest

log = logging.getLogger(__name__)

USAGE_FILE = ".usage.json"


def slugify(topic: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    slug = slug[:max_len].strip("-")
    return slug or "digest"


def digest_path(digest: Digest, data_dir: Path) -> Path:
    return data_dir / "digests" / f"{digest.date}-{slugify(digest.topic)}.json"


def save_digest(digest: Digest, data_dir: Path) -> Path:
    """Write digest atomically. Same date+topic overwrites (documented last-write-wins)."""
    path = digest_path(digest, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(digest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)
    log.info("digest saved: %s (%d papers)", path.name, len(digest.papers))
    return path


def list_digests(data_dir: Path, limit: int = 20) -> list[Digest]:
    """Most recent digests first (files sort by date prefix). Corrupt files are skipped."""
    digests_dir = data_dir / "digests"
    if not digests_dir.exists():
        return []
    out: list[Digest] = []
    for path in sorted(digests_dir.glob("*.json"), reverse=True)[:limit]:
        try:
            out.append(Digest.model_validate_json(path.read_text(encoding="utf-8")))
        except ValueError:
            log.warning("skipping corrupt digest: %s", path.name)
    return out


def usage_today(data_dir: Path) -> int:
    path = data_dir / USAGE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("date") == date.today().isoformat():
            return int(data.get("count", 0))
    except (json.JSONDecodeError, OSError):
        pass
    return 0


def record_usage(data_dir: Path) -> None:
    path = data_dir / USAGE_FILE
    data_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    count = 0
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("date") == today:
            count = int(existing.get("count", 0))
    except (json.JSONDecodeError, OSError):
        count = 0
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"date": today, "count": count + 1}), encoding="utf-8")
    os.replace(tmp, path)
