"""Tiny JSON disk cache keyed by a hashable dict (query+day level caching for arXiv)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_now = time.time  # patchable in tests


class Cache:
    def __init__(self, directory: Path, ttl_hours: float = 24.0) -> None:
        self.directory = directory
        self.ttl_seconds = ttl_hours * 3600

    def _path(self, key: dict[str, Any]) -> Path:
        blob = json.dumps(key, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]
        return self.directory / f"{digest}.json"

    def get(self, key: dict[str, Any]) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("cache read failed (%s): %s", type(exc).__name__, path.name)
            return None
        if _now() - float(payload.get("saved_at", 0)) > self.ttl_seconds:
            return None
        return payload.get("value")

    def set(self, key: dict[str, Any], value: Any) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self._path(key)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"saved_at": _now(), "value": value}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("cache write failed: %s", type(exc).__name__)
