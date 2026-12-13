"""Small disk cache for jobs API responses.

Caching matters for three reasons: Adzuna free keys are rate-limited, demo runs
repeatedly ask the same queries, and reproducibility is easier when a response
can be replayed. Corrupt entries are ignored, writes are atomic, and stale
entries can be used as a last-resort fallback when the API is down.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any


class FileCache:
    def __init__(self, directory: Path, ttl_hours: int = 24) -> None:
        self.directory = Path(directory)
        self.ttl_seconds = max(1, ttl_hours) * 3600
        self._lock = threading.Lock()
        self._memory: dict[str, dict[str, Any]] = {}

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def _read(self, key: str) -> dict[str, Any] | None:
        if key in self._memory:
            return self._memory[key]
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or "cached_at" not in data:
            return None
        self._memory[key] = data
        return data

    def get(self, key: str, *, allow_stale: bool = False) -> dict[str, Any] | None:
        data = self._read(key)
        if not data:
            return None
        age = time.time() - float(data.get("cached_at", 0))
        if allow_stale or age <= self.ttl_seconds:
            return data
        return None

    def get_stale(self, key: str) -> dict[str, Any] | None:
        return self.get(key, allow_stale=True)

    def set(self, key: str, payload: Any) -> None:
        if not payload:
            return
        data = {"cached_at": time.time(), "payload": payload}
        # Cache in memory first: a read-only or missing cache directory must not
        # turn a successful API call into an uncached one for this process.
        with self._lock:
            self._memory[key] = data
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            # A cache write must never break a run.
            return

    def clear(self) -> int:
        removed = 0
        with self._lock:
            self._memory.clear()
        if self.directory.exists():
            for path in self.directory.rglob("*.json"):
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed
