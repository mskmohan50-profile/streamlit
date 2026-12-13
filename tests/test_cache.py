"""Disk cache behaviour: TTL, stale fallback, corruption and atomic writes."""

from __future__ import annotations

import json
import time
from pathlib import Path

from talent_scout.cache import FileCache


def _make(tmp_path: Path, ttl_hours: int = 24) -> FileCache:
    return FileCache(tmp_path / "cache", ttl_hours=ttl_hours)


def test_roundtrip_and_memory_hit(tmp_path: Path) -> None:
    cache = _make(tmp_path)
    key = cache.make_key({"query": "Data Analyst"})
    cache.set(key, {"results": [1, 2, 3]})
    assert cache.get(key)["payload"] == {"results": [1, 2, 3]}
    # A fresh instance reads the same entry back from disk.
    assert _make(tmp_path).get(key)["payload"] == {"results": [1, 2, 3]}


def test_expired_entry_is_not_fresh_but_is_stale(tmp_path: Path) -> None:
    cache = _make(tmp_path, ttl_hours=1)
    key = cache.make_key({"query": "expired"})
    cache.set(key, {"results": []})

    path = cache._path(key)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["cached_at"] = time.time() - 7200
    path.write_text(json.dumps(data), encoding="utf-8")

    fresh_cache = _make(tmp_path, ttl_hours=1)
    assert fresh_cache.get(key) is None
    assert fresh_cache.get_stale(key)["payload"] == {"results": []}


def test_missing_key_returns_none(tmp_path: Path) -> None:
    cache = _make(tmp_path)
    assert cache.get("does-not-exist") is None
    assert cache.get_stale("does-not-exist") is None


def test_corrupt_entry_is_ignored(tmp_path: Path) -> None:
    cache = _make(tmp_path)
    key = cache.make_key({"query": "corrupt"})
    path = cache._path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")
    assert cache.get(key) is None


def test_payload_without_timestamp_is_ignored(tmp_path: Path) -> None:
    cache = _make(tmp_path)
    key = cache.make_key({"query": "no-timestamp"})
    path = cache._path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"payload": {"x": 1}}), encoding="utf-8")
    assert cache.get(key) is None


def test_empty_payload_is_not_stored(tmp_path: Path) -> None:
    cache = _make(tmp_path)
    key = cache.make_key({"query": "empty"})
    cache.set(key, {})
    assert cache.get(key) is None


def test_clear_removes_memory_and_disk(tmp_path: Path) -> None:
    cache = _make(tmp_path)
    key = cache.make_key({"query": "clear"})
    cache.set(key, {"results": ["x"]})
    assert cache.clear() >= 1
    assert cache.get(key) is None


def test_cache_write_failure_does_not_raise(tmp_path: Path) -> None:
    # Point the cache at a path that is a file, so creating the directory fails.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    cache = FileCache(blocker / "cache")
    key = cache.make_key({"query": "readonly"})
    cache.set(key, {"results": ["x"]})  # must not raise
    assert cache.get(key)["payload"] == {"results": ["x"]}


def test_keys_are_stable_and_order_independent() -> None:
    a = FileCache.make_key({"b": 2, "a": 1})
    b = FileCache.make_key({"a": 1, "b": 2})
    assert a == b
    assert len(a) == 64
