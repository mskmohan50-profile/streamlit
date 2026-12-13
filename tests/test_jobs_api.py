"""Adzuna client: normalisation, retries, caching, circuit breaker and errors."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from support import make_settings
from talent_scout.cache import FileCache
from talent_scout.fixtures import FixtureClient
from talent_scout.jobs import (
    AdzunaClient,
    JobsAPIError,
    RateLimiter,
    _clean_description,
    _parse_datetime,
    build_jobs_client,
    normalise_adzuna_result,
)


def _payload() -> dict[str, Any]:
    return {
        "count": 1,
        "results": [
            {
                "id": "1",
                "title": "<b>Data</b> Analyst",
                "company": {"display_name": "Acme Analytics"},
                "location": {"display_name": "Bengaluru, India"},
                "description": "<p>SQL &amp; Python dashboards</p>",
                "redirect_url": "https://example.invalid/jobs/1",
                "created": "2026-01-01T00:00:00Z",
                "salary_min": 1_000_000,
                "salary_max": 1_500_000,
                "salary_is_predicted": "0",
                "category": {"label": "IT Jobs"},
                "contract_type": "permanent",
                "contract_time": "full_time",
            }
        ],
    }


def _client(tmp_path: Path, handler, **overrides: Any) -> AdzunaClient:
    settings = make_settings(
        adzuna_app_id="test-id",
        adzuna_app_key="test-key",
        talent_scout_data_mode="live",
        talent_scout_cache_dir=tmp_path / "cache",
        adzuna_min_interval_seconds=0.0,
        **overrides,
    )
    return AdzunaClient(
        settings,
        transport=httpx.MockTransport(handler),
        cache=FileCache(tmp_path / "cache", ttl_hours=24),
        sleep=lambda _seconds: None,
    )


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_clean_description_strips_tags_and_entities() -> None:
    assert _clean_description("<p>Hello&nbsp;&amp; welcome</p>") == "Hello & welcome"
    assert _clean_description(None) == ""


def test_parse_datetime_handles_formats() -> None:
    assert _parse_datetime("2026-01-02T03:04:05Z").tzinfo is not None
    assert _parse_datetime("2026-01-02T03:04:05").tzinfo is not None
    assert _parse_datetime("not-a-date") is not None  # falls back to now
    assert _parse_datetime(None) is not None


def test_normalise_adzuna_result() -> None:
    item = _payload()["results"][0]
    posting = normalise_adzuna_result(item, "in", "Data Analyst", "Bengaluru")
    assert posting["external_id"] == "1"
    assert posting["title"] == "Data Analyst"
    assert posting["company"] == "Acme Analytics"
    assert posting["description"] == "SQL & Python dashboards"
    assert posting["salary_currency"] == "INR"
    assert posting["salary_min"] == 1_000_000
    assert posting["salary_is_predicted"] is False
    assert posting["found_by"] == ["Data Analyst"]
    assert posting["search_location"] == "Bengaluru"


# ---------------------------------------------------------------------------
# Search: success, caching, retries
# ---------------------------------------------------------------------------


def test_search_success_and_cache_hit(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.url.params["what"] == "Data Analyst"
        assert request.url.params["where"] == "Bengaluru"
        return httpx.Response(200, json=_payload())

    client = _client(tmp_path, handler)
    try:
        first = client.search(query="Data Analyst", location="Bengaluru", country="in")
        assert first.cached is False
        assert first.total == 1
        assert first.postings[0]["title"] == "Data Analyst"
        assert first.source == "Adzuna (live)"

        second = client.search(query="Data Analyst", location="Bengaluru", country="in")
        assert second.cached is True
        assert calls["n"] == 1
    finally:
        client.close()


def test_search_retries_429_then_succeeds(tmp_path: Path) -> None:
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={})
        return httpx.Response(200, json=_payload())

    client = _client(tmp_path, handler, adzuna_max_retries=2)
    try:
        response = client.search(query="Data Analyst", country="in")
        assert response.cached is False
        assert state["n"] == 2
    finally:
        client.close()


def test_search_auth_error_is_not_retried(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={})

    client = _client(tmp_path, handler)
    try:
        with pytest.raises(JobsAPIError) as excinfo:
            client.search(query="Data Analyst", country="in")
        assert excinfo.value.kind == "auth_error"
        assert calls["n"] == 1
    finally:
        client.close()


def test_unsupported_country_raises_before_network(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("network should not be called")

    client = _client(tmp_path, handler)
    try:
        with pytest.raises(JobsAPIError) as excinfo:
            client.search(query="Data Analyst", country="zz")
        assert excinfo.value.kind == "unsupported_country"
    finally:
        client.close()


def test_server_error_is_retryable(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={})

    client = _client(tmp_path, handler, adzuna_max_retries=1)
    try:
        with pytest.raises(JobsAPIError) as excinfo:
            client.search(query="Data Analyst", country="in")
        assert excinfo.value.kind == "server_error"
        assert excinfo.value.retryable is True
    finally:
        client.close()


def test_circuit_breaker_opens_after_three_failures(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={})

    client = _client(tmp_path, handler, adzuna_max_retries=1)
    try:
        for _ in range(3):
            with pytest.raises(JobsAPIError):
                client.search(query="Data Analyst", country="in")
        assert client.circuit_open is True
        with pytest.raises(JobsAPIError) as excinfo:
            client.search(query="Data Analyst", country="in")
        assert excinfo.value.kind == "circuit_open"
    finally:
        client.close()


def test_stale_cache_is_served_when_api_fails(tmp_path: Path) -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_payload())

    client = _client(tmp_path, ok_handler)
    try:
        client.search(query="Data Analyst", country="in")
    finally:
        client.close()

    # Age the cached entry so it is no longer fresh, then make the API fail.
    cache = FileCache(tmp_path / "cache", ttl_hours=1)
    key = cache.make_key(
        {
            "provider": "adzuna",
            "country": "in",
            "page": 1,
            "query": "Data Analyst",
            "location": "",
            "days": 30,
            "results": 50,
        }
    )
    path = cache._path(key)
    data = __import__("json").loads(path.read_text(encoding="utf-8"))
    data["cached_at"] = time.time() - 7200
    path.write_text(__import__("json").dumps(data), encoding="utf-8")

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={})

    settings = make_settings(
        adzuna_app_id="test-id",
        adzuna_app_key="test-key",
        talent_scout_data_mode="live",
        talent_scout_cache_dir=tmp_path / "cache",
        adzuna_min_interval_seconds=0.0,
        adzuna_max_retries=1,
    )
    stale_client = AdzunaClient(
        settings,
        transport=httpx.MockTransport(fail_handler),
        cache=FileCache(tmp_path / "cache", ttl_hours=1),
        sleep=lambda _seconds: None,
    )
    try:
        response = stale_client.search(query="Data Analyst", country="in")
        assert response.cached is True
        assert "stale" in response.meta["cache"]
        assert response.postings[0]["external_id"] == "1"
    finally:
        stale_client.close()


def test_rate_limiter_sleeps_between_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("talent_scout.jobs.time.sleep", sleeps.append)
    limiter = RateLimiter(0.5)
    limiter.wait()  # first call sets the clock, no sleep expected
    limiter.wait()  # second call should wait roughly the interval
    assert len(sleeps) == 1
    limiter_zero = RateLimiter(0)
    limiter_zero.wait()
    limiter_zero.wait()
    assert len(sleeps) == 1


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------


def test_build_jobs_client_uses_fixture_in_fixture_mode() -> None:
    client = build_jobs_client(make_settings(talent_scout_data_mode="fixture"))
    assert isinstance(client, FixtureClient)


def test_build_jobs_client_requires_credentials_in_live_mode(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="ADZUNA_APP_ID"):
        build_jobs_client(
            make_settings(
                talent_scout_data_mode="live",
                adzuna_app_id="",
                adzuna_app_key="",
                talent_scout_cache_dir=tmp_path / "cache",
            )
        )
