"""Adzuna jobs client and the shared jobs-client interface.

Live mode calls https://api.adzuna.com/v1/api/jobs/{country}/search/{page}.
Fixture mode implements the same ``search`` signature over bundled synthetic
data, so the agent, tools and tests do not care which one is active.
"""

from __future__ import annotations

import html
import logging
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from talent_scout.cache import FileCache
from talent_scout.config import Settings
from talent_scout.geo import SUPPORTED_COUNTRIES, default_currency

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
_TAG_RE = re.compile(r"<[^>]+>")


class JobsAPIError(RuntimeError):
    def __init__(
        self, kind: str, message: str, *, retryable: bool = False, retry_after: float | None = None
    ):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass
class SearchResponse:
    postings: list[dict[str, Any]]
    total: int
    page: int
    source: str
    scenario: str = ""
    cached: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class JobsClient(Protocol):
    source: str

    def search(
        self,
        *,
        query: str,
        location: str = "",
        country: str = "in",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = 50,
    ) -> SearchResponse: ...


def _clean_description(value: str | None) -> str:
    text = html.unescape(value or "")
    text = _TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_datetime(value: Any) -> datetime:
    if not value:
        return datetime.now(UTC)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value)
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return datetime.now(UTC)


def normalise_adzuna_result(
    item: dict[str, Any], country: str, query: str, location: str
) -> dict[str, Any]:
    company = item.get("company") or {}
    company_name = company.get("display_name") if isinstance(company, dict) else str(company)
    location_obj = item.get("location") or {}
    display_location = (
        location_obj.get("display_name") if isinstance(location_obj, dict) else str(location_obj)
    )
    salary_min = item.get("salary_min")
    salary_max = item.get("salary_max")
    has_salary = salary_min is not None or salary_max is not None
    predicted = str(item.get("salary_is_predicted", "0")).lower() in {"1", "true", "yes"}
    return {
        "external_id": str(item.get("id") or ""),
        "title": _clean_description(item.get("title") or "Untitled role"),
        "company": (company_name or "Unknown employer").strip(),
        "location": (display_location or location or "").strip(),
        "description": _clean_description(item.get("description")),
        "url": str(item.get("redirect_url") or item.get("url") or ""),
        "created": _parse_datetime(item.get("created")),
        "salary_min": float(salary_min) if salary_min not in (None, "") else None,
        "salary_max": float(salary_max) if salary_max not in (None, "") else None,
        "salary_currency": default_currency(country),
        "salary_period": None,
        "salary_is_predicted": predicted,
        "salary_source": "api" if has_salary else None,
        "contract_type": item.get("contract_type"),
        "contract_time": item.get("contract_time"),
        "category": (item.get("category") or {}).get("label")
        if isinstance(item.get("category"), dict)
        else item.get("category"),
        "source": "adzuna",
        "search_query": query,
        "search_location": location,
        "found_by": [query],
    }


class RateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval = max(0.0, min_interval_seconds)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = self.min_interval - (now - self._last)
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


class AdzunaClient:
    source = "Adzuna (live)"

    def __init__(
        self,
        settings: Settings,
        *,
        cache: FileCache | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
        now=None,
    ) -> None:
        self.settings = settings
        self.settings.require_live_jobs()
        self.cache = (
            cache
            if cache is not None
            else FileCache(settings.talent_scout_cache_dir, settings.talent_scout_cache_ttl_hours)
        )
        self._sleep = sleep
        self._now = now or (lambda: datetime.now(UTC))
        self._rate = RateLimiter(settings.adzuna_min_interval_seconds)
        self._client = httpx.Client(
            timeout=httpx.Timeout(settings.adzuna_timeout_seconds, connect=8.0),
            transport=transport,
            headers={
                "User-Agent": "talent-market-scout/1.0 (+https://github.com/)",
                "Accept": "application/json",
            },
            follow_redirects=True,
        )
        self._breaker_lock = threading.Lock()
        self._consecutive_failures = 0

    @property
    def circuit_open(self) -> bool:
        with self._breaker_lock:
            return self._consecutive_failures >= 3

    def _record_failure(self) -> None:
        with self._breaker_lock:
            self._consecutive_failures += 1

    def _record_success(self) -> None:
        with self._breaker_lock:
            self._consecutive_failures = 0

    def search(
        self,
        *,
        query: str,
        location: str = "",
        country: str = "in",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = 50,
    ) -> SearchResponse:
        country = (country or self.settings.adzuna_country).lower()
        if country not in SUPPORTED_COUNTRIES:
            raise JobsAPIError(
                "unsupported_country",
                f"Adzuna does not support country code '{country}'. Supported: {', '.join(sorted(SUPPORTED_COUNTRIES))}.",
            )
        page = max(1, min(int(page), 10))
        results_per_page = max(1, min(int(results_per_page), 50))
        max_days_old = max(1, min(int(max_days_old), 180))
        params: dict[str, str | int | float | bool | None] = {
            "app_id": self.settings.adzuna_app_id,
            "app_key": self.settings.adzuna_app_key,
            "results_per_page": results_per_page,
            "what": query,
            "max_days_old": max_days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        if location:
            params["where"] = location
        key = self.cache.make_key(
            {
                "provider": "adzuna",
                "country": country,
                "page": page,
                "query": query,
                "location": location,
                "days": max_days_old,
                "results": results_per_page,
            }
        )
        cached = self.cache.get(key)
        if cached:
            payload = cached.get("payload") or {}
            return self._response_from_payload(
                payload, country, query, location, page, cached=True, meta={"cache": "fresh"}
            )

        if self.circuit_open:
            stale = self.cache.get_stale(key)
            if stale:
                return self._response_from_payload(
                    stale.get("payload") or {},
                    country,
                    query,
                    location,
                    page,
                    cached=True,
                    meta={
                        "cache": "stale",
                        "warning": "Adzuna circuit breaker open; served a stale cached response.",
                    },
                )
            raise JobsAPIError(
                "circuit_open",
                "Adzuna failed three times in a row; stopping to avoid a retry storm.",
            )

        url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
        last_error: Exception | None = None
        for attempt in range(max(1, self.settings.adzuna_max_retries)):
            self._rate.wait()
            try:
                response = self._client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                logger.warning(
                    "Adzuna transport error (%s/%s): %s",
                    attempt + 1,
                    self.settings.adzuna_max_retries,
                    exc,
                )
                if attempt + 1 < self.settings.adzuna_max_retries:
                    self._sleep(min(8.0, 0.5 * (2**attempt)) + random.uniform(0, 0.2))
                    continue
                break

            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError as exc:
                    last_error = exc
                    break
                self._record_success()
                self.cache.set(key, payload)
                return self._response_from_payload(
                    payload, country, query, location, page, cached=False, meta={"cache": "miss"}
                )

            if response.status_code in {429, 500, 502, 503, 504}:
                retry_after = None
                header = response.headers.get("Retry-After")
                if header:
                    try:
                        retry_after = float(header)
                    except ValueError:
                        retry_after = None
                last_error = JobsAPIError(
                    "rate_limited" if response.status_code == 429 else "server_error",
                    f"Adzuna returned HTTP {response.status_code}.",
                    retryable=True,
                    retry_after=retry_after,
                )
                logger.warning("Adzuna HTTP %s on attempt %s", response.status_code, attempt + 1)
                if attempt + 1 < self.settings.adzuna_max_retries:
                    wait = retry_after if retry_after is not None else min(8.0, 0.5 * (2**attempt))
                    self._sleep(min(wait, 10.0) + random.uniform(0, 0.2))
                    continue
                break

            # 4xx other than 429: do not retry.
            if response.status_code in {401, 403}:
                raise JobsAPIError(
                    "auth_error",
                    "Adzuna rejected the credentials. Check ADZUNA_APP_ID and ADZUNA_APP_KEY.",
                )
            raise JobsAPIError(
                "client_error",
                f"Adzuna returned HTTP {response.status_code}: {response.text[:200]}",
            )

        self._record_failure()
        stale = self.cache.get_stale(key)
        if stale:
            return self._response_from_payload(
                stale.get("payload") or {},
                country,
                query,
                location,
                page,
                cached=True,
                meta={
                    "cache": "stale",
                    "warning": f"Adzuna request failed ({last_error}); served a stale cached response instead.",
                },
            )
        if isinstance(last_error, JobsAPIError):
            raise last_error
        raise JobsAPIError(
            "network_error",
            f"Adzuna request failed after retries: {last_error or 'unknown error'}",
            retryable=True,
        )

    def _response_from_payload(
        self,
        payload: dict[str, Any],
        country: str,
        query: str,
        location: str,
        page: int,
        *,
        cached: bool,
        meta: dict[str, Any],
    ) -> SearchResponse:
        results = payload.get("results") or []
        postings = [normalise_adzuna_result(item, country, query, location) for item in results]
        return SearchResponse(
            postings=postings,
            total=int(payload.get("count") or len(postings)),
            page=page,
            source=self.source,
            cached=cached,
            meta={**meta, "country": country, "query": query, "location": location},
        )

    def close(self) -> None:
        self._client.close()


def build_jobs_client(
    settings: Settings, *, transport: httpx.BaseTransport | None = None
) -> JobsClient:
    mode = settings.resolved_data_mode()
    if mode == "fixture":
        from talent_scout.fixtures import FixtureClient

        return FixtureClient()
    settings.require_live_jobs()
    return AdzunaClient(settings, transport=transport)
