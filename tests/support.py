"""Shared test helpers (not collected as tests)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from talent_scout.config import Settings
from talent_scout.models import JobPosting, SalaryPeriod


def make_settings(**overrides: Any) -> Settings:
    """Settings that never touch the network or a real provider."""
    base: dict[str, Any] = {
        "talent_scout_llm_provider": "heuristic",
        "talent_scout_llm_model": "deterministic-rules-v1",
        "talent_scout_data_mode": "fixture",
        "talent_scout_log_level": "WARNING",
        "talent_scout_cache_dir": Path(".cache/test"),
        "talent_scout_user_id": "test-user",
        "talent_scout_target_postings": 60,
        "talent_scout_enough_threshold": 20,
        "talent_scout_max_fetch_attempts": 3,
        "talent_scout_max_tool_calls": 10,
        "talent_scout_batch_size": 50,
        "talent_scout_max_postings": 500,
        "adzuna_app_id": "",
        "adzuna_app_key": "",
    }
    base.update(overrides)
    return Settings(**base)


def make_posting(**overrides: Any) -> JobPosting:
    data: dict[str, Any] = {
        "external_id": "job-1",
        "title": "Data Analyst",
        "company": "Acme Analytics",
        "location": "Bengaluru, India",
        "description": "Build SQL dashboards with Power BI, Python and Excel.",
        "url": "https://example.invalid/job-1",
        "salary_currency": "INR",
        "salary_period": SalaryPeriod.YEAR,
    }
    data.update(overrides)
    return JobPosting(**data)
