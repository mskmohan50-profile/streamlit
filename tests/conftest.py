"""Pytest fixtures shared across the suite.

Every fixture is offline: the heuristic backend and the bundled synthetic job
fixtures replace both the LLM and Adzuna, so the suite is deterministic, free
and safe to run in CI without secrets.
"""

from __future__ import annotations

import pytest

from support import make_settings
from talent_scout.config import Settings
from talent_scout.fixtures import FixtureClient


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def fixture_client() -> FixtureClient:
    return FixtureClient()
