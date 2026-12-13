"""Request parsing and geography helpers."""

from __future__ import annotations

import pytest

from talent_scout.geo import (
    city_from_scope_answer,
    country_name,
    default_currency,
    expand_location,
    infer_country,
    is_broad_location,
    location_scope_options,
)
from talent_scout.models import WorkMode
from talent_scout.request_text import parse_request_text


@pytest.mark.parametrize(
    ("text", "role", "location"),
    [
        ("Hiring a Data Analyst in Bengaluru, India", "Data Analyst", "Bengaluru, India"),
        ("We need an Engineer in Texas", "Engineer", "Texas"),
        ("Data Analyst, Bangalore", "Data Analyst", "Bangalore"),
        ("Find me a Product Manager based in London", "Product Manager", "London"),
        ("Senior Data Analyst - London", "Senior Data Analyst", "London"),
    ],
)
def test_parse_role_and_location(text: str, role: str, location: str) -> None:
    request = parse_request_text(text)
    assert request.role == role
    assert request.location == location
    assert request.raw_request == text


def test_parse_detects_remote_and_seniority() -> None:
    request = parse_request_text("Remote Senior Data Analyst in London")
    assert request.work_mode == WorkMode.REMOTE
    assert request.seniority == "senior"
    assert request.role == "Senior Data Analyst"


def test_parse_keeps_unknown_location() -> None:
    request = parse_request_text("Data Analyst in Atlantis")
    assert request.role == "Data Analyst"
    assert request.location == "Atlantis"


@pytest.mark.parametrize(
    ("location", "country"),
    [
        ("Bengaluru, India", "in"),
        ("Bangalore", "in"),
        ("Austin, TX", "us"),
        ("Texas", "us"),
        ("London", "gb"),
        ("Berlin", "de"),
        ("Toronto", "ca"),
        ("Sydney", "au"),
        ("Remote", None),
        ("Atlantis", None),
    ],
)
def test_infer_country(location: str, country: str | None) -> None:
    guess = infer_country(location)
    assert (guess.country_code if guess else None) == country


def test_explicit_country_wins() -> None:
    guess = infer_country("Bengaluru", explicit="us")
    assert guess is not None
    assert guess.country_code == "us"
    assert guess.reason == "explicit country code"


def test_currency_and_country_names() -> None:
    assert default_currency("in") == "INR"
    assert default_currency("us") == "USD"
    assert default_currency("xx", fallback="EUR") == "EUR"
    assert country_name("gb") == "United Kingdom"
    assert country_name("zz") == "ZZ"


def test_broad_locations() -> None:
    assert is_broad_location("Texas") is True
    assert is_broad_location("India") is True
    assert is_broad_location("Remote") is True
    assert is_broad_location("Austin, TX") is False


def test_expand_location_adds_country_only_when_needed() -> None:
    assert expand_location("Bengaluru", "in") == "Bengaluru, India"
    assert expand_location("Austin, TX", "us") == "Austin, TX"
    assert expand_location("India", "in") == "India"
    assert expand_location("", "us") == "United States"


def test_location_scope_options_for_texas() -> None:
    options = location_scope_options("Texas")
    assert "Austin metro" in options
    assert len(options) >= 3


def test_city_from_scope_answer() -> None:
    assert city_from_scope_answer("Austin metro") == "Austin, TX"
    assert city_from_scope_answer("Bangalore") == "Bangalore"
    assert city_from_scope_answer("Statewide (Texas)") is None
    assert city_from_scope_answer("Nationwide (US)") is None
