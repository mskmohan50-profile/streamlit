"""Salary normalisation, parsing and robust statistics."""

from __future__ import annotations

import pytest

from support import make_posting
from talent_scout.analysis.salary import (
    annualise,
    build_salary_stats,
    format_money,
    infer_period,
    parse_salary_from_description,
)
from talent_scout.models import SalaryPeriod


@pytest.mark.parametrize(
    ("period", "value", "expected"),
    [
        (SalaryPeriod.YEAR, 100_000, 100_000),
        (SalaryPeriod.MONTH, 5_000, 60_000),
        (SalaryPeriod.WEEK, 1_000, 52_000),
        (SalaryPeriod.DAY, 400, 104_000),
        (SalaryPeriod.HOUR, 50, 104_000),
    ],
)
def test_annualise(period: SalaryPeriod, value: float, expected: float) -> None:
    assert annualise(value, period) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "currency", "low", "high", "period"),
    [
        ("Compensation: INR 12-15 lakhs per annum", "INR", 1_200_000, 1_500_000, SalaryPeriod.YEAR),
        ("Salary $120,000 - 150,000 per year", "USD", 120_000, 150_000, SalaryPeriod.YEAR),
        ("Compensation: $35 per hour", "USD", 35, 35, SalaryPeriod.HOUR),
        ("Salary $8,000 per month", "USD", 8_000, 8_000, SalaryPeriod.MONTH),
    ],
)
def test_parse_salary_from_description(
    text: str, currency: str, low: float, high: float, period: SalaryPeriod
) -> None:
    lo, hi, parsed_period = parse_salary_from_description(text, currency)
    assert lo == pytest.approx(low)
    assert hi == pytest.approx(high)
    assert parsed_period == period


def test_parse_salary_requires_a_hint() -> None:
    assert parse_salary_from_description("We build dashboards in SQL.", "USD") == (
        None,
        None,
        None,
    )


def test_infer_period_uses_magnitude_and_words() -> None:
    assert infer_period("hourly rate", [35], "us") == SalaryPeriod.HOUR
    assert infer_period("monthly retainer", [5000], "us") == SalaryPeriod.MONTH
    assert infer_period("annual package", [100000], "us") == SalaryPeriod.YEAR
    assert infer_period("", [35], "us") == SalaryPeriod.HOUR


def test_build_salary_stats_basic() -> None:
    postings = [
        make_posting(external_id=f"job-{i}", salary_min=1_000_000, salary_max=1_500_000)
        for i in range(5)
    ]
    stats = build_salary_stats(postings, "INR", relevant_count=5)
    assert stats.currency == "INR"
    assert stats.period == "year"
    assert stats.sample_size == 5
    assert stats.disclosed_count == 5
    assert stats.disclosure_rate == pytest.approx(1.0)
    assert stats.median == pytest.approx(1_250_000)
    assert stats.p25 is not None and stats.p75 is not None
    assert stats.p25 <= stats.median <= stats.p75
    assert stats.has_data is True


def test_predicted_salaries_are_not_counted_as_disclosures() -> None:
    postings = [
        make_posting(external_id="a", salary_min=1_000_000, salary_max=1_200_000),
        make_posting(
            external_id="b",
            salary_min=1_100_000,
            salary_max=1_300_000,
            salary_is_predicted=True,
        ),
    ]
    stats = build_salary_stats(postings, "INR", relevant_count=2)
    assert stats.disclosed_count == 1
    assert stats.predicted_count == 1
    # Fewer than three disclosures: predicted values top up the sample, labelled.
    assert stats.sample_size == 2
    assert any("estimated" in note.lower() for note in stats.notes)


def test_other_currency_postings_are_excluded() -> None:
    postings = [
        make_posting(external_id="a", salary_min=1_000_000, salary_max=1_200_000),
        make_posting(
            external_id="b",
            salary_min=100_000,
            salary_max=120_000,
            salary_currency="USD",
        ),
    ]
    stats = build_salary_stats(postings, "INR", relevant_count=2)
    assert stats.other_currency_count == 1
    assert any("different currency" in note for note in stats.notes)


def test_outliers_are_trimmed_with_iqr_fences() -> None:
    postings = [
        make_posting(
            external_id=f"job-{i}",
            salary_min=1_000_000 + i * 10_000,
            salary_max=1_050_000 + i * 10_000,
        )
        for i in range(9)
    ]
    postings.append(
        make_posting(external_id="outlier", salary_min=9_000_000, salary_max=10_000_000)
    )
    stats = build_salary_stats(postings, "INR", relevant_count=10)
    assert stats.excluded_outliers >= 1
    assert stats.max is not None and stats.max < 3_000_000
    assert any("outlier" in note for note in stats.notes)


def test_missing_salary_is_reported_not_guessed() -> None:
    postings = [
        make_posting(external_id=f"job-{i}", description="No pay information here.")
        for i in range(4)
    ]
    stats = build_salary_stats(postings, "INR", relevant_count=4)
    assert stats.has_data is False
    assert stats.median is None
    assert any("No usable salary data" in note for note in stats.notes)


def test_format_money() -> None:
    assert format_money(1_250_000, "INR") == "₹12.5L"
    assert format_money(125_000, "USD") == "$125k"
    assert format_money(None, "USD") == "n/a"
    assert "12.5L" in format_money(1_250_000, "INR")
