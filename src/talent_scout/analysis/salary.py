"""Salary normalisation and robust summary statistics.

Job boards mix annual, monthly and hourly pay, and some "salaries" are model
predictions rather than employer disclosures. We normalise everything to an
annual full-time equivalent and keep the assumptions visible in the brief.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import median as _median

from talent_scout.geo import CURRENCY_SYMBOLS
from talent_scout.models import JobPosting, SalaryPeriod, SalaryStats

HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12

PERIOD_MULTIPLIER: dict[SalaryPeriod, float] = {
    SalaryPeriod.YEAR: 1.0,
    SalaryPeriod.MONTH: MONTHS_PER_YEAR,
    SalaryPeriod.WEEK: WEEKS_PER_YEAR,
    SalaryPeriod.DAY: DAYS_PER_YEAR,
    SalaryPeriod.HOUR: HOURS_PER_YEAR,
}

_HOURLY_RE = re.compile(r"(per\s+hour|hourly|/\s*hr\b|an\s+hour|per\s+hr\b)", re.I)
_MONTHLY_RE = re.compile(r"(per\s+month|monthly|/\s*month\b|per\s+month\b)", re.I)
_WEEKLY_RE = re.compile(r"(per\s+week|weekly|/\s*week\b)", re.I)
_DAILY_RE = re.compile(r"(per\s+day|daily|/\s*day\b|day\s+rate)", re.I)
_ANNUAL_RE = re.compile(
    r"(per\s+annum|per\s+year|annual|annually|/\s*year\b|/\s*yr\b|p\.?a\.?\b)", re.I
)
_LPA_RE = re.compile(r"\blpa\b|\blakhs?\b|\blacs?\b", re.I)

_NUM = r"(\d[\d,.]*\s*[kK]?)"
_RANGE_RE = re.compile(
    rf"(?P<cur>[$₹£€]|usd|inr|gbp|eur|aud|cad|sgd)?\s*"
    rf"(?P<lo>{_NUM})\s*(?:-|–|to)\s*(?P<hi>{_NUM})\s*"
    rf"(?P<unit>lpa|lakhs?|lacs?|k|per\s+hour|per\s+annum|per\s+month|/?\s*hr|/?\s*mo|/?\s*yr)?",
    re.I,
)
_SINGLE_RE = re.compile(
    rf"(?P<cur>[$₹£€]|usd|inr|gbp|eur|aud|cad|sgd)\s*(?P<val>{_NUM})\s*"
    rf"(?P<unit>lpa|lakhs?|lacs?|k|per\s+hour|per\s+annum|per\s+month|/?\s*hr|/?\s*mo|/?\s*yr)?",
    re.I,
)

_SALARY_HINT_RE = re.compile(
    r"(salary|compensation|ctc|package|pay\s+(?:range|band)|remuneration)", re.I
)


@dataclass(frozen=True)
class SalarySample:
    value: float
    currency: str
    predicted: bool
    period: SalaryPeriod
    source: str


def _to_float(raw: str) -> float | None:
    text = raw.strip().lower().replace(",", "").replace(" ", "")
    multiplier = 1.0
    if text.endswith("k"):
        text = text[:-1]
        multiplier = 1_000.0
    try:
        value = float(text)
    except ValueError:
        return None
    return value * multiplier


def infer_period(description: str, values: list[float], country_code: str) -> SalaryPeriod:
    text = description or ""
    if _HOURLY_RE.search(text):
        return SalaryPeriod.HOUR
    if _MONTHLY_RE.search(text):
        return SalaryPeriod.MONTH
    if _WEEKLY_RE.search(text):
        return SalaryPeriod.WEEK
    if _DAILY_RE.search(text):
        return SalaryPeriod.DAY
    if _ANNUAL_RE.search(text) or _LPA_RE.search(text):
        return SalaryPeriod.YEAR

    # Bare numbers: use magnitude as a last resort.
    positive = [v for v in values if v and v > 0]
    if positive:
        smallest = min(positive)
        if smallest < 200 and country_code in {"us", "gb", "ca", "au", "nz", "sg"}:
            return SalaryPeriod.HOUR
        if smallest < 100 and country_code == "in":
            return SalaryPeriod.HOUR
        if smallest < 5000:
            return SalaryPeriod.MONTH
    return SalaryPeriod.YEAR


def parse_salary_from_description(
    description: str, currency: str
) -> tuple[float | None, float | None, SalaryPeriod | None]:
    """Best-effort extraction when the API provides no structured salary.

    Deliberately conservative: a currency symbol or unit must be present, and
    a nearby salary word helps. Returns annualised values later.
    """
    text = description or ""
    if not text:
        return None, None, None
    if not (
        _SALARY_HINT_RE.search(text) or _LPA_RE.search(text) or re.search(r"per\s+hour", text, re.I)
    ):
        return None, None, None

    match = _RANGE_RE.search(text)
    if match:
        lo = _to_float(match.group("lo"))
        hi = _to_float(match.group("hi"))
        if lo is None or hi is None or lo <= 0 or hi <= 0:
            return None, None, None
        unit = (match.group("unit") or "").lower()
        period = _period_from_unit(unit, text, [lo, hi], currency)
        lo, hi = _apply_lakh(lo, hi, unit, currency)
        return min(lo, hi), max(lo, hi), period

    match = _SINGLE_RE.search(text)
    if match:
        value = _to_float(match.group("val"))
        if value is None or value <= 0:
            return None, None, None
        unit = (match.group("unit") or "").lower()
        period = _period_from_unit(unit, text, [value], currency)
        value, _ = _apply_lakh(value, value, unit, currency)
        return value, value, period
    return None, None, None


def _apply_lakh(lo: float, hi: float, unit: str, currency: str) -> tuple[float, float]:
    if currency == "INR" and ("lpa" in unit or "lakh" in unit or "lac" in unit):
        if lo < 1000:
            lo *= 100_000
        if hi < 1000:
            hi *= 100_000
    return lo, hi


def _period_from_unit(unit: str, text: str, values: list[float], currency: str) -> SalaryPeriod:
    if "hour" in unit or "/hr" in unit or unit.replace(" ", "") == "hr":
        return SalaryPeriod.HOUR
    if "month" in unit or "/mo" in unit:
        return SalaryPeriod.MONTH
    if "annum" in unit or "yr" in unit:
        return SalaryPeriod.YEAR
    if unit in {"lpa", "lakh", "lakhs", "lac", "lacs"}:
        return SalaryPeriod.YEAR
    if unit == "k":
        # "£60k-£75k" is annual in the vast majority of job ads.
        return SalaryPeriod.YEAR
    return infer_period(text, values, "in" if currency == "INR" else "us")


def annualise(value: float, period: SalaryPeriod) -> float:
    return value * PERIOD_MULTIPLIER.get(period, 1.0)


def _percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (same convention as numpy's default)."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _outlier_filter(values: list[float]) -> tuple[list[float], int]:
    if len(values) < 8:
        return values, 0
    q1 = _percentile(values, 0.25)
    q3 = _percentile(values, 0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return values, 0
    low = q1 - 3.0 * iqr
    high = q3 + 3.0 * iqr
    kept = [v for v in values if low <= v <= high]
    return kept, len(values) - len(kept)


def collect_salary_samples(postings: list[JobPosting], currency: str) -> list[SalarySample]:
    samples: list[SalarySample] = []
    for posting in postings:
        if not posting.relevant:
            continue
        post_currency = (posting.salary_currency or currency).upper()
        if post_currency != currency.upper():
            continue

        lo, hi = posting.salary_min, posting.salary_max
        source = posting.salary_source or "api"
        if lo is None and hi is None:
            lo, hi, period_from_text = parse_salary_from_description(posting.description, currency)
            if lo is None:
                continue
            source = "description"
        else:
            period_from_text = None

        period = posting.salary_period or period_from_text
        values = [v for v in (lo, hi) if v is not None and v > 0]
        if not values:
            continue
        period = period or infer_period(
            posting.description,
            values,
            "in" if currency == "INR" else "us",
        )
        annual_lo = annualise(lo, period) if lo else None
        annual_hi = annualise(hi, period) if hi else None
        midpoint: float | None
        if annual_lo and annual_hi:
            midpoint = (annual_lo + annual_hi) / 2
        else:
            midpoint = annual_lo or annual_hi
        if midpoint is None or midpoint <= 0:
            continue
        samples.append(
            SalarySample(
                value=midpoint,
                currency=post_currency,
                predicted=posting.salary_is_predicted,
                period=period,
                source=source,
            )
        )
    return samples


def build_salary_stats(
    postings: list[JobPosting], currency: str, relevant_count: int
) -> SalaryStats:
    samples = collect_salary_samples(postings, currency)
    other_currency_count = sum(
        1
        for p in postings
        if p.relevant
        and (p.salary_min is not None or p.salary_max is not None)
        and (p.salary_currency or currency).upper() != currency.upper()
    )
    disclosed = [s for s in samples if not s.predicted]
    predicted = [s for s in samples if s.predicted]
    hourly = sum(
        1
        for s in samples
        if s.period in {SalaryPeriod.HOUR, SalaryPeriod.DAY, SalaryPeriod.WEEK, SalaryPeriod.MONTH}
    )
    parsed = sum(1 for s in samples if s.source == "description")

    stats = SalaryStats(
        currency=currency.upper(),
        period="year",
        disclosed_count=len(disclosed),
        disclosure_rate=round(len(disclosed) / relevant_count, 4) if relevant_count else 0.0,
        predicted_count=len(predicted),
        other_currency_count=other_currency_count,
        hourly_normalised_count=hourly,
    )
    if parsed:
        stats.notes.append(
            f"{parsed} salary range(s) were parsed from posting text because the API had no structured salary."
        )
    if other_currency_count:
        stats.notes.append(
            f"{other_currency_count} posting(s) quoted a different currency and were left out of the {currency} statistics."
        )

    primary: list[SalarySample] = disclosed
    used_predicted = False
    if len(primary) < 3 and predicted:
        primary = disclosed + predicted
        used_predicted = True
        stats.notes.append(
            "Fewer than three employers disclosed pay; Adzuna's estimated salaries were included and are labelled as estimates."
        )
    if not primary:
        stats.notes.append(
            "No usable salary data. The brief reports this rather than guessing a band."
        )
        return stats

    values = [s.value for s in primary]
    values, excluded = _outlier_filter(values)
    stats.excluded_outliers = excluded
    if excluded:
        stats.notes.append(
            f"{excluded} extreme salary outlier(s) were excluded from the range using 3x IQR fences."
        )

    stats.sample_size = len(values)
    stats.median = round(_median(values), 2)
    stats.p25 = round(_percentile(values, 0.25), 2)
    stats.p75 = round(_percentile(values, 0.75), 2)
    stats.min = round(min(values), 2)
    stats.max = round(max(values), 2)
    stats.mean = round(sum(values) / len(values), 2)
    if stats.median:
        stats.iqr_ratio = round((stats.p75 - stats.p25) / stats.median, 3)
    if used_predicted:
        stats.notes.append(
            "The median and middle-50% include estimated salaries; treat as directional."
        )
    if stats.disclosure_rate < 0.3:
        stats.notes.append(
            f"Only {stats.disclosure_rate:.0%} of relevant postings disclose pay, so the band is not representative of every employer."
        )
    return stats


def format_money(value: float | None, currency: str, *, compact: bool = True) -> str:
    if value is None:
        return "n/a"
    symbol = CURRENCY_SYMBOLS.get(currency.upper(), f"{currency.upper()} ")
    if currency.upper() == "INR" and compact:
        lakhs = value / 100_000
        if lakhs >= 100:
            return f"{symbol}{lakhs / 100:.2f}Cr"
        return f"{symbol}{lakhs:.1f}L"
    if compact and value >= 1_000_000:
        return f"{symbol}{value / 1_000_000:.2f}M"
    if compact and value >= 1_000:
        return f"{symbol}{value / 1_000:.0f}k"
    return f"{symbol}{value:,.0f}"
