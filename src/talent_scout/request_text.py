"""Turn a free-text hiring request into a structured ``HiringRequest``.

The LLM (or the heuristic backend) does the nuanced intake. This parser only
extracts the obvious role/location pair so the CLI and Streamlit app can accept
a sentence instead of a form. Ambiguity is deliberately preserved: the intake
node decides whether to ask a clarifying question.
"""

from __future__ import annotations

import re

from talent_scout.heuristics import (
    detect_work_mode_from_text,
    normalise_seniority,
    smart_title,
)
from talent_scout.models import HiringRequest

_LEADING_PREFIXES = (
    "we are hiring a",
    "we are hiring an",
    "we are hiring",
    "we're hiring a",
    "we're hiring an",
    "we're hiring",
    "we need to hire a",
    "we need to hire an",
    "we need to hire",
    "we need a",
    "we need an",
    "we need",
    "i need to hire a",
    "i need to hire an",
    "i need to hire",
    "i need a",
    "i need an",
    "i need",
    "i want to hire a",
    "i want to hire an",
    "i want to hire",
    "i'm looking for a",
    "i'm looking for an",
    "i'm looking for",
    "i am looking for a",
    "i am looking for an",
    "i am looking for",
    "looking for a",
    "looking for an",
    "looking for",
    "help me hire a",
    "help me hire an",
    "help me hire",
    "please find a",
    "please find an",
    "please find",
    "find me a",
    "find me an",
    "find me",
    "seeking a",
    "seeking an",
    "seeking",
    "recruiting a",
    "recruiting an",
    "recruiting",
    "hiring a",
    "hiring an",
    "hiring",
    "hire a",
    "hire an",
    "hire",
)

_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)

_TRAILING_NOISE = re.compile(
    r"\b(asap|urgent(?:ly)?|for a new team|for our team|please|thanks)\b\.?$", re.I
)


def _clean(text: str) -> str:
    value = re.sub(r"\s+", " ", (text or "").strip())
    value = value.strip(" .!;:")
    for prefix in sorted(_LEADING_PREFIXES, key=len, reverse=True):
        if value.lower().startswith(prefix):
            value = value[len(prefix) :].strip(" ,.:;-")
            break
    value = _TRAILING_NOISE.sub("", value).strip(" ,.:;-")
    value = _LEADING_ARTICLE.sub("", value).strip()
    return value


def _split_role_location(text: str) -> tuple[str, str]:
    value = _clean(text)
    if not value:
        return "", ""

    # "Data Analyst in Bangalore", "Engineer based in Texas"
    match = re.search(r"\s+(?:based\s+)?in\s+(.+)$", value, re.I)
    if match:
        role = value[: match.start()].strip(" ,")
        location = match.group(1).strip(" ,")
        if role and location:
            return role, location

    # "Data Analyst, Bangalore" / "Data Analyst - Bangalore"
    parts = [part.strip() for part in re.split(r"\s*[|,]\s*|\s+[-–—]\s+", value, maxsplit=1)]
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[0], parts[1]

    # A known city or country at the end: "Data Analyst Bangalore"
    from talent_scout.geo import CITY_COUNTRY, infer_country

    tokens = value.split()
    for cut in range(len(tokens) - 1, 0, -1):
        tail = " ".join(tokens[cut:])
        if infer_country(tail) or tail.lower() in CITY_COUNTRY:
            return " ".join(tokens[:cut]), tail
    return value, ""


def parse_request_text(text: str) -> HiringRequest:
    """Parse a sentence such as "Hiring a Data Analyst in Bangalore"."""
    raw = (text or "").strip()
    role, location = _split_role_location(raw)
    role = re.sub(r"^(?:remote|hybrid|on-?site)\s+", "", role, flags=re.I).strip(" ,()")
    role = smart_title(_LEADING_ARTICLE.sub("", role).strip())
    seniority = normalise_seniority(role) or normalise_seniority(raw)
    work_mode = detect_work_mode_from_text(raw)
    if location.lower() in {"remote", "anywhere"} and work_mode is None:
        work_mode = detect_work_mode_from_text(location)
    return HiringRequest(
        role=role,
        location=location,
        seniority=seniority,
        work_mode=work_mode,
        details=raw or None,
        raw_request=raw or None,
    )
