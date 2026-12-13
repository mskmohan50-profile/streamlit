"""Skill extraction and deterministic market metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from support import make_posting
from talent_scout.analysis.metrics import (
    assess_relevance,
    build_facts,
    compute_outlook,
    confidence_for,
    dedupe_postings,
    detect_seniority,
    detect_work_mode,
    evidence_urls,
    salary_band_text,
)
from talent_scout.analysis.skills import (
    canonicalise_llm_skill,
    extract_posting_skills,
    extract_skills,
    load_taxonomy,
)
from talent_scout.models import (
    BatchSkillMention,
    Confidence,
    DedupeStats,
    HiringOutlook,
    InsightKind,
    SearchPlan,
)

# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


def test_taxonomy_is_bundled_and_has_core_skills() -> None:
    definitions = load_taxonomy()
    names = {definition.canonical for definition in definitions}
    assert {"SQL", "Python", "Power BI", "PostgreSQL"}.issubset(names)


def test_extract_skills_merges_spelling_variants() -> None:
    found = extract_skills("Postgres, PostgreSQL and powerbi; also JS.")
    assert "PostgreSQL" in found
    assert {"postgres", "postgresql"} & found["PostgreSQL"]
    assert "Power BI" in found
    assert "JavaScript" in found


def test_extract_skills_reads_the_title() -> None:
    found = extract_skills("", title="Senior Data Analyst with SQL")
    assert "SQL" in found


def test_extract_posting_skills_uses_title_and_description() -> None:
    posting = make_posting(
        title="Analytics Engineer",
        description="You will write SQL and Python against Snowflake.",
    )
    found = extract_posting_skills(posting)
    assert {"SQL", "Python", "Snowflake"}.issubset(found)


def test_llm_skill_suggestion_must_be_grounded_in_text() -> None:
    mention = BatchSkillMention(canonical="Kubernetes", aliases=["k8s"], posting_indices=[0])
    texts = {0: "We use SQL and Power BI for reporting."}
    assert canonicalise_llm_skill(mention, texts) is None


def test_llm_skill_suggestion_is_canonicalised_when_grounded() -> None:
    mention = BatchSkillMention(canonical="Postgres", aliases=[], posting_indices=[0, 1])
    texts = {0: "We use Postgres daily.", 1: "SQL and Excel."}
    result = canonicalise_llm_skill(mention, texts)
    assert result is not None
    canonical, aliases, indices = result
    assert canonical == "PostgreSQL"
    assert "postgres" in aliases
    assert indices == [0]


# ---------------------------------------------------------------------------
# Dedupe / relevance
# ---------------------------------------------------------------------------


def test_dedupe_by_source_id() -> None:
    postings = [
        make_posting(external_id="same", url="https://example.invalid/a"),
        make_posting(external_id="same", url="https://example.invalid/b", title="Data Analyst II"),
    ]
    kept, stats = dedupe_postings(postings)
    assert len(kept) == 1
    assert stats.duplicates_removed == 1
    assert stats.groups[0].reason == "same source id"


def test_dedupe_by_canonical_url_ignores_tracking_parameters() -> None:
    postings = [
        make_posting(external_id="a", url="https://Example.com/job/1?utm_source=news"),
        make_posting(external_id="b", url="https://example.com/job/1"),
    ]
    kept, stats = dedupe_postings(postings)
    assert len(kept) == 1
    assert stats.groups[0].reason == "same canonical URL"


def test_dedupe_merges_found_by() -> None:
    postings = [
        make_posting(external_id="a", found_by=["Data Analyst"]),
        make_posting(external_id="a", found_by=["BI Analyst"]),
    ]
    kept, _ = dedupe_postings(postings)
    assert kept[0].found_by == ["BI Analyst", "Data Analyst"]


def test_relevance_filters_and_explains() -> None:
    plan = SearchPlan(
        role_title="Data Analyst",
        title_variants=["Data Analyst"],
        include_terms=["data analyst", "analytics"],
        exclude_terms=["sales"],
    )
    postings = [
        make_posting(external_id="good", title="Data Analyst"),
        make_posting(external_id="sales", title="Sales Analyst"),
        make_posting(
            external_id="nurse",
            title="Registered Nurse",
            description="Patient care in a hospital.",
        ),
    ]
    assess_relevance(postings, plan)
    by_id = {posting.external_id: posting for posting in postings}
    assert by_id["good"].relevant is True
    assert by_id["sales"].relevant is False
    assert "excluded term" in (by_id["sales"].exclusion_reason or "")
    assert by_id["nurse"].relevant is False
    assert "did not match" in (by_id["nurse"].exclusion_reason or "")


def test_detect_work_mode_and_seniority() -> None:
    assert detect_work_mode(make_posting(description="This role is fully remote.")) == "remote"
    assert detect_work_mode(make_posting(description="Hybrid, two days in office.")) == "hybrid"
    assert detect_work_mode(make_posting(description="On-site in Bengaluru.")) == "onsite"
    assert detect_seniority(make_posting(title="Senior Data Analyst")) == "senior"
    assert detect_seniority(make_posting(title="Junior Data Analyst")) == "junior"
    assert detect_seniority(make_posting(title="Data Analyst")) == "mid"


# ---------------------------------------------------------------------------
# Facts / confidence / outlook
# ---------------------------------------------------------------------------


def _facts(postings, *, enough: int = 20):
    now = datetime.now(UTC)
    plan = SearchPlan(
        role_title="Data Analyst",
        location="Bengaluru, India",
        country_code="in",
        currency="INR",
        title_variants=["Data Analyst"],
        include_terms=["data analyst"],
        enough_threshold=enough,
    )
    dedupe = DedupeStats(input_count=len(postings), unique_count=len(postings))
    return build_facts(
        request={"role": "Data Analyst", "location": "Bengaluru, India"},
        plan=plan,
        all_postings=postings,
        analysed_postings=postings,
        dedupe=dedupe,
        fetch_history=[],
        batch_results=[],
        data_source="fixture (synthetic)",
        sample_capped=False,
        now=now,
    )


def test_build_facts_counts_are_deterministic() -> None:
    now = datetime.now(UTC)
    postings = [
        make_posting(
            external_id=f"job-{i}",
            company=f"Employer {i % 20}",
            salary_min=1_000_000 + i * 10_000,
            salary_max=1_100_000 + i * 10_000,
            created=now - timedelta(days=i % 10),
        )
        for i in range(60)
    ]
    facts = _facts(postings)
    assert facts.volume.relevant_postings == 60
    assert facts.volume.analysed_postings == 60
    assert facts.volume.unique_employers == 20
    assert facts.volume.recent_14d == 60
    assert facts.salary.disclosed_count == 60
    assert facts.salary.disclosure_rate == pytest.approx(1.0)
    assert facts.skills
    by_skill = {stat.skill: stat for stat in facts.skills}
    assert by_skill["SQL"].count == 60
    assert by_skill["SQL"].share == pytest.approx(1.0)
    assert facts.data_quality.score == pytest.approx(1.0)
    assert facts.outlook in set(HiringOutlook)
    assert facts.limitations


def test_confidence_is_high_for_large_clean_sample() -> None:
    now = datetime.now(UTC)
    postings = [
        make_posting(
            external_id=f"job-{i}",
            company=f"Employer {i % 20}",
            salary_min=1_000_000,
            salary_max=1_200_000,
            created=now - timedelta(days=i % 5),
        )
        for i in range(60)
    ]
    facts = _facts(postings)
    demand, rationale = confidence_for(InsightKind.DEMAND, facts)
    skills, _ = confidence_for(InsightKind.SKILLS, facts)
    compensation, _ = confidence_for(InsightKind.COMPENSATION, facts)
    assert demand == Confidence.HIGH
    assert skills == Confidence.HIGH
    assert compensation == Confidence.HIGH
    assert "60" in rationale


def test_thin_sample_is_flagged_and_low_confidence() -> None:
    now = datetime.now(UTC)
    postings = [
        make_posting(
            external_id=f"job-{i}",
            company=f"Employer {i}",
            salary_min=1_000_000,
            salary_max=1_200_000,
            created=now - timedelta(days=1),
        )
        for i in range(5)
    ]
    facts = _facts(postings, enough=20)
    assert any("Thin sample" in flag for flag in facts.data_quality.flags)
    assert confidence_for(InsightKind.DEMAND, facts)[0] == Confidence.LOW
    assert facts.outlook in {HiringOutlook.FAVOURABLE, HiringOutlook.HARD_TO_FILL}
    assert any("sufficiency threshold" in item for item in facts.limitations)


def test_compute_outlook_handles_zero_postings() -> None:
    facts = _facts([])
    outlook, reason = compute_outlook(facts)
    assert outlook == HiringOutlook.COMPETITIVE
    assert "No relevant postings" in reason


def test_evidence_urls_are_limited_and_deduplicated() -> None:
    postings = [
        make_posting(external_id=str(i), url=f"https://example.invalid/{i}") for i in range(5)
    ]
    postings.append(make_posting(external_id="dup", url="https://example.invalid/0"))
    urls = evidence_urls(postings, limit=3)
    assert len(urls) == 3
    assert len(set(urls)) == 3


def test_salary_band_text_uses_disclosed_range() -> None:
    now = datetime.now(UTC)
    postings = [
        make_posting(
            external_id=f"job-{i}",
            salary_min=1_000_000,
            salary_max=1_200_000,
            created=now - timedelta(days=1),
        )
        for i in range(10)
    ]
    facts = _facts(postings)
    band = salary_band_text(facts)
    assert "median" in band
    assert "₹" in band


def test_salary_band_text_reports_missing_data() -> None:
    facts = _facts([make_posting(description="No pay stated.", salary_min=None, salary_max=None)])
    assert "Insufficient" in salary_band_text(facts)
