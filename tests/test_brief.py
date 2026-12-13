"""Brief assembly: numeric grounding, confidence, outlook and rendering."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from support import make_posting
from talent_scout.analysis.metrics import build_facts
from talent_scout.brief import assemble_brief
from talent_scout.models import (
    QA,
    BriefDraft,
    DedupeStats,
    DraftInsight,
    HiringOutlook,
    InsightKind,
    SearchPlan,
)
from talent_scout.render import render_markdown


def _postings(count: int = 30, *, salary: bool = True):
    now = datetime.now(UTC)
    postings = []
    for index in range(count):
        extra = {}
        if salary:
            extra = {
                "salary_min": 1_000_000 + index * 20_000,
                "salary_max": 1_300_000 + index * 20_000,
            }
        postings.append(
            make_posting(
                external_id=f"job-{index}",
                company=f"Employer {index % 12}",
                title="Data Analyst" if index % 3 else "Senior Data Analyst",
                description="Build SQL dashboards with Power BI, Python and Excel for stakeholders.",
                created=now - timedelta(days=index % 10),
                **extra,
            )
        )
    return postings


def _facts(postings, *, enough: int = 20, attempts: int = 1):
    plan = SearchPlan(
        role_title="Data Analyst",
        location="Bengaluru, India",
        country_code="in",
        currency="INR",
        title_variants=["Data Analyst"],
        include_terms=["data analyst"],
        enough_threshold=enough,
        max_days_old=30,
    )
    dedupe = DedupeStats(input_count=len(postings), unique_count=len(postings))
    return build_facts(
        request={
            "role": "Data Analyst",
            "location": "Bengaluru, India",
            "country_code": "in",
        },
        plan=plan,
        all_postings=postings,
        analysed_postings=postings,
        dedupe=dedupe,
        fetch_history=[{"attempt": i + 1} for i in range(attempts)],
        batch_results=[],
        data_source="fixture (synthetic)",
        sample_capped=False,
    )


def _assemble(facts, draft, postings, *, questions=None):
    return assemble_brief(
        facts=facts,
        draft=draft,
        postings=postings,
        questions=questions or [],
        warnings=[],
        assumptions=["Assumed a 30-day window."],
        counters={"llm_calls": 3, "tool_calls": 2},
        elapsed_seconds=1.5,
        data_source="fixture (synthetic)",
        provider="heuristic",
        model_name="deterministic-rules-v1",
        mode="fixture",
    )


def _empty_draft(**overrides) -> BriefDraft:
    data = {
        "summary": "A short but valid draft summary for the role in the target market.",
        "insights": [],
        "suggested_title": "Data Analyst",
        "lead_skills": [],
    }
    data.update(overrides)
    return BriefDraft(**data)


def test_hallucinated_summary_number_is_replaced_with_template() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    draft = _empty_draft(
        summary="95% of candidates will accept this offer within two weeks, guaranteed."
    )
    brief = _assemble(facts, draft, postings)
    assert "95%" not in brief.summary
    assert str(facts.volume.relevant_postings) in brief.summary


def test_supported_draft_summary_is_kept() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    draft = _empty_draft(
        summary=f"The market shows {facts.volume.relevant_postings} relevant postings from "
        f"{facts.volume.unique_employers} employers, which is a healthy sample for hiring."
    )
    brief = _assemble(facts, draft, postings)
    assert brief.summary == draft.summary


def test_hallucinated_insight_is_replaced_and_supported_one_kept() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    supported = (
        f"Demand is steady: {facts.volume.relevant_postings} relevant postings in the window."
    )
    draft = _empty_draft(
        insights=[
            DraftInsight(kind=InsightKind.DEMAND, text=supported),
            DraftInsight(kind=InsightKind.SKILLS, text="There are 777 open roles right now."),
        ]
    )
    brief = _assemble(facts, draft, postings)
    by_kind = {insight.kind: insight for insight in brief.insights}
    assert by_kind[InsightKind.DEMAND].text == supported
    assert "777" not in by_kind[InsightKind.SKILLS].text


def test_insights_have_confidence_and_posting_counts() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    brief = _assemble(facts, _empty_draft(), postings)
    kinds = [insight.kind for insight in brief.insights]
    assert len(kinds) == len(set(kinds))
    assert len(brief.insights) <= 7
    for insight in brief.insights:
        assert insight.confidence.value in {"high", "medium", "low"}
        assert insight.confidence_rationale
        assert insight.posting_count >= 0
        assert insight.text
    compensation = next(
        insight for insight in brief.insights if insight.kind == InsightKind.COMPENSATION
    )
    assert compensation.posting_count == facts.salary.sample_size


def test_recommendation_skills_are_canonical_and_deduplicated() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    draft = _empty_draft(lead_skills=["sql", "SQL", "not-a-real-skill", "Python"])
    brief = _assemble(facts, draft, postings)
    skills = brief.recommendations.lead_skills
    assert "SQL" in skills
    assert "Python" in skills
    assert len(skills) == len(set(skills))
    assert len(skills) <= 5


def test_suggested_title_falls_back_to_role_title() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    brief = _assemble(facts, _empty_draft(suggested_title=""), postings)
    assert "Data Analyst" in brief.recommendations.suggested_title


def test_exactly_one_hiring_outlook_and_reason() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    brief = _assemble(facts, _empty_draft(), postings)
    assert isinstance(brief.hiring_outlook, HiringOutlook)
    assert brief.outlook_reason
    # The enum carries exactly one value, never a list of conflicting outlooks.
    assert brief.hiring_outlook.value in {outlook.value for outlook in HiringOutlook}


def test_run_notes_capture_questions_and_attempts() -> None:
    postings = _postings(30)
    facts = _facts(postings, attempts=2)
    question = QA(
        question_id="role_scope", field="role", question="Which role?", answer="Data Analyst"
    )
    brief = _assemble(facts, _empty_draft(), postings, questions=[question])
    assert brief.run_notes.questions[0].answer == "Data Analyst"
    assert brief.run_notes.fetch_attempts == 2
    assert brief.run_notes.data_source == "fixture (synthetic)"
    assert brief.run_notes.mode == "fixture"
    assert "demand-side proxy" in brief.methodology


def test_thin_data_is_handled_without_a_salary_guess() -> None:
    postings = [
        make_posting(
            external_id="a", description="No pay stated.", salary_min=None, salary_max=None
        )
    ]
    facts = _facts(postings, enough=20)
    brief = _assemble(facts, _empty_draft(), postings)
    assert brief.hiring_outlook in {HiringOutlook.FAVOURABLE, HiringOutlook.HARD_TO_FILL}
    assert "Insufficient" in brief.recommendations.salary_band_text
    assert brief.recommendations.salary_median is None
    assert brief.market.salary_disclosure_rate == 0.0
    assert any("sufficiency threshold" in item for item in brief.limitations)


def test_no_postings_at_all_does_not_crash() -> None:
    facts = _facts([], enough=20)
    brief = _assemble(facts, _empty_draft(), [])
    assert brief.market.relevant_postings == 0
    assert brief.insights
    assert brief.limitations


def test_render_markdown_is_complete_and_labels_synthetic_data() -> None:
    postings = _postings(30)
    facts = _facts(postings)
    brief = _assemble(facts, _empty_draft(), postings)
    markdown = render_markdown(brief)
    assert markdown.count("## Hiring outlook") == 1
    for heading in (
        "## Summary",
        "## Market snapshot",
        "## What the data shows",
        "## Recommendation",
        "## Sources",
        "## Limitations",
        "## Run notes",
        "## Methodology",
    ):
        assert heading in markdown
    assert "Synthetic demo data" in markdown
    assert brief.brief_id in markdown
    assert "🟢" in markdown or "🟡" in markdown or "🔴" in markdown


@pytest.mark.parametrize("count", [3, 30, 120])
def test_brief_id_is_short_and_unique(count: int) -> None:
    postings = _postings(count)
    facts = _facts(postings)
    first = _assemble(facts, _empty_draft(), postings)
    second = _assemble(facts, _empty_draft(), postings)
    assert len(first.brief_id) == 12
    assert first.brief_id != second.brief_id
