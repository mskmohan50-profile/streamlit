"""Markdown renderer for a finished ``MarketBrief``.

The JSON brief is the API contract; this module is the human-facing view. It is
intentionally deterministic so the same brief always renders the same way in the
CLI, Streamlit, samples and tests.
"""

from __future__ import annotations

import re
from datetime import UTC

from talent_scout.analysis.salary import format_money
from talent_scout.models import Confidence, Insight, MarketBrief

_CONFIDENCE_LABEL = {
    Confidence.HIGH: "High confidence",
    Confidence.MEDIUM: "Medium confidence",
    Confidence.LOW: "Low confidence",
}

_KIND_LABEL = {
    "demand": "Demand",
    "compensation": "Compensation",
    "skills": "Skills",
    "employers": "Employers",
    "work_patterns": "Work patterns",
    "recency": "Recency & seniority",
    "data_quality": "Data quality",
}


def _escape(value: str) -> str:
    return (value or "").replace("|", "\\|").replace("\n", " ").strip()


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _money(value: float | None, currency: str) -> str:
    return format_money(value, currency) if value is not None else "n/a"


def _confidence_badge(confidence: Confidence) -> str:
    icon = {Confidence.HIGH: "🟢", Confidence.MEDIUM: "🟡", Confidence.LOW: "🔴"}[confidence]
    return f"{icon} {_CONFIDENCE_LABEL[confidence]}"


def _insight_block(insight: Insight) -> str:
    lines = [
        f"### {_KIND_LABEL.get(insight.kind.value, insight.kind.value.title())}",
        "",
        insight.text.strip(),
        "",
        f"**Confidence:** {_confidence_badge(insight.confidence)} · "
        f"**Postings:** {insight.posting_count} · _{_escape(insight.confidence_rationale)}_",
    ]
    if insight.evidence_urls:
        links = ", ".join(
            f"[source {index}]({url})" for index, url in enumerate(insight.evidence_urls, start=1)
        )
        lines.append(f"**Evidence:** {links}")
    return "\n".join(lines)


def _questions_table(brief: MarketBrief) -> str:
    questions = brief.run_notes.questions
    if not questions:
        return ""
    lines = ["| Question | Answer |", "| --- | --- |"]
    for qa in questions:
        lines.append(f"| {_escape(qa.question)} | {_escape(qa.answer) or '_no answer_'} |")
    return "\n".join(lines)


def _attempts_table(brief: MarketBrief) -> str:
    # The Markdown only uses the public run notes; detailed attempts live in
    # run.json. Broaden actions are the human-relevant part.
    actions = brief.run_notes.broaden_actions
    if not actions:
        return ""
    lines = ["**Broadening performed:**", ""]
    lines.extend(f"- {_escape(action)}" for action in actions)
    return "\n".join(lines)


def render_markdown(brief: MarketBrief) -> str:
    notes = brief.run_notes
    request = brief.request
    role = str(request.get("role") or "Talent market")
    location = str(request.get("location") or "market")
    currency = brief.market.currency
    generated = notes.generated_at
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=UTC)
    generated_text = generated.strftime("%d %b %Y, %H:%M UTC")
    synthetic = notes.mode != "live" or "fixture" in (notes.data_source or "").lower()

    out: list[str] = [
        f"# Talent Market Brief: {role} — {location}",
        "",
        f"> **Brief ID:** `{brief.brief_id}` · **Generated:** {generated_text} · "
        f"**Data source:** {notes.data_source or 'n/a'} · **Mode:** `{notes.mode}`",
        "",
    ]
    if synthetic:
        out.extend(
            [
                "> [!IMPORTANT]",
                "> **Synthetic demo data.** This run used the bundled fixture provider, not live job "
                "postings. Numbers are reproducible and useful for testing the agent, but they are not "
                "a real market reading. Run with Adzuna credentials for a live brief.",
                "",
            ]
        )

    out.extend(
        [
            f"## Hiring outlook: {brief.hiring_outlook.value}",
            "",
            brief.outlook_reason.strip(),
            "",
            "## Summary",
            "",
            brief.summary.strip(),
            "",
            "## Market snapshot",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Relevant postings | {brief.market.relevant_postings} |",
            f"| Postings analysed | {brief.market.analysed_postings} |",
            f"| Unique employers | {brief.market.unique_employers} |",
            f"| Date window | {brief.market.date_window_days} days |",
            f"| Median disclosed pay | {_money(brief.market.median_salary, currency)} "
            f"({brief.market.salary_period}) |",
            f"| Pay disclosure rate | {_pct(brief.market.salary_disclosure_rate)} |",
            f"| Top skills | {', '.join(brief.market.top_skills) or 'n/a'} |",
            "",
            "## What the data shows",
            "",
        ]
    )

    for insight in brief.insights:
        out.extend([_insight_block(insight), ""])

    recommendation = brief.recommendations
    out.extend(
        [
            "## Recommendation",
            "",
            f"**Suggested title:** {recommendation.suggested_title}",
            "",
            f"**Advertised salary band:** {recommendation.salary_band_text}",
            "",
            f"**Lead skills:** {', '.join(recommendation.lead_skills) or 'n/a'}",
            "",
            recommendation.rationale.strip(),
            "",
            "## Sources",
            "",
        ]
    )
    if brief.sources:
        for source in brief.sources:
            title = _escape(source.title) or "Untitled posting"
            company = _escape(source.company) or "Unknown employer"
            if source.url:
                out.append(f"- [{title}]({source.url}) — {company}")
            else:
                out.append(f"- {title} — {company} (no URL returned)")
    else:
        out.append("- No source URLs were returned for this run.")

    out.extend(["", "## Limitations", ""])
    if brief.limitations:
        out.extend(f"- {_escape(item)}" for item in brief.limitations)
    else:
        out.append("- None recorded.")

    out.extend(["", "## Run notes", ""])
    out.extend(
        [
            f"- **Questions asked:** {len(notes.questions)}",
            f"- **Postings fetched (raw):** {notes.postings_fetched}",
            f"- **Postings relevant:** {notes.postings_relevant}",
            f"- **Postings analysed:** {notes.postings_analysed}",
            f"- **Duplicates removed:** {notes.duplicates_removed}",
            f"- **Fetch attempts:** {notes.fetch_attempts}",
            f"- **Search queries:** {', '.join(notes.search_queries) or 'n/a'}",
            f"- **LLM:** {notes.llm_provider}/{notes.llm_model} ({notes.llm_calls} calls)",
            f"- **Tool calls:** {notes.tool_calls}",
            f"- **Duration:** {notes.duration_seconds:.1f}s",
        ]
    )
    questions_table = _questions_table(brief)
    if questions_table:
        out.extend(["", "### Questions and answers", "", questions_table])
    attempts_table = _attempts_table(brief)
    if attempts_table:
        out.extend(["", attempts_table])
    if notes.assumptions:
        out.extend(["", "### Assumptions", ""])
        out.extend(f"- {_escape(item)}" for item in notes.assumptions)
    if notes.warnings:
        out.extend(["", "### Warnings", ""])
        out.extend(f"- {_escape(item)}" for item in notes.warnings)

    out.extend(
        [
            "",
            "## Methodology",
            "",
            brief.methodology.strip() or "Deterministic rules; see run.json for details.",
            "",
            "---",
            "",
            "_Generated by Talent Market Scout. Posting volume is a demand-side proxy; candidate "
            "supply is not observed in this brief._",
            "",
        ]
    )
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text)
