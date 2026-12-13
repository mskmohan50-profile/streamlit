"""Turn deterministic facts + an optional LLM draft into the final brief.

Two rules matter here:
1. Numbers and confidence tags are owned by code, not by the model.
2. Any prose containing an unsupported number is replaced with a deterministic
   template. A hallucinated "95%" never reaches the client.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime

from talent_scout.analysis.metrics import (
    confidence_for,
    evidence_urls,
    salary_band_text,
)
from talent_scout.analysis.salary import format_money
from talent_scout.geo import country_name
from talent_scout.heuristics import smart_title
from talent_scout.models import (
    QA,
    BriefDraft,
    Confidence,
    Insight,
    InsightKind,
    JobPosting,
    MarketBrief,
    MarketFacts,
    MarketSnapshot,
    Recommendation,
    RunNotes,
    SourceRef,
)


def _pct(value: float) -> str:
    return f"{value:.0%}"


def _salary_sentence(facts: MarketFacts) -> str:
    salary = facts.salary
    if not salary.has_data:
        return (
            f"Only {salary.sample_size} usable salary data point(s) were found, so pay is too opaque "
            "to recommend a defensible band"
        )
    return (
        f"Disclosed pay centres at {format_money(salary.median, salary.currency)} "
        f"(middle 50%: {format_money(salary.p25, salary.currency)}-{format_money(salary.p75, salary.currency)})"
        f", with {_pct(salary.disclosure_rate)} of postings disclosing a salary"
    )


def _summary_template(facts: MarketFacts) -> str:
    volume = facts.volume
    request = facts.request
    role = str(request.get("role") or facts.search.get("role_title") or "this role")
    # After a broaden retry the *searched* area is wider than the requested
    # area. Describe what the data actually covers, and let the run notes carry
    # the original request.
    location = str(facts.search.get("location") or request.get("location") or "the target market")
    n = volume.relevant_postings
    if n == 0:
        return (
            f"No relevant postings for {role} in {location} survived the search and relevance filters. "
            "The title or location may be too narrow, or the jobs API returned nothing; absence of postings "
            "is not evidence that the role is easy to hire."
        )
    top_skills = ", ".join(s.skill for s in facts.skills[:3]) or "no consistent skill signal"
    return (
        f"{location} shows {n} relevant postings from {volume.unique_employers} employers for {role}, "
        f"with {_pct(volume.share_recent_14d)} posted in the last 14 days. {_salary_sentence(facts)}. "
        f"The most requested skills are {top_skills}; the demand-side outlook is {facts.outlook.value.lower()}."
    )


def _confidence_rationale(facts: MarketFacts, kind: InsightKind) -> tuple[Confidence, str]:
    return confidence_for(kind, facts)


def _template_insights(facts: MarketFacts) -> dict[InsightKind, str]:
    volume = facts.volume
    salary = facts.salary
    n = volume.relevant_postings
    builders: dict[InsightKind, str] = {}

    if n:
        builders[InsightKind.DEMAND] = (
            f"{n} relevant postings from {volume.unique_employers} employers were found over the last "
            f"{facts.search.get('date_window_days', 30)} days; {volume.recent_14d} "
            f"({_pct(volume.share_recent_14d)}) were posted in the last 14 days."
        )
    else:
        builders[InsightKind.DEMAND] = (
            "No relevant postings survived the relevance filter, so demand could not be measured. "
            "Try a broader title or a larger location before concluding anything about the market."
        )

    if salary.has_data:
        builders[InsightKind.COMPENSATION] = (
            f"The disclosed annual band is {format_money(salary.p25, salary.currency)} to "
            f"{format_money(salary.p75, salary.currency)}, with a median of "
            f"{format_money(salary.median, salary.currency)}. {salary.disclosed_count} of {n} relevant "
            f"postings ({_pct(salary.disclosure_rate)}) disclose pay, so this reflects transparent employers "
            "rather than the whole market."
        )
    else:
        builders[InsightKind.COMPENSATION] = (
            f"Only {salary.sample_size} usable salary data point(s) were found across {n} relevant postings. "
            "Pay is too opaque to recommend a defensible band; ask the client for their current range."
        )

    if facts.skills:
        skill_text = ", ".join(
            f"{s.skill} ({s.count} postings, {_pct(s.share)})" for s in facts.skills[:5]
        )
        builders[InsightKind.SKILLS] = (
            f"The most requested skills are {skill_text}. Counts are once per posting, with spelling variants merged."
        )
    else:
        builders[InsightKind.SKILLS] = (
            "No skill appeared consistently enough to rank. Treat skills guidance as directional only."
        )

    if volume.top_employers:
        leader = volume.top_employers[0]
        builders[InsightKind.EMPLOYERS] = (
            f"{leader.employer} is the most active employer with {leader.count} posting(s) "
            f"({_pct(leader.share)} of the sample); the top five account for "
            f"{_pct(volume.employer_concentration_top5)} of demand across {volume.unique_employers} employers."
        )
    else:
        builders[InsightKind.EMPLOYERS] = (
            "Employer names were not available in the retrieved postings."
        )

    if volume.work_modes:
        mode = max(volume.work_modes, key=lambda name: volume.work_modes[name])
        count = volume.work_modes[mode]
        label = mode.title() if mode != "unspecified" else "Unspecified"
        builders[InsightKind.WORK_PATTERNS] = (
            f"{label} working arrangements dominate the sample ({count} of {n} postings, "
            f"{_pct(count / n) if n else '0%'}), based on language in the posting text."
        )

    if volume.seniority_signals:
        senior = sum(
            volume.seniority_signals.get(level, 0)
            for level in ("senior", "lead", "principal", "manager", "director")
        )
        builders[InsightKind.RECENCY] = (
            f"{senior} of {n} postings ({_pct(senior / n) if n else '0%'}) signal senior/lead responsibility; "
            f"the median posting is {volume.median_age_days or 0:.0f} days old."
        )

    if facts.data_quality.flags:
        builders[InsightKind.DATA_QUALITY] = (
            f"Data quality is {_pct(facts.data_quality.score)}. "
            + " ".join(facts.data_quality.flags[:3])
        )
    return builders


def _allowed_numbers(facts: MarketFacts) -> set[float]:
    values: set[float] = set()
    volume = facts.volume
    salary = facts.salary

    def add(value: float | int | None) -> None:
        if value is None:
            return
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return
        for candidate in {
            numeric,
            round(numeric),
            round(numeric, 1),
            round(numeric, 2),
            round(numeric / 1000, 1),
            round(numeric / 1_000_000, 2),
            round(numeric / 100_000, 1),
        }:
            if abs(candidate) <= 10_000_000:
                values.add(round(candidate, 3))

    for value in (
        volume.fetched_raw,
        volume.unique_postings,
        volume.relevant_postings,
        volume.analysed_postings,
        volume.duplicates_removed,
        volume.unique_employers,
        volume.unique_titles,
        volume.recent_14d,
        volume.recent_30d,
        volume.median_age_days,
    ):
        add(value)
    add(volume.share_recent_14d * 100)
    add(volume.employer_concentration_top5 * 100)
    for employer in volume.top_employers:
        add(employer.count)
        add(employer.share * 100)
    for skill in facts.skills:
        add(skill.count)
        add(skill.share * 100)
    for value in (
        salary.sample_size,
        salary.disclosed_count,
        salary.disclosure_rate * 100,
        salary.predicted_count,
        salary.median,
        salary.p25,
        salary.p75,
        salary.min,
        salary.max,
        salary.mean,
        salary.excluded_outliers,
        salary.other_currency_count,
    ):
        add(value)
    if salary.iqr_ratio is not None:
        add(salary.iqr_ratio * 100)
    for value in facts.volume.work_modes.values():
        add(value)
    for value in facts.volume.seniority_signals.values():
        add(value)
    for level in ("senior", "lead", "principal", "manager", "director"):
        add(facts.volume.seniority_signals.get(level, 0))
    senior = sum(
        facts.volume.seniority_signals.get(level, 0)
        for level in ("senior", "lead", "principal", "manager", "director")
    )
    add(senior)
    if facts.volume.relevant_postings:
        add(senior / facts.volume.relevant_postings * 100)
    add(facts.data_quality.score * 100)
    add(facts.search.get("date_window_days", 30))
    add(facts.search.get("target_postings", 60))
    add(facts.search.get("enough_threshold", 20))
    add(facts.search.get("attempts", 1))
    add(2080)
    add(260)
    # Small list ordinals are safe and common in prose ("top five").
    for small in range(0, 11):
        add(small)
    current_year = datetime.now(UTC).year
    for year in range(current_year - 3, current_year + 2):
        add(year)
    return values


_NUMBER_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])")


def _numbers_supported(text: str, allowed: set[float]) -> bool:
    for raw in _NUMBER_RE.findall(text or ""):
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            return False
        if not any(
            abs(value - candidate) <= max(0.051, abs(candidate) * 0.01) for candidate in allowed
        ):
            return False
    return True


def _valid_text(text: str | None, allowed: set[float], minimum: int = 10) -> bool:
    return bool(text and len(text.strip()) >= minimum and _numbers_supported(text, allowed))


def _required_kinds(facts: MarketFacts) -> list[InsightKind]:
    kinds = [
        InsightKind.DEMAND,
        InsightKind.COMPENSATION,
        InsightKind.SKILLS,
        InsightKind.EMPLOYERS,
    ]
    if facts.volume.work_modes and any(k != "unspecified" for k in facts.volume.work_modes):
        kinds.append(InsightKind.WORK_PATTERNS)
    if facts.volume.relevant_postings:
        kinds.append(InsightKind.RECENCY)
    if facts.data_quality.flags or facts.data_quality.score < 1.0:
        kinds.append(InsightKind.DATA_QUALITY)
    return kinds[:7]


def _posting_count_for(kind: InsightKind, facts: MarketFacts) -> int:
    if kind == InsightKind.COMPENSATION and facts.salary.sample_size:
        return facts.salary.sample_size
    return facts.volume.relevant_postings


def _evidence_for(kind: InsightKind, postings: list[JobPosting]) -> list[str]:
    if kind == InsightKind.COMPENSATION:
        paid = [
            p
            for p in postings
            if p.relevant and (p.salary_min is not None or p.salary_max is not None)
        ]
        return evidence_urls(paid, limit=4)
    return evidence_urls(postings, limit=4)


def assemble_brief(
    *,
    facts: MarketFacts,
    draft: BriefDraft,
    postings: list[JobPosting],
    questions: list[QA],
    warnings: list[str],
    assumptions: list[str],
    counters: dict[str, int],
    elapsed_seconds: float,
    data_source: str,
    provider: str,
    model_name: str,
    mode: str,
) -> MarketBrief:
    allowed = _allowed_numbers(facts)
    templates = _template_insights(facts)

    draft_by_kind: dict[InsightKind, str] = {}
    for item in draft.insights:
        if item.kind not in draft_by_kind:
            draft_by_kind[item.kind] = item.text.strip()

    insights: list[Insight] = []
    for kind in _required_kinds(facts):
        text = draft_by_kind.get(kind, "")
        if not _valid_text(text, allowed, minimum=20):
            text = templates.get(kind, "")
        if not text:
            continue
        confidence, rationale = _confidence_rationale(facts, kind)
        insights.append(
            Insight(
                kind=kind,
                text=text,
                confidence=confidence,
                confidence_rationale=rationale,
                posting_count=_posting_count_for(kind, facts),
                evidence_urls=_evidence_for(kind, postings),
            )
        )

    summary = draft.summary.strip()
    if not _valid_text(summary, allowed, minimum=40):
        summary = _summary_template(facts)

    role_title = str(facts.search.get("role_title") or facts.request.get("role") or "Role")
    suggested = smart_title(draft.suggested_title.strip() or role_title)
    if len(suggested) > 100:
        suggested = smart_title(role_title)
    if role_title.split()[0].lower() not in suggested.lower() and len(suggested.split()) < 2:
        suggested = smart_title(role_title)

    top_skills = {s.skill.lower(): s.skill for s in facts.skills}
    lead_skills: list[str] = []
    for skill in draft.lead_skills:
        canonical = top_skills.get(skill.strip().lower())
        if canonical and canonical not in lead_skills:
            lead_skills.append(canonical)
    for stat in facts.skills:
        if len(lead_skills) >= 5:
            break
        if stat.skill not in lead_skills:
            lead_skills.append(stat.skill)
    lead_skills = lead_skills[:5]

    if facts.salary.has_data:
        salary_rationale = (
            f"Advertise {format_money(facts.salary.p25, facts.salary.currency)}-"
            f"{format_money(facts.salary.p75, facts.salary.currency)} annual, around a "
            f"{format_money(facts.salary.median, facts.salary.currency)} median, and state the pay period. "
            f"Only {_pct(facts.salary.disclosure_rate)} of competing postings disclose pay, so transparency is a differentiator."
        )
    else:
        salary_rationale = (
            "There is not enough disclosed pay to recommend a band. Ask the client for their current range, "
            "publish it, and validate against candidate expectations."
        )
    if _valid_text(draft.salary_rationale, allowed, minimum=25):
        salary_rationale = draft.salary_rationale.strip()

    outlook_reason = facts.outlook_reason
    if _valid_text(draft.outlook_reason, allowed, minimum=20):
        outlook_reason = draft.outlook_reason.strip()

    limitations = list(
        dict.fromkeys(
            [
                *facts.limitations,
                *[item.strip() for item in draft.limitations if item.strip()],
            ]
        )
    )[:6]
    warnings = list(dict.fromkeys([*warnings, *facts.data_quality.flags]))
    run_notes = RunNotes(
        questions=questions,
        postings_fetched=facts.volume.fetched_raw,
        postings_relevant=facts.volume.relevant_postings,
        postings_analysed=facts.volume.analysed_postings,
        duplicates_removed=facts.volume.duplicates_removed,
        fetch_attempts=int(facts.search.get("attempts", 1)),
        search_queries=list(dict.fromkeys(facts.search.get("queries", []))),
        broaden_actions=[a for a in facts.search.get("broaden_actions", []) if a],
        assumptions=list(dict.fromkeys(assumptions))[:12],
        warnings=warnings[:12],
        data_source=data_source,
        llm_provider=provider,
        llm_model=model_name,
        mode=mode,
        generated_at=datetime.now(UTC),
        duration_seconds=round(elapsed_seconds, 2),
        llm_calls=int(counters.get("llm_calls", 0)),
        tool_calls=int(counters.get("tool_calls", 0)),
    )
    market = MarketSnapshot(
        relevant_postings=facts.volume.relevant_postings,
        analysed_postings=facts.volume.analysed_postings,
        unique_employers=facts.volume.unique_employers,
        date_window_days=int(facts.search.get("date_window_days", 30)),
        median_salary=facts.salary.median,
        currency=facts.salary.currency,
        salary_period="year",
        salary_disclosure_rate=facts.salary.disclosure_rate,
        top_skills=[s.skill for s in facts.skills[:5]],
    )
    sources = [
        SourceRef(title=p.title, company=p.company, url=p.url)
        for p in postings
        if p.relevant and p.url
    ][:5]

    request_payload = {
        **facts.request,
        "country": country_name(
            str(facts.request.get("country_code") or facts.search.get("country_code") or "")
        ),
        "role": facts.request.get("role") or facts.search.get("role_title"),
        "location": facts.request.get("location") or facts.search.get("location"),
        "searched_location": facts.search.get("location") or facts.request.get("location"),
    }
    methodology = (
        "Confidence tags are rule-based. High requires at least 40 relevant postings (and, for pay, at least 20 "
        "salary data points, 30% disclosure and an IQR/median ratio <= 0.80). Medium requires at least 12 postings "
        "(and 6 salary data points for pay). Everything else is Low. Salary is annualised to a full-time equivalent "
        "(2,080 hours / 260 days) and uses employer-disclosed pay where available. The hiring outlook is a "
        "demand-side proxy based on posting volume, employer breadth, seniority mix and concentration; candidate "
        "supply is not observed."
    )
    return MarketBrief(
        brief_id=uuid.uuid4().hex[:12],
        request=request_payload,
        market=market,
        summary=summary,
        insights=insights,
        recommendations=Recommendation(
            suggested_title=suggested,
            salary_band_text=salary_band_text(facts),
            salary_min=facts.salary.p25,
            salary_median=facts.salary.median,
            salary_max=facts.salary.p75,
            currency=facts.salary.currency,
            period="year",
            lead_skills=lead_skills,
            rationale=salary_rationale,
        ),
        hiring_outlook=facts.outlook,
        outlook_reason=outlook_reason,
        limitations=limitations,
        methodology=methodology,
        sources=sources,
        run_notes=run_notes,
    )
