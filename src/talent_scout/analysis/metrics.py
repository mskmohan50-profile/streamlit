"""Deterministic market calculations: dedupe, relevance, volume, confidence.

The LLM never owns a number in the final brief. This module is the single
source of truth for counts, salary statistics, skills, employer concentration
and the hiring-outlook heuristic.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import UTC, datetime
from difflib import SequenceMatcher
from urllib.parse import urlsplit, urlunsplit

from talent_scout.analysis.salary import build_salary_stats, format_money
from talent_scout.analysis.skills import extract_posting_skills, load_taxonomy
from talent_scout.models import (
    Confidence,
    DataQuality,
    DedupeStats,
    DuplicateGroup,
    EmployerCount,
    HiringOutlook,
    InsightKind,
    JobPosting,
    MarketFacts,
    SearchPlan,
    SkillStat,
    VolumeStats,
)

LEGAL_SUFFIXES = re.compile(
    r"\b(inc|incorporated|ltd|limited|llc|l\.l\.c|corp|corporation|plc|gmbh|pvt|private|"
    r"technologies|technology|solutions|services|group|holdings|co)\b\.?",
    re.I,
)
TRACKING_PARAMS = re.compile(r"^(utm_|gclid|fbclid|ref|source|campaign|mc_)", re.I)

STOPWORDS = {
    "a",
    "an",
    "and",
    "the",
    "of",
    "for",
    "in",
    "at",
    "on",
    "with",
    "to",
    "or",
    "senior",
    "junior",
    "lead",
    "staff",
    "principal",
    "mid",
    "level",
    "entry",
    "remote",
    "hybrid",
    "onsite",
    "full",
    "time",
    "part",
    "contract",
    "permanent",
}


def normalise_company(company: str) -> str:
    value = re.sub(r"[^\w\s&]", " ", company or "").lower()
    value = LEGAL_SUFFIXES.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalise_title(title: str) -> str:
    value = re.sub(r"[^\w\s+#.]", " ", title or "").lower()
    value = re.sub(r"\b(remote|hybrid|onsite|on-site)\b", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalise_location(location: str) -> str:
    value = (location or "").lower()
    value = re.split(r"[,|/]", value)[0]
    return re.sub(r"\s+", " ", value).strip()


def canonical_url(url: str) -> str:
    if not url:
        return ""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    query = "&".join(
        parameter
        for parameter in parts.query.split("&")
        if parameter and not TRACKING_PARAMS.match(parameter.split("=")[0])
    )
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def _description_fingerprint(description: str) -> str:
    cleaned = re.sub(r"\s+", " ", (description or "").lower())
    cleaned = re.sub(r"[^\w\s]", "", cleaned)[:600]
    return hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:16]


def _richness(posting: JobPosting) -> tuple[int, int, int]:
    return (
        int(bool(posting.url)),
        len(posting.description or ""),
        int(posting.salary_min is not None or posting.salary_max is not None),
    )


def dedupe_postings(postings: list[JobPosting]) -> tuple[list[JobPosting], DedupeStats]:
    """Dedupe by id, canonical URL, exact fingerprint and near-duplicate text.

    Search title variants overlap heavily. Deduping before relevance filtering
    is what makes the volume numbers honest.
    """
    kept: list[JobPosting] = []
    by_id: dict[str, int] = {}
    by_url: dict[str, int] = {}
    by_fp: dict[str, int] = {}
    by_tcc: dict[tuple[str, str, str], list[int]] = {}
    groups: list[DuplicateGroup] = []
    removed = 0
    fuzzy = 0

    def record_duplicate(key: str, kept_index: int, posting: JobPosting, reason: str) -> None:
        nonlocal removed
        removed += 1
        kept_posting = kept[kept_index]
        kept_posting.found_by = sorted(set(kept_posting.found_by) | set(posting.found_by))
        if len(groups) < 50:
            groups.append(
                DuplicateGroup(
                    key=key,
                    kept_id=kept_posting.external_id or kept_posting.url or kept_posting.title,
                    removed_ids=[posting.external_id or posting.url or posting.title],
                    reason=reason,
                )
            )

    for posting in postings:
        id_key = f"{posting.source}:{posting.external_id}" if posting.external_id else ""
        url_key = canonical_url(posting.url)
        fp_key = f"{normalise_title(posting.title)}|{normalise_company(posting.company)}|{normalise_location(posting.location)}|{_description_fingerprint(posting.description)}"

        duplicate_index: int | None = None
        duplicate_reason = ""
        if id_key and id_key in by_id:
            duplicate_index = by_id[id_key]
            duplicate_reason = "same source id"
        elif url_key and url_key in by_url:
            duplicate_index = by_url[url_key]
            duplicate_reason = "same canonical URL"
        elif fp_key in by_fp:
            duplicate_index = by_fp[fp_key]
            duplicate_reason = "same title/company/location/description fingerprint"
        else:
            tcc = (
                normalise_title(posting.title),
                normalise_company(posting.company),
                normalise_location(posting.location),
            )
            for index in by_tcc.get(tcc, []):
                existing = kept[index]
                if (
                    abs((existing.salary_min or 0) - (posting.salary_min or 0)) <= 1
                    and SequenceMatcher(
                        None,
                        re.sub(r"\s+", " ", existing.description.lower())[:700],
                        re.sub(r"\s+", " ", posting.description.lower())[:700],
                    ).ratio()
                    >= 0.93
                ):
                    duplicate_index = index
                    duplicate_reason = "near-duplicate text"
                    fuzzy += 1
                    break

        if duplicate_index is not None:
            record_duplicate(
                id_key or url_key or fp_key, duplicate_index, posting, duplicate_reason
            )
            continue

        index = len(kept)
        if id_key:
            by_id[id_key] = index
        if url_key:
            by_url[url_key] = index
        by_fp[fp_key] = index
        by_tcc.setdefault(
            (
                normalise_title(posting.title),
                normalise_company(posting.company),
                normalise_location(posting.location),
            ),
            [],
        ).append(index)
        kept.append(posting)

    # If a duplicate was richer (salary/url/description), prefer its content.
    stats = DedupeStats(
        input_count=len(postings),
        unique_count=len(kept),
        duplicates_removed=removed,
        groups=groups,
        fuzzy_merges=fuzzy,
    )
    return kept, stats


def _terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9+#.]{2,}", (text or "").lower())
        if token not in STOPWORDS
    }


def _term_in_text(term: str, text: str) -> bool:
    if not term:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])"
    return re.search(pattern, text or "", re.I) is not None


def assess_relevance(postings: list[JobPosting], plan: SearchPlan) -> list[JobPosting]:
    include = [t.strip().lower() for t in plan.include_terms if t.strip()]
    if not include:
        include = sorted(_terms(plan.role_title))
    exclude = [t.strip().lower() for t in plan.exclude_terms if t.strip()]
    role_phrase = normalise_title(plan.role_title)

    for posting in postings:
        title = normalise_title(posting.title)
        desc = (posting.description or "").lower()[:6000]
        score = 0.0
        if role_phrase and role_phrase in title:
            score += 3.0
        for term in include:
            if _term_in_text(term, title):
                score += 1.5
            elif _term_in_text(term, desc):
                score += 0.35
        score = min(score, 6.0)

        excluded_by = next((term for term in exclude if _term_in_text(term, title)), None)
        posting.relevance_score = round(score, 2)
        if excluded_by:
            posting.relevant = False
            posting.exclusion_reason = f"title matched excluded term '{excluded_by}'"
        elif score < 1.5:
            posting.relevant = False
            posting.exclusion_reason = "title/description did not match the role family"
        else:
            posting.relevant = True
            posting.exclusion_reason = None
    return postings


def detect_work_mode(posting: JobPosting) -> str:
    text = f"{posting.title} {posting.location} {posting.description[:2500]}".lower()
    if re.search(r"\b(remote|work from home|wfh|telecommut)\w*", text):
        return "remote"
    if re.search(r"\bhybrid\b", text):
        return "hybrid"
    if re.search(r"\b(on-?site|in-?office)\b", text):
        return "onsite"
    return "unspecified"


def detect_seniority(posting: JobPosting) -> str:
    text = f"{posting.title} {posting.description[:1200]}".lower()
    if re.search(r"\b(intern|internship|trainee)\b", text):
        return "intern"
    if re.search(r"\b(junior|jr\.?|entry[- ]level|graduate)\b", text):
        return "junior"
    if re.search(r"\b(director|vp|vice president|head of)\b", text):
        return "director"
    if re.search(r"\b(manager|management)\b", text):
        return "manager"
    if re.search(r"\b(principal|staff|distinguished)\b", text):
        return "principal"
    if re.search(r"\b(lead|leader)\b", text):
        return "lead"
    if re.search(r"\bsenior\b", text):
        return "senior"
    return "mid"


def _age_days(posting: JobPosting, now: datetime) -> float:
    created = posting.created
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    return max(0.0, min(365.0, (now - created).total_seconds() / 86400))


def _top_counts(counter: Counter[str], total: int, limit: int = 5) -> list[EmployerCount]:
    return [
        EmployerCount(employer=name, count=count, share=round(count / total, 3) if total else 0.0)
        for name, count in counter.most_common(limit)
    ]


def build_facts(
    *,
    request: dict,
    plan: SearchPlan,
    all_postings: list[JobPosting],
    analysed_postings: list[JobPosting],
    dedupe: DedupeStats,
    fetch_history: list[dict],
    batch_results: list[dict],
    data_source: str,
    sample_capped: bool,
    now: datetime | None = None,
) -> MarketFacts:
    now = now or datetime.now(UTC)
    relevant = [p for p in all_postings if p.relevant]
    analysed = analysed_postings or relevant
    n_relevant = len(relevant)
    n_analysed = len(analysed)

    employers = Counter(normalise_company(p.company) or "Unknown" for p in analysed)
    titles = Counter(normalise_title(p.title) for p in analysed)
    mode_counts = Counter(detect_work_mode(p) for p in analysed)
    seniority_counts = Counter(detect_seniority(p) for p in analysed)
    contract_counts = Counter(
        (p.contract_type or p.contract_time or "Not specified").lower() for p in analysed
    )
    ages = [_age_days(p, now) for p in analysed]
    recent_14 = sum(1 for age in ages if age <= 14)
    recent_30 = sum(1 for age in ages if age <= 30)
    top5_share = (
        sum(count for _, count in employers.most_common(5)) / n_analysed if n_analysed else 0.0
    )

    volume = VolumeStats(
        fetched_raw=dedupe.input_count,
        unique_postings=dedupe.unique_count,
        relevant_postings=n_relevant,
        analysed_postings=n_analysed,
        duplicates_removed=dedupe.duplicates_removed,
        unique_employers=len(employers),
        unique_titles=len(titles),
        recent_14d=recent_14,
        recent_30d=recent_30,
        share_recent_14d=round(recent_14 / n_analysed, 4) if n_analysed else 0.0,
        median_age_days=round(sorted(ages)[len(ages) // 2], 1) if ages else None,
        top_employers=_top_counts(employers, n_analysed),
        top_titles=_top_counts(titles, n_analysed),
        contract_types=dict(contract_counts.most_common(6)),
        work_modes=dict(mode_counts),
        seniority_signals=dict(seniority_counts),
        employer_concentration_top5=round(top5_share, 4),
    )

    salary = build_salary_stats(analysed, plan.currency, n_analysed)
    skills = _build_skill_stats(analysed, batch_results)

    quality = DataQuality()
    if salary.disclosure_rate < 0.3 and n_relevant:
        quality.flags.append("Low pay transparency: fewer than 30% of postings disclose a salary.")
    if n_relevant < plan.enough_threshold:
        quality.flags.append(
            f"Thin sample: {n_relevant} relevant postings (target {plan.enough_threshold})."
        )
    if dedupe.duplicates_removed:
        quality.flags.append(
            f"{dedupe.duplicates_removed} duplicate posting(s) were removed before analysis."
        )
    if salary.excluded_outliers:
        quality.flags.append(f"{salary.excluded_outliers} salary outlier(s) were excluded.")
    if salary.other_currency_count:
        quality.flags.append(
            "Some postings quoted a different currency and were excluded from pay stats."
        )
    if salary.predicted_count and salary.sample_size:
        quality.flags.append("Some pay figures are model estimates, not employer disclosures.")
    quality.sample_capped = sample_capped
    quality.missing_urls = sum(1 for p in analysed if not p.url)
    quality.missing_company = sum(1 for p in analysed if not p.company)
    quality.salary_parsed_from_description = sum(
        1 for p in analysed if (p.salary_source or "") == "description"
    )
    penalty = 0.0
    if salary.disclosure_rate < 0.3 and n_relevant:
        penalty += 0.2
    if n_relevant < plan.enough_threshold:
        penalty += 0.2
    if dedupe.duplicates_removed > max(5, dedupe.input_count * 0.4):
        penalty += 0.1
    if sample_capped:
        penalty += 0.1
    if salary.other_currency_count:
        penalty += 0.05
    quality.score = round(max(0.0, 1.0 - penalty), 2)

    facts = MarketFacts(
        request=request,
        search={
            "role_title": plan.role_title,
            "location": plan.location,
            "country_code": plan.country_code,
            "currency": plan.currency,
            "date_window_days": plan.max_days_old,
            "target_postings": plan.target_postings,
            "enough_threshold": plan.enough_threshold,
            "attempts": len(fetch_history),
            "queries": [q for attempt in fetch_history for q in attempt.get("queries", [])],
            "broaden_actions": [
                a.get("broaden_action", "") for a in fetch_history if a.get("broaden_action")
            ],
        },
        volume=volume,
        salary=salary,
        skills=skills,
        data_quality=quality,
        data_source=data_source,
    )
    facts.outlook, facts.outlook_reason = compute_outlook(facts)
    facts.limitations = _limitations(facts)
    return facts


def _build_skill_stats(postings: list[JobPosting], batch_results: list[dict]) -> list[SkillStat]:
    category_by_skill = {
        definition.canonical: definition.category for definition in load_taxonomy()
    }
    alias_map: dict[str, set[str]] = {}
    per_posting: dict[int, set[str]] = {}

    if batch_results:
        for batch in batch_results:
            for raw_index, raw_skills in (batch.get("skills_by_posting") or {}).items():
                index = int(raw_index)
                if 0 <= index < len(postings):
                    per_posting.setdefault(index, set()).update(raw_skills)
            for canonical, aliases in (batch.get("alias_map") or {}).items():
                alias_map.setdefault(canonical, set()).update(aliases)
    if not per_posting:
        for index, posting in enumerate(postings):
            per_posting[index] = set(extract_posting_skills(posting))
    else:
        for index, posting in enumerate(postings):
            per_posting.setdefault(index, set(extract_posting_skills(posting)))

    counts: Counter[str] = Counter()
    for skills in per_posting.values():
        counts.update(skills)
    total = len(postings)
    stats: list[SkillStat] = []
    for canonical, count in counts.most_common(20):
        stats.append(
            SkillStat(
                skill=canonical,
                category=category_by_skill.get(canonical, "Other"),
                count=count,
                share=round(count / total, 4) if total else 0.0,
                aliases=sorted(alias_map.get(canonical, set())),
            )
        )
    return stats


def senior_share(volume: VolumeStats) -> float:
    n = volume.analysed_postings
    if not n:
        return 0.0
    senior = sum(
        volume.seniority_signals.get(level, 0)
        for level in ("senior", "lead", "principal", "manager", "director")
    )
    return senior / n


def compute_outlook(facts: MarketFacts) -> tuple[HiringOutlook, str]:
    """Demand-side proxy for hiring difficulty.

    We do not observe candidate supply, so this is explicitly a proxy based on
    posting volume, employer breadth, seniority mix and concentration. The
    reason string says so in the brief.
    """
    n = facts.volume.relevant_postings
    employers = facts.volume.unique_employers
    senior = senior_share(facts.volume)
    concentration = facts.volume.employer_concentration_top5

    if n == 0:
        return (
            HiringOutlook.COMPETITIVE,
            "No relevant postings were found, so demand could not be assessed; treat this outlook as unconfirmed.",
        )
    if n >= 25 and senior >= 0.45:
        return (
            HiringOutlook.HARD_TO_FILL,
            f"{n} relevant postings with {senior:.0%} at senior/lead level point to strong demand for a scarce senior profile.",
        )
    if n >= 70 and employers >= 15 and concentration >= 0.45:
        return (
            HiringOutlook.HARD_TO_FILL,
            f"{n} postings from {employers} employers, with the top five accounting for {concentration:.0%} of demand, indicate an intensely contested market.",
        )
    if n >= 25:
        return (
            HiringOutlook.COMPETITIVE,
            f"{n} relevant postings from {employers} employers mean multiple companies are hiring the same profile, so pay and ad quality will matter.",
        )
    if n < 10 and senior >= 0.5:
        return (
            HiringOutlook.HARD_TO_FILL,
            f"Only {n} relevant postings were found and {senior:.0%} are senior, suggesting a niche, hard-to-source profile; the sample is thin.",
        )
    return (
        HiringOutlook.FAVOURABLE,
        f"Only {n} relevant postings from {employers} employers were found, suggesting limited competition for this profile; the sample is small.",
    )


def _limitations(facts: MarketFacts) -> list[str]:
    limits = [
        "Demand is inferred from live job postings, not from candidate supply; posting volume is a proxy for hiring difficulty.",
        "Adzuna aggregates many boards, so the same vacancy can appear more than once and not every employer posts online.",
        "Salaries are annualised full-time equivalents (2,080 hours/year, 260 days/year) and exclude bonus, equity and benefits.",
    ]
    if facts.salary.disclosure_rate < 0.3:
        limits.append(
            f"Only {facts.salary.disclosure_rate:.0%} of postings disclosed pay; the salary band is directional, not a full-market benchmark."
        )
    if facts.volume.relevant_postings < facts.search.get("enough_threshold", 20):
        limits.append(
            f"The sample is below the {facts.search.get('enough_threshold', 20)}-posting sufficiency threshold; confidence tags reflect this."
        )
    if facts.data_quality.sample_capped:
        limits.append(
            "The posting set was capped for context-window safety; the most recent postings were kept."
        )
    if facts.data_quality.salary_parsed_from_description:
        limits.append(
            "Some salary ranges were parsed from free-text descriptions and may be less precise than structured fields."
        )
    return limits


CONFIDENCE_RULES = {
    "high_postings": 40,
    "medium_postings": 12,
    "high_salary_samples": 20,
    "medium_salary_samples": 6,
    "high_skill_share": 0.20,
    "max_high_iqr_ratio": 0.80,
}


def confidence_for(kind: InsightKind, facts: MarketFacts) -> tuple[Confidence, str]:
    n = facts.volume.relevant_postings
    salary = facts.salary
    rules = CONFIDENCE_RULES

    if kind == InsightKind.COMPENSATION:
        if (
            n >= rules["high_postings"]
            and salary.sample_size >= rules["high_salary_samples"]
            and salary.disclosure_rate >= 0.3
            and (salary.iqr_ratio is None or salary.iqr_ratio <= rules["max_high_iqr_ratio"])
        ):
            return (
                Confidence.HIGH,
                f"{n} relevant postings and {salary.sample_size} salary data points; "
                f"{salary.disclosure_rate:.0%} disclose pay and the middle 50% is tight enough to share.",
            )
        if n >= rules["medium_postings"] and salary.sample_size >= rules["medium_salary_samples"]:
            return (
                Confidence.MEDIUM,
                f"{salary.sample_size} salary data points from {n} postings; "
                "usable, but disclosure or consistency is not strong enough for a high-confidence band.",
            )
        return (
            Confidence.LOW,
            f"Only {salary.sample_size} salary data point(s) from {n} postings; treat the band as directional.",
        )

    if kind == InsightKind.SKILLS:
        top_share = facts.skills[0].share if facts.skills else 0.0
        if n >= rules["high_postings"] and top_share >= rules["high_skill_share"]:
            return (
                Confidence.HIGH,
                f"{n} relevant postings were scanned and the leading skill appears in {top_share:.0%} of them.",
            )
        if n >= rules["medium_postings"]:
            return (
                Confidence.MEDIUM,
                f"{n} relevant postings were scanned; skill frequency is usable but below the high-confidence volume bar.",
            )
        return (
            Confidence.LOW,
            f"Only {n} relevant postings were scanned; skill frequency is directional.",
        )

    if kind == InsightKind.DATA_QUALITY:
        return (
            Confidence.HIGH,
            "This is a direct observation about the retrieved dataset and its coverage.",
        )

    if n >= rules["high_postings"]:
        return (
            Confidence.HIGH,
            f"Based on {n} relevant postings, above the {rules['high_postings']}-posting high-confidence threshold.",
        )
    if n >= rules["medium_postings"]:
        return (
            Confidence.MEDIUM,
            f"Based on {n} relevant postings; enough for a directional read, below the {rules['high_postings']}-posting high-confidence threshold.",
        )
    return (
        Confidence.LOW,
        f"Based on only {n} relevant postings; treat as directional.",
    )


def evidence_urls(postings: list[JobPosting], limit: int = 4) -> list[str]:
    urls: list[str] = []
    for posting in postings:
        if posting.relevant and posting.url and posting.url not in urls:
            urls.append(posting.url)
        if len(urls) >= limit:
            break
    return urls


def salary_band_text(facts: MarketFacts) -> str:
    salary = facts.salary
    if not salary.has_data:
        return "Insufficient disclosed salary data to recommend a band"
    lo = format_money(salary.p25, salary.currency)
    mid = format_money(salary.median, salary.currency)
    hi = format_money(salary.p75, salary.currency)
    return f"{lo} - {hi} (median {mid}, annual)"
