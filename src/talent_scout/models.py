"""Typed domain models shared by the graph, prompts, renderer and tests.

The LangGraph state stores JSON-safe ``dict`` payloads (so checkpointers can
serialise it), while every boundary parses those payloads into these Pydantic
models. That gives us strong validation without surprising the checkpointer.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class WorkMode(StrEnum):
    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"
    FLEXIBLE = "flexible"
    UNSPECIFIED = "unspecified"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @property
    def label(self) -> str:
        return self.value.capitalize()


class HiringOutlook(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class InsightKind(StrEnum):
    DEMAND = "demand"
    COMPENSATION = "compensation"
    SKILLS = "skills"
    EMPLOYERS = "employers"
    WORK_PATTERNS = "work_patterns"
    RECENCY = "recency"
    DATA_QUALITY = "data_quality"


class SalaryPeriod(StrEnum):
    YEAR = "year"
    MONTH = "month"
    WEEK = "week"
    DAY = "day"
    HOUR = "hour"


# ---------------------------------------------------------------------------
# Request / intake
# ---------------------------------------------------------------------------


class HiringRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(default="", max_length=200)
    location: str = Field(default="", max_length=200)
    country_code: str | None = Field(default=None, max_length=2)
    currency: str | None = Field(default=None, max_length=3)
    seniority: str | None = Field(default=None, max_length=60)
    work_mode: WorkMode | None = None
    details: str | None = Field(default=None, max_length=2000)
    raw_request: str | None = Field(default=None, max_length=2000)

    @field_validator("country_code")
    @classmethod
    def _country(cls, value: str | None) -> str | None:
        return value.strip().lower() if value else None

    @field_validator("currency")
    @classmethod
    def _currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else None

    @field_validator("work_mode", mode="before")
    @classmethod
    def _work_mode(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip().lower().replace("-", "_")
            if value in {"on-site", "office", "onsite"}:
                return "onsite"
        return value

    def describe(self) -> str:
        parts = [
            self.role or "(role not provided)",
            "in",
            self.location or "(location not provided)",
        ]
        extras: list[str] = []
        if self.seniority:
            extras.append(self.seniority)
        if self.work_mode and self.work_mode != WorkMode.UNSPECIFIED:
            extras.append(self.work_mode.value)
        if extras:
            parts.append(f"({', '.join(extras)})")
        return " ".join(parts)


class ClarifyingQuestion(BaseModel):
    id: str = Field(min_length=1, max_length=60)
    field: str = Field(min_length=1, max_length=60)
    question: str = Field(min_length=5, max_length=400)
    why: str = Field(min_length=5, max_length=400)
    options: list[str] = Field(default_factory=list, max_length=6)
    required: bool = True


class IntakeAssessment(BaseModel):
    is_clear: bool
    normalized_role: str = Field(min_length=1, max_length=200)
    normalized_location: str = Field(default="", max_length=200)
    country_code: str = Field(min_length=2, max_length=2)
    currency: str = Field(min_length=3, max_length=3)
    seniority: str | None = None
    work_mode: WorkMode | None = None
    questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=3)
    assumptions: list[str] = Field(default_factory=list)
    rationale: str = ""

    @field_validator("questions")
    @classmethod
    def _max_three(cls, value: list[ClarifyingQuestion]) -> list[ClarifyingQuestion]:
        return value[:3]


class QA(BaseModel):
    question_id: str = ""
    field: str = ""
    question: str
    answer: str


class ClarificationOutcome(BaseModel):
    request: HiringRequest
    assessed_role: str
    assessed_location: str
    assumptions: list[str] = Field(default_factory=list)
    vague_answers: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Search plan / postings
# ---------------------------------------------------------------------------


class SearchPlan(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role_title: str
    location: str = ""
    country_code: str = "in"
    currency: str = "INR"
    title_variants: list[str] = Field(default_factory=list)
    include_terms: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    max_days_old: int = 30
    target_postings: int = 60
    enough_threshold: int = 20
    pages_per_query: int = 2
    broaden_level: int = 0
    broaden_action: str = ""
    assumptions: list[str] = Field(default_factory=list)
    notes: str = ""

    @property
    def queries(self) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for variant in self.title_variants:
            key = variant.lower()
            if key not in seen:
                seen.add(key)
                unique.append(variant)
        return unique


class JobPosting(BaseModel):
    external_id: str | None = None
    title: str
    company: str
    location: str = ""
    description: str = ""
    url: str = ""
    source: str = "adzuna"
    created: datetime = Field(default_factory=utc_now)
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = "INR"
    salary_period: SalaryPeriod | None = None
    salary_is_predicted: bool = False
    salary_source: str | None = None
    contract_type: str | None = None
    contract_time: str | None = None
    category: str | None = None
    search_query: str = ""
    search_location: str = ""
    found_by: list[str] = Field(default_factory=list)
    fetch_attempt: int = 1
    relevance_score: float = 0.0
    relevant: bool = True
    exclusion_reason: str | None = None
    skills: list[str] = Field(default_factory=list)

    @property
    def display_salary(self) -> str:
        if self.salary_min is None and self.salary_max is None:
            return "Not disclosed"
        lo = self.salary_min if self.salary_min is not None else self.salary_max
        hi = self.salary_max if self.salary_max is not None else self.salary_min
        cur = self.salary_currency
        if lo == hi:
            return f"{cur} {lo:,.0f}"
        return f"{cur} {lo:,.0f} - {hi:,.0f}"


class DuplicateGroup(BaseModel):
    key: str
    kept_id: str
    removed_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class DedupeStats(BaseModel):
    input_count: int = 0
    unique_count: int = 0
    duplicates_removed: int = 0
    method: str = "id + canonical URL + title/company/location/description fingerprint"
    groups: list[DuplicateGroup] = Field(default_factory=list)
    fuzzy_merges: int = 0


class ToolCallRecord(BaseModel):
    query: str
    location: str
    page: int
    ok: bool
    returned: int = 0
    total_available: int | None = None
    cached: bool = False
    error: str | None = None
    duration_ms: int = 0
    fallback: bool = False


class FetchAttempt(BaseModel):
    attempt: int
    broaden_level: int = 0
    queries: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    postings_returned: int = 0
    unique_after_dedupe: int = 0
    relevant: int = 0
    errors: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    broaden_action: str = ""
    fallback_queries: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


class BatchSkillMention(BaseModel):
    canonical: str = Field(min_length=1, max_length=80)
    aliases: list[str] = Field(default_factory=list)
    posting_indices: list[int] = Field(default_factory=list)


class BatchAnalysis(BaseModel):
    """Schema the LLM returns for one batch of postings."""

    role_fit_notes: list[str] = Field(default_factory=list)
    skills: list[BatchSkillMention] = Field(default_factory=list)
    salary_notes: list[str] = Field(default_factory=list)
    market_notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class BatchResult(BaseModel):
    batch_id: int
    posting_indices: list[int] = Field(default_factory=list)
    analyzed: int = 0
    skills_by_posting: dict[int, list[str]] = Field(default_factory=dict)
    alias_map: dict[str, list[str]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    duration_ms: int = 0
    error: str | None = None


class EmployerCount(BaseModel):
    employer: str
    count: int
    share: float


class SkillStat(BaseModel):
    skill: str
    category: str = "Other"
    count: int
    share: float
    aliases: list[str] = Field(default_factory=list)


class VolumeStats(BaseModel):
    fetched_raw: int = 0
    unique_postings: int = 0
    relevant_postings: int = 0
    analysed_postings: int = 0
    duplicates_removed: int = 0
    unique_employers: int = 0
    unique_titles: int = 0
    recent_14d: int = 0
    recent_30d: int = 0
    share_recent_14d: float = 0.0
    median_age_days: float | None = None
    top_employers: list[EmployerCount] = Field(default_factory=list)
    top_titles: list[EmployerCount] = Field(default_factory=list)
    contract_types: dict[str, int] = Field(default_factory=dict)
    work_modes: dict[str, int] = Field(default_factory=dict)
    seniority_signals: dict[str, int] = Field(default_factory=dict)
    employer_concentration_top5: float = 0.0


class SalaryStats(BaseModel):
    currency: str = "INR"
    period: str = "year"
    sample_size: int = 0
    disclosed_count: int = 0
    disclosure_rate: float = 0.0
    predicted_count: int = 0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    iqr_ratio: float | None = None
    excluded_outliers: int = 0
    other_currency_count: int = 0
    hourly_normalised_count: int = 0
    notes: list[str] = Field(default_factory=list)

    @property
    def has_data(self) -> bool:
        return self.sample_size > 0 and self.median is not None


class DataQuality(BaseModel):
    flags: list[str] = Field(default_factory=list)
    sample_capped: bool = False
    salary_parsed_from_description: int = 0
    missing_urls: int = 0
    missing_company: int = 0
    score: float = 1.0


class MarketFacts(BaseModel):
    """All numbers the brief is allowed to cite.

    Deterministic code owns this object. The LLM may write prose around it,
    but it cannot change these values.
    """

    request: dict
    search: dict
    volume: VolumeStats
    salary: SalaryStats
    skills: list[SkillStat] = Field(default_factory=list)
    data_quality: DataQuality = Field(default_factory=DataQuality)
    data_source: str = ""
    generated_at: datetime = Field(default_factory=utc_now)
    outlook: HiringOutlook = HiringOutlook.COMPETITIVE
    outlook_reason: str = ""
    limitations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------


class DraftInsight(BaseModel):
    kind: InsightKind
    text: str = Field(min_length=10, max_length=700)


class BriefDraft(BaseModel):
    """What the LLM returns before code attaches evidence and confidence."""

    summary: str = Field(min_length=20, max_length=1200)
    insights: list[DraftInsight] = Field(default_factory=list, max_length=8)
    suggested_title: str = Field(default="", max_length=140)
    lead_skills: list[str] = Field(default_factory=list, max_length=8)
    salary_rationale: str = Field(default="", max_length=700)
    outlook_reason: str = Field(default="", max_length=400)
    limitations: list[str] = Field(default_factory=list, max_length=6)


class Insight(BaseModel):
    kind: InsightKind
    text: str
    confidence: Confidence
    confidence_rationale: str
    posting_count: int
    evidence_urls: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    suggested_title: str
    salary_band_text: str
    salary_min: float | None = None
    salary_median: float | None = None
    salary_max: float | None = None
    currency: str = "INR"
    period: str = "year"
    lead_skills: list[str] = Field(default_factory=list)
    rationale: str = ""


class MarketSnapshot(BaseModel):
    relevant_postings: int = 0
    analysed_postings: int = 0
    unique_employers: int = 0
    date_window_days: int = 30
    median_salary: float | None = None
    currency: str = "INR"
    salary_period: str = "year"
    salary_disclosure_rate: float = 0.0
    top_skills: list[str] = Field(default_factory=list)


class SourceRef(BaseModel):
    title: str
    company: str
    url: str


class RunNotes(BaseModel):
    questions: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    duplicates_removed: int = 0
    fetch_attempts: int = 0
    search_queries: list[str] = Field(default_factory=list)
    broaden_actions: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_source: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    mode: str = "live"
    generated_at: datetime = Field(default_factory=utc_now)
    duration_seconds: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0


class MarketBrief(BaseModel):
    schema_version: str = "1.0"
    brief_id: str
    request: dict
    market: MarketSnapshot
    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    outlook_reason: str
    limitations: list[str] = Field(default_factory=list)
    methodology: str = ""
    sources: list[SourceRef] = Field(default_factory=list)
    run_notes: RunNotes


class SearchRun(BaseModel):
    """Result of the bounded tool-calling loop inside the fetch node."""

    postings: list[JobPosting] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    assistant_note: str = ""
    fallback_used: bool = False
    llm_calls: int = 0


class ScoutResult(BaseModel):
    """Convenience envelope returned by the runner."""

    thread_id: str
    status: str
    request: HiringRequest
    brief: MarketBrief | None = None
    markdown: str = ""
    questions: list[QA] = Field(default_factory=list)
    intermediate_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    run_record: dict = Field(default_factory=dict)
    state: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

import operator  # noqa: E402
from typing import Annotated, Any, TypedDict  # noqa: E402


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


class ScoutState(TypedDict, total=False):
    """Explicit graph state.

    Context
      thread_id/user_id   correlation and long-term-memory key
      raw_request         original free text (kept for run notes)
      request             HiringRequest dict
      preferences         long-term Store profile loaded at intake

    Intake & planning
      intake              IntakeAssessment dict
      questions           ClarifyingQuestion dicts shown at the pause
      clarifications      QA dicts (question + answer)
      clarification_rounds  number of HITL clarification pauses (0 or 1)
      search_plan         SearchPlan dict
      plan_approved       user decision when the optional plan pause is on
      plan_approval_required  config snapshot for routing

    Retrieval
      fetch_attempts      number of fetch rounds (1..3)
      fetch_history       FetchAttempt dicts, one per round
      tool_calls          ToolCallRecord dicts (all rounds)
      postings            JobPosting dicts (deduped, with relevance flags)
      dedupe              DedupeStats dict
      last_fetch_relevant  relevant count in the latest round

    Analysis & output
      analysis_batches    BatchResult dicts, merged with operator.add
      facts               MarketFacts dict (deterministic source of truth)
      brief               MarketBrief dict
      brief_markdown      rendered Markdown
      status              running | completed | cancelled | failed
      error               fatal error message, if any

    Observability
      warnings            append-only list
      assumptions         append-only list
      timings             per-node seconds
      counters            llm_calls / tool_calls / batches
      started_at/completed_at  ISO timestamps
    """

    thread_id: str
    user_id: str
    raw_request: str
    request: dict[str, Any]
    preferences: dict[str, Any]

    intake: dict[str, Any]
    questions: list[dict[str, Any]]
    clarifications: list[dict[str, Any]]
    clarification_rounds: int

    search_plan: dict[str, Any]
    plan_approved: bool
    plan_approval_required: bool
    plan_approval_action: str

    fetch_attempts: int
    fetch_history: list[dict[str, Any]]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    postings: list[dict[str, Any]]
    dedupe: dict[str, Any]
    last_fetch_relevant: int

    analysis_batches: Annotated[list[dict[str, Any]], operator.add]
    analysis_indices: list[int]
    analysis_capped: bool
    facts: dict[str, Any]
    brief: dict[str, Any]
    brief_markdown: str
    status: str
    error: str | None

    warnings: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]
    timings: Annotated[dict[str, float], merge_dicts]
    counters: Annotated[dict[str, int], merge_dicts]
    started_at: str
    completed_at: str | None


def empty_initial_state(
    request: HiringRequest,
    *,
    thread_id: str,
    user_id: str,
    raw_request: str | None = None,
    require_plan_approval: bool = False,
) -> ScoutState:
    return ScoutState(
        thread_id=thread_id,
        user_id=user_id,
        raw_request=raw_request or request.raw_request or request.describe(),
        request=request.model_dump(mode="json"),
        preferences={},
        clarifications=[],
        clarification_rounds=0,
        fetch_attempts=0,
        fetch_history=[],
        tool_calls=[],
        postings=[],
        last_fetch_relevant=0,
        analysis_batches=[],
        analysis_indices=[],
        analysis_capped=False,
        plan_approved=not require_plan_approval,
        plan_approval_required=require_plan_approval,
        warnings=[],
        assumptions=[],
        timings={},
        counters={"llm_calls": 0, "tool_calls": 0, "batches": 0},
        status="running",
        error=None,
        started_at=utc_now().isoformat(),
    )


LiteralCountry = Literal[
    "gb",
    "us",
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "sg",
    "za",
]
