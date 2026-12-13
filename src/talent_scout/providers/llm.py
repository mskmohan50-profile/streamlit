"""Real provider backend: LangChain chat model + Pydantic structured output.

Every method has a deterministic fallback. The graph should degrade to a
lower-confidence (but still honest) brief, never crash, when an LLM misbehaves.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import SecretStr

from talent_scout import heuristics, prompts
from talent_scout.analysis.skills import (
    canonicalise_llm_skill,
)
from talent_scout.config import Settings
from talent_scout.geo import (
    SUPPORTED_COUNTRIES,
    country_name,
    default_currency,
    infer_country,
)
from talent_scout.models import (
    BatchAnalysis,
    BatchResult,
    BriefDraft,
    ClarificationOutcome,
    ClarifyingQuestion,
    HiringRequest,
    InsightKind,
    IntakeAssessment,
    JobPosting,
    MarketFacts,
    SearchPlan,
    SearchRun,
)
from talent_scout.providers.structured import StructuredInvoker, StructuredOutputError
from talent_scout.tools import run_llm_tool_loop

logger = logging.getLogger(__name__)


def _country_or_default(value: str | None, request: HiringRequest, settings: Settings) -> str:
    candidate = (value or "").strip().lower()
    if candidate in SUPPORTED_COUNTRIES:
        return candidate
    guess = infer_country(request.location, request.country_code)
    return guess.country_code if guess else settings.adzuna_country


def _currency_or_default(value: str | None, country: str) -> str:
    candidate = (value or "").strip().upper()
    if re.fullmatch(r"[A-Z]{3}", candidate):
        return candidate
    return default_currency(country)


def _clean_questions(questions: list[ClarifyingQuestion]) -> list[ClarifyingQuestion]:
    cleaned: list[ClarifyingQuestion] = []
    seen: set[str] = set()
    for index, question in enumerate(questions[:3]):
        qid = re.sub(r"[^a-z0-9_]+", "_", question.id.lower()).strip("_") or f"q{index + 1}"
        if qid in seen:
            qid = f"{qid}_{index + 1}"
        seen.add(qid)
        if question.field not in {
            "role",
            "location",
            "country",
            "seniority",
            "work_mode",
            "currency",
        }:
            continue
        cleaned.append(question.model_copy(update={"id": qid, "options": question.options[:6]}))
    return cleaned[:3]


class LLMBackend:
    def __init__(self, settings: Settings, primary, fallback=None) -> None:
        self.settings = settings
        self.provider = settings.talent_scout_llm_provider
        self.model_name = settings.talent_scout_llm_model
        self.invoker = StructuredInvoker(primary, fallback)

    # ------------------------------------------------------------------
    # Intake
    # ------------------------------------------------------------------
    def assess_intake(
        self, request: HiringRequest, preferences: dict[str, Any]
    ) -> IntakeAssessment:
        fallback = heuristics.heuristic_intake(
            request, preferences=preferences, settings=self.settings
        )
        try:
            assessment = self.invoker.invoke(
                IntakeAssessment,
                system=prompts.INTAKE_SYSTEM,
                user=prompts.intake_user(
                    request_json=request.model_dump_json(indent=2),
                    preferences_json=json.dumps(preferences, indent=2, default=str),
                    supported_countries=", ".join(sorted(SUPPORTED_COUNTRIES)),
                    default_country=self.settings.adzuna_country,
                ),
            )
        except StructuredOutputError as exc:
            fallback.assumptions.append(
                f"LLM intake failed ({exc}); deterministic intake rules were used."
            )
            return fallback

        country = _country_or_default(assessment.country_code, request, self.settings)
        questions = _clean_questions(assessment.questions)
        if not questions and not fallback.is_clear:
            questions = _clean_questions(fallback.questions)
        required = [q for q in questions if q.required]
        if not required:
            questions = []  # optional questions only add friction; skip the pause
        is_clear = not required
        assumptions = list(dict.fromkeys([*assessment.assumptions, *fallback.assumptions]))
        normalized_role = (assessment.normalized_role or request.role).strip()
        normalized_location = (assessment.normalized_location or request.location).strip()
        if not normalized_location:
            normalized_location = country_name(country)
        currency = _currency_or_default(assessment.currency, country)
        return assessment.model_copy(
            update={
                "is_clear": is_clear,
                "normalized_role": normalized_role,
                "normalized_location": normalized_location,
                "country_code": country,
                "currency": currency,
                "questions": questions,
                "assumptions": assumptions,
            }
        )

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------
    def plan_search(
        self,
        request: HiringRequest,
        intake: IntakeAssessment,
        *,
        broaden_level: int = 0,
        previous_plan: SearchPlan | None = None,
    ) -> SearchPlan:
        fallback = heuristics.heuristic_plan(
            request,
            intake,
            settings=self.settings,
            broaden_level=broaden_level,
            previous_plan=previous_plan,
        )
        try:
            plan = self.invoker.invoke(
                SearchPlan,
                system=prompts.PLAN_SYSTEM,
                user=prompts.plan_user(
                    request_json=request.model_dump_json(indent=2),
                    intake_json=intake.model_dump_json(indent=2),
                    broaden_level=broaden_level,
                    previous_plan_json=previous_plan.model_dump_json(indent=2)
                    if previous_plan
                    else "",
                    supported_countries=", ".join(sorted(SUPPORTED_COUNTRIES)),
                ),
            )
        except StructuredOutputError as exc:
            fallback.assumptions.append(
                f"LLM planning failed ({exc}); deterministic search plan used."
            )
            return fallback

        country = _country_or_default(plan.country_code, request, self.settings)
        currency = _currency_or_default(plan.currency, country)
        variants = list(dict.fromkeys(v.strip() for v in plan.title_variants if v.strip()))[:6]
        if not variants:
            variants = fallback.title_variants
        role_title = (plan.role_title or intake.normalized_role or request.role).strip()
        if role_title and role_title.lower() not in {v.lower() for v in variants}:
            variants.insert(0, role_title)
        location = plan.location.strip()
        if broaden_level == 0 and not location:
            location = request.location
        include = [t.strip().lower() for t in plan.include_terms if t.strip()][:10]
        exclude = [t.strip().lower() for t in plan.exclude_terms if t.strip()][:8]
        if not include:
            include = fallback.include_terms
        assumptions = list(dict.fromkeys([*plan.assumptions, *fallback.assumptions]))
        return plan.model_copy(
            update={
                "role_title": heuristics.smart_title(role_title),
                "location": location,
                "country_code": country,
                "currency": currency,
                "title_variants": [heuristics.smart_title(v) for v in variants[:6]],
                "include_terms": include,
                "exclude_terms": exclude,
                "max_days_old": max(7, min(int(plan.max_days_old or 30), 180)),
                "target_postings": max(10, min(int(plan.target_postings or 60), 200)),
                "enough_threshold": max(5, min(int(plan.enough_threshold or 20), 100)),
                "pages_per_query": max(1, min(int(plan.pages_per_query or 2), 5)),
                "broaden_level": broaden_level,
                "broaden_action": plan.broaden_action or fallback.broaden_action,
                "assumptions": assumptions,
            }
        )

    # ------------------------------------------------------------------
    # Clarification merge
    # ------------------------------------------------------------------
    def apply_clarifications(
        self,
        request: HiringRequest,
        intake: IntakeAssessment,
        answers: object,
        questions: list[ClarifyingQuestion],
    ) -> ClarificationOutcome:
        fallback = heuristics.heuristic_apply_clarifications(
            request, intake, answers, questions=questions
        )
        try:
            outcome = self.invoker.invoke(
                ClarificationOutcome,
                system=prompts.CLARIFY_SYSTEM,
                user=prompts.clarify_user(
                    request_json=request.model_dump_json(indent=2),
                    intake_json=intake.model_dump_json(indent=2),
                    questions_json=json.dumps(
                        [q.model_dump(mode="json") for q in questions], indent=2
                    ),
                    answers_json=json.dumps(answers, indent=2, default=str),
                ),
            )
        except StructuredOutputError as exc:
            fallback.assumptions.append(
                f"LLM clarification merge failed ({exc}); deterministic merge used."
            )
            return fallback

        updated = outcome.request
        if not updated.role or heuristics.detect_ambiguity(updated.role):
            updated = updated.model_copy(update={"role": fallback.request.role})
        if not updated.location:
            updated = updated.model_copy(update={"location": fallback.request.location})
        country = _country_or_default(updated.country_code, updated, self.settings)
        currency = _currency_or_default(updated.currency, country)
        updated = updated.model_copy(update={"country_code": country, "currency": currency})
        assumptions = list(dict.fromkeys([*outcome.assumptions, *fallback.assumptions]))
        vague = list(dict.fromkeys([*outcome.vague_answers, *fallback.vague_answers]))
        assessed_role = outcome.assessed_role or updated.role
        assessed_location = outcome.assessed_location or updated.location
        return ClarificationOutcome(
            request=updated,
            assessed_role=assessed_role,
            assessed_location=assessed_location,
            assumptions=assumptions,
            vague_answers=vague,
        )

    # ------------------------------------------------------------------
    # Batch analysis
    # ------------------------------------------------------------------
    def analyze_batch(
        self,
        request: HiringRequest,
        postings: list[JobPosting],
        *,
        global_offset: int,
        batch_id: int,
    ) -> BatchResult:
        deterministic = heuristics.heuristic_batch_analysis(
            postings, global_offset=global_offset, batch_id=batch_id
        )
        now = datetime.now(UTC)
        lines: list[str] = []
        text_by_index: dict[int, str] = {}
        for index, posting in enumerate(postings):
            text_by_index[index] = f"{posting.title}\n{posting.description}"
            age = max(0, (now - posting.created).days) if posting.created else 0
            description = re.sub(r"\s+", " ", posting.description or "")[:1100]
            lines.append(
                f"[{index}] {posting.title} | {posting.company} | {posting.location} | "
                f"{posting.display_salary} | {age}d | {description}"
            )
        try:
            analysis = self.invoker.invoke(
                BatchAnalysis,
                system=prompts.BATCH_SYSTEM,
                user=prompts.batch_user(
                    request_json=request.model_dump_json(indent=2),
                    postings_text="\n".join(lines),
                ),
            )
        except StructuredOutputError as exc:
            deterministic.warnings.append(
                f"LLM analysis failed for batch {batch_id + 1} ({exc}); lexicon-only extraction used."
            )
            deterministic.error = str(exc)
            deterministic.llm_calls = self.invoker.last_calls
            return deterministic

        skills_by_posting: dict[int, set[str]] = {
            int(idx): set(values) for idx, values in deterministic.skills_by_posting.items()
        }
        alias_map: dict[str, set[str]] = {
            key: set(values) for key, values in deterministic.alias_map.items()
        }
        for mention in analysis.skills[:20]:
            validated = canonicalise_llm_skill(mention, text_by_index)
            if not validated:
                continue
            canonical, aliases, local_indices = validated
            for local_index in local_indices:
                global_index = global_offset + local_index
                skills_by_posting.setdefault(global_index, set()).add(canonical)
            alias_map.setdefault(canonical, set()).update(aliases)

        notes = [
            n.strip()[:400] for n in [*analysis.role_fit_notes, *analysis.market_notes] if n.strip()
        ][:8]
        warnings = [
            *deterministic.warnings,
            *[w.strip()[:400] for w in analysis.warnings if w.strip()][:5],
        ]
        return BatchResult(
            batch_id=batch_id,
            posting_indices=deterministic.posting_indices,
            analyzed=len(postings),
            skills_by_posting={
                idx: sorted(values) for idx, values in sorted(skills_by_posting.items())
            },
            alias_map={key: sorted(values) for key, values in sorted(alias_map.items())},
            notes=[
                *notes,
                *[n.strip()[:300] for n in analysis.salary_notes if n.strip()][:3],
            ],
            warnings=warnings,
            llm_calls=self.invoker.last_calls,
            error=None,
        )

    # ------------------------------------------------------------------
    # Brief draft
    # ------------------------------------------------------------------
    def write_brief(self, facts: MarketFacts) -> BriefDraft:
        fallback = heuristics.heuristic_brief(facts)
        allowed = ", ".join(skill.skill for skill in facts.skills)
        try:
            draft = self.invoker.invoke(
                BriefDraft,
                system=prompts.BRIEF_SYSTEM,
                user=prompts.brief_user(
                    facts_json=facts.model_dump_json(indent=2),
                    allowed_skills=allowed,
                ),
            )
        except StructuredOutputError as exc:
            fallback.limitations.append(
                f"LLM brief generation failed ({exc}); a deterministic evidence template was used."
            )
            return fallback

        valid_skills = {s.skill.lower(): s.skill for s in facts.skills}
        lead_skills: list[str] = []
        for skill in draft.lead_skills:
            canonical = valid_skills.get(skill.strip().lower())
            if canonical and canonical not in lead_skills:
                lead_skills.append(canonical)
        meanings = [
            insight
            for insight in draft.insights
            if insight.kind in set(InsightKind) and len(insight.text.strip()) >= 10
        ]
        summary = draft.summary.strip()
        if len(summary) < 20:
            summary = fallback.summary
            meanings = fallback.insights
        if not meanings:
            meanings = fallback.insights
        return draft.model_copy(
            update={
                "summary": summary,
                "insights": meanings[:8],
                "suggested_title": draft.suggested_title.strip() or fallback.suggested_title,
                "lead_skills": lead_skills[:5] or fallback.lead_skills,
                "salary_rationale": draft.salary_rationale.strip() or fallback.salary_rationale,
                "outlook_reason": draft.outlook_reason.strip() or fallback.outlook_reason,
                "limitations": list(dict.fromkeys([*draft.limitations, *facts.limitations]))[:6],
            }
        )

    def run_search(self, plan: SearchPlan, tool_obj, context) -> SearchRun:
        return run_llm_tool_loop(
            model=self.invoker.primary,
            tool_obj=tool_obj,
            plan=plan,
            context=context,
        )


def _build_model(settings: Settings, provider: str, model_name: str):
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=SecretStr(settings.openai_api_key),
            temperature=settings.talent_scout_llm_temperature,
            timeout=settings.talent_scout_llm_timeout_seconds,
            max_retries=1,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model_name=model_name,
            api_key=SecretStr(settings.anthropic_api_key),
            temperature=settings.talent_scout_llm_temperature,
            timeout=settings.talent_scout_llm_timeout_seconds,
            max_retries=1,
            stop=None,
        )
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key,
            temperature=settings.talent_scout_llm_temperature,
            request_timeout=settings.talent_scout_llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


def build_backend(settings: Settings):
    if settings.talent_scout_llm_provider == "heuristic":
        from talent_scout.providers.heuristic import HeuristicBackend

        return HeuristicBackend(settings)

    settings.require_real_llm()
    primary = _build_model(
        settings, settings.talent_scout_llm_provider, settings.talent_scout_llm_model
    )
    fallback = None
    if settings.talent_scout_llm_fallback_model:
        fallback_provider = (
            settings.talent_scout_llm_fallback_provider or settings.talent_scout_llm_provider
        )
        if not settings.api_key_for(fallback_provider):
            logger.warning("Fallback model configured without an API key; ignoring it.")
        else:
            fallback = _build_model(
                settings, fallback_provider, settings.talent_scout_llm_fallback_model
            )
    return LLMBackend(settings, primary, fallback)
