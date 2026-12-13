"""Deterministic backend used for offline demos, samples and tests."""

from __future__ import annotations

from typing import Any

from talent_scout import heuristics
from talent_scout.config import Settings
from talent_scout.models import (
    BatchResult,
    BriefDraft,
    ClarificationOutcome,
    ClarifyingQuestion,
    HiringRequest,
    IntakeAssessment,
    JobPosting,
    MarketFacts,
    SearchPlan,
    SearchRun,
)
from talent_scout.tools import run_planned_tool_loop


class HeuristicBackend:
    provider = "heuristic"
    model_name = "deterministic-rules-v1"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def assess_intake(
        self, request: HiringRequest, preferences: dict[str, Any]
    ) -> IntakeAssessment:
        return heuristics.heuristic_intake(request, preferences=preferences, settings=self.settings)

    def plan_search(
        self,
        request: HiringRequest,
        intake: IntakeAssessment,
        *,
        broaden_level: int = 0,
        previous_plan: SearchPlan | None = None,
    ) -> SearchPlan:
        return heuristics.heuristic_plan(
            request,
            intake,
            settings=self.settings,
            broaden_level=broaden_level,
            previous_plan=previous_plan,
        )

    def apply_clarifications(
        self,
        request: HiringRequest,
        intake: IntakeAssessment,
        answers: object,
        questions: list[ClarifyingQuestion],
    ) -> ClarificationOutcome:
        return heuristics.heuristic_apply_clarifications(
            request, intake, answers, questions=questions
        )

    def analyze_batch(
        self,
        request: HiringRequest,
        postings: list[JobPosting],
        *,
        global_offset: int,
        batch_id: int,
    ) -> BatchResult:
        return heuristics.heuristic_batch_analysis(
            postings, global_offset=global_offset, batch_id=batch_id
        )

    def write_brief(self, facts: MarketFacts) -> BriefDraft:
        return heuristics.heuristic_brief(facts)

    def run_search(self, plan: SearchPlan, tool_obj, context) -> SearchRun:
        return run_planned_tool_loop(tool_obj=tool_obj, plan=plan, context=context)
