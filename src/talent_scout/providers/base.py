"""Backend interface: the graph depends on this, not on a provider SDK."""

from __future__ import annotations

from typing import Any, Protocol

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


class Backend(Protocol):
    provider: str
    model_name: str

    def assess_intake(
        self, request: HiringRequest, preferences: dict[str, Any]
    ) -> IntakeAssessment: ...

    def plan_search(
        self,
        request: HiringRequest,
        intake: IntakeAssessment,
        *,
        broaden_level: int = 0,
        previous_plan: SearchPlan | None = None,
    ) -> SearchPlan: ...

    def apply_clarifications(
        self,
        request: HiringRequest,
        intake: IntakeAssessment,
        answers: object,
        questions: list[ClarifyingQuestion],
    ) -> ClarificationOutcome: ...

    def analyze_batch(
        self,
        request: HiringRequest,
        postings: list[JobPosting],
        *,
        global_offset: int,
        batch_id: int,
    ) -> BatchResult: ...

    def write_brief(self, facts: MarketFacts) -> BriefDraft: ...

    def run_search(self, plan: SearchPlan, tool_obj, context) -> SearchRun: ...
