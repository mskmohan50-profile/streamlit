"""End-to-end graph flows: HITL, broadening, approval, batching, memory, failure."""

from __future__ import annotations

import math

from support import make_settings
from talent_scout.fixtures import FixtureClient
from talent_scout.models import HiringOutlook, HiringRequest
from talent_scout.providers.heuristic import HeuristicBackend
from talent_scout.runner import (
    AWAITING_CLARIFICATION,
    AWAITING_PLAN_APPROVAL,
    ScoutRunner,
)


def _clear_request() -> HiringRequest:
    return HiringRequest(role="Data Analyst", location="Bengaluru, India")


def test_clear_request_produces_a_complete_brief() -> None:
    settings = make_settings(talent_scout_target_postings=60, talent_scout_enough_threshold=20)
    with ScoutRunner.create(settings) as runner:
        result = runner.start(_clear_request())
        assert result.status == "completed"
        assert result.brief is not None
        kinds = {insight.kind.value for insight in result.brief.insights}
        assert {"demand", "compensation", "skills", "employers"}.issubset(kinds)
        assert all(insight.confidence for insight in result.brief.insights)
        assert all(insight.posting_count >= 0 for insight in result.brief.insights)
        assert result.brief.hiring_outlook in set(HiringOutlook)
        assert result.markdown.startswith("# Talent Market Brief")
        assert result.run_record["analysis"]["batch_count"] >= 1
        assert result.run_record["fetch_attempts"] >= 1
        assert result.brief.run_notes.postings_relevant > 0


def test_ambiguous_request_pauses_for_clarification_then_broadens() -> None:
    settings = make_settings(talent_scout_target_postings=60, talent_scout_enough_threshold=20)
    with ScoutRunner.create(settings) as runner:
        paused = runner.start(HiringRequest(role="Engineer", location="Texas"))
        assert paused.status == AWAITING_CLARIFICATION
        question_ids = {question.id for question in paused.intermediate_questions}
        assert "role_scope" in question_ids
        assert paused.brief is None
        assert runner.pending_interrupt(paused.thread_id)["kind"] == "clarification"

        resumed = runner.answer_clarifications(
            paused.thread_id,
            {
                "role_scope": "Software engineer",
                "location_scope": "Austin metro",
                "seniority_scope": "Any level",
            },
        )

    assert resumed.status == "completed"
    assert resumed.brief is not None
    assert resumed.questions
    assert resumed.questions[0].answer == "Software engineer"
    assert resumed.run_record["fetch_attempts"] >= 2
    broaden_actions = [
        attempt.get("broaden_action")
        for attempt in resumed.run_record["fetch_history"]
        if attempt.get("broaden_action")
    ]
    assert broaden_actions
    assert any("Texas" in action for action in broaden_actions)
    assert resumed.brief.request.get("searched_location") == "Texas"
    assert resumed.brief.run_notes.fetch_attempts >= 2


def test_plan_approval_approve_continues_to_fetch() -> None:
    settings = make_settings(talent_scout_require_plan_approval=True)
    with ScoutRunner.create(settings) as runner:
        paused = runner.start(_clear_request())
        assert paused.status == AWAITING_PLAN_APPROVAL
        assert paused.state.get("search_plan")
        resumed = runner.decide_plan(paused.thread_id, approve=True)
    assert resumed.status == "completed"
    assert resumed.brief is not None


def test_plan_approval_reject_cancels_without_fetching() -> None:
    settings = make_settings(talent_scout_require_plan_approval=True)
    with ScoutRunner.create(settings) as runner:
        paused = runner.start(_clear_request())
        rejected = runner.decide_plan(paused.thread_id, approve=False)
    assert rejected.status == "cancelled"
    assert rejected.brief is None
    assert rejected.run_record["fetch_attempts"] == 0


def test_cancelling_a_clarification_stops_the_run() -> None:
    with ScoutRunner.create(make_settings()) as runner:
        paused = runner.start(HiringRequest(role="Engineer", location="Texas"))
        cancelled = runner.resume(paused.thread_id, "__cancel__")
    assert cancelled.status == "cancelled"
    assert cancelled.brief is None
    assert cancelled.state.get("error") is None


def test_node_failure_becomes_a_readable_failed_state() -> None:
    class BrokenPlanBackend(HeuristicBackend):
        def plan_search(self, request, intake, *, broaden_level=0, previous_plan=None):
            raise RuntimeError("planning exploded")

    settings = make_settings()
    with ScoutRunner.create(settings, backend=BrokenPlanBackend(settings)) as runner:
        result = runner.start(_clear_request())
    assert result.status == "failed"
    assert result.brief is None
    assert "plan" in (result.state.get("error") or "")
    assert "planning exploded" in (result.state.get("error") or "")


def test_more_than_200_postings_are_batched_across_broaden_attempts() -> None:
    settings = make_settings(
        talent_scout_target_postings=400,
        talent_scout_enough_threshold=1000,
        talent_scout_max_tool_calls=12,
        talent_scout_batch_size=50,
        talent_scout_max_fetch_attempts=3,
        talent_scout_max_postings=500,
    )
    with ScoutRunner.create(settings, jobs_client=FixtureClient(scenario="massive")) as runner:
        result = runner.start(_clear_request())

    assert result.status == "completed"
    assert result.brief is not None
    analysis = result.run_record["analysis"]
    analysed = result.brief.market.analysed_postings
    assert analysed > 200
    expected_batches = math.ceil(analysed / 50)
    assert analysis["batch_count"] == expected_batches
    assert len(analysis["batches"]) == expected_batches
    assert result.run_record["fetch_attempts"] == 3
    assert result.run_record["counters"]["batches"] == expected_batches


def test_analysis_is_capped_at_max_postings() -> None:
    settings = make_settings(talent_scout_max_postings=30, talent_scout_batch_size=50)
    with ScoutRunner.create(settings) as runner:
        result = runner.start(_clear_request())
    assert result.status == "completed"
    assert result.brief is not None
    analysis = result.run_record["analysis"]
    assert analysis["capped"] is True
    assert len(analysis["analyzed_indices"]) == 30
    assert analysis["batch_count"] == 1
    assert result.brief.market.analysed_postings == 30


def test_clear_run_writes_long_term_preferences() -> None:
    settings = make_settings(talent_scout_user_id="memory-user")
    with ScoutRunner.create(settings) as runner:
        result = runner.start(_clear_request(), user_id="memory-user")
        profile = runner.store.get(("profiles", "memory-user"), "profile")
    assert result.status == "completed"
    assert profile is not None
    assert profile.value["last_role"] == "Data Analyst"
    assert profile.value["default_country"] == "in"
    assert profile.value["currency"] == "INR"


def test_get_state_returns_public_state() -> None:
    with ScoutRunner.create(make_settings()) as runner:
        paused = runner.start(HiringRequest(role="Engineer", location="Texas"))
        state = runner.get_state(paused.thread_id)
    assert state["thread_id"] == paused.thread_id
    assert state["status"] == "running"
    assert state["request"]["role"] == "Engineer"
