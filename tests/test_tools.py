"""The jobs API tool contract and the bounded tool-calling loops."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage

from support import make_settings
from talent_scout.jobs import JobsAPIError
from talent_scout.models import SearchPlan
from talent_scout.tools import (
    _planned_calls,
    make_context,
    reset_context,
    run_llm_tool_loop,
    run_planned_tool_loop,
    search_jobs,
)


def _plan(**overrides: Any) -> SearchPlan:
    data: dict[str, Any] = {
        "role_title": "Data Analyst",
        "location": "Bengaluru, India",
        "country_code": "in",
        "currency": "INR",
        "title_variants": ["Data Analyst", "Business Analyst"],
        "include_terms": ["data analyst", "analytics", "business intelligence"],
        "exclude_terms": [],
        "max_days_old": 30,
        "target_postings": 20,
        "enough_threshold": 5,
        "pages_per_query": 1,
    }
    data.update(overrides)
    return SearchPlan(**data)


class RaisingClient:
    source = "broken"

    def search(self, **kwargs: Any):
        raise JobsAPIError("rate_limited", "too many requests", retryable=True)


class ExplodingClient:
    source = "exploding"

    def search(self, **kwargs: Any):
        raise ValueError("unexpected boom")


# ---------------------------------------------------------------------------
# The tool contract
# ---------------------------------------------------------------------------


def test_search_jobs_records_postings_and_summary(fixture_client) -> None:
    context, token = make_context(client=fixture_client, settings=make_settings(), attempt=1)
    try:
        raw = search_jobs.invoke(
            {"query": "Data Analyst", "location": "Bengaluru", "country_code": "in"}
        )
        summary = json.loads(raw)
        assert summary["ok"] is True
        assert summary["returned"] > 0
        assert summary["titles_preview"]
        assert context.collector.unique_count() > 0
        assert context.collector.call_count() == 1
    finally:
        reset_context(token)


def test_search_jobs_rejects_duplicate_calls(fixture_client) -> None:
    context, token = make_context(client=fixture_client, settings=make_settings(), attempt=1)
    try:
        args = {"query": "Data Analyst", "location": "Bengaluru", "country_code": "in"}
        search_jobs.invoke(args)
        duplicate = json.loads(search_jobs.invoke(args))
        assert duplicate["duplicate_call"] is True
        # A duplicate does not spend another call.
        assert context.collector.call_count() == 1
    finally:
        reset_context(token)


def test_search_jobs_enforces_budget(fixture_client) -> None:
    settings = make_settings(talent_scout_max_tool_calls=1)
    _context, token = make_context(client=fixture_client, settings=settings, attempt=1)
    try:
        search_jobs.invoke({"query": "Data Analyst", "location": "Bengaluru", "country_code": "in"})
        exhausted = json.loads(
            search_jobs.invoke(
                {"query": "Business Analyst", "location": "Bengaluru", "country_code": "in"}
            )
        )
        assert exhausted["ok"] is False
        assert exhausted["error"] == "budget_exhausted"
    finally:
        reset_context(token)


def test_search_jobs_validates_arguments(fixture_client) -> None:
    _, token = make_context(client=fixture_client, settings=make_settings(), attempt=1)
    try:
        missing = json.loads(search_jobs.invoke({"query": "  ", "country_code": "in"}))
        assert missing["error"] == "invalid_arguments"
        country = json.loads(search_jobs.invoke({"query": "Data Analyst", "country_code": "zz"}))
        assert country["error"] == "invalid_country"
    finally:
        reset_context(token)


def test_search_jobs_requires_a_run_context() -> None:
    payload = json.loads(search_jobs.invoke({"query": "Data Analyst", "country_code": "in"}))
    assert payload["error"] == "context_missing"


def test_search_jobs_turns_api_errors_into_readable_payloads() -> None:
    context, token = make_context(client=RaisingClient(), settings=make_settings(), attempt=1)
    try:
        payload = json.loads(search_jobs.invoke({"query": "Data Analyst", "country_code": "in"}))
        assert payload["ok"] is False
        assert payload["error"] == "rate_limited"
        assert payload["retryable"] is True
        assert context.collector.errors
        assert context.collector.calls[0].ok is False
    finally:
        reset_context(token)


def test_search_jobs_wraps_unexpected_errors() -> None:
    context, token = make_context(client=ExplodingClient(), settings=make_settings(), attempt=1)
    try:
        payload = json.loads(search_jobs.invoke({"query": "Data Analyst", "country_code": "in"}))
        assert payload["ok"] is False
        assert payload["error"] == "unexpected_error"
        assert context.collector.errors
    finally:
        reset_context(token)


# ---------------------------------------------------------------------------
# Planned (deterministic) loop
# ---------------------------------------------------------------------------


def test_planned_calls_respects_budget_and_skips(fixture_client) -> None:
    plan = _plan(title_variants=["A", "B", "C"], pages_per_query=2)
    calls = _planned_calls(plan, skip=set(), remaining_budget=3)
    assert len(calls) == 3
    first = calls[0]
    skip_key = (
        f"{first['query'].lower()}|{first['location'].lower()}|{first['country_code']}|"
        f"{first['max_days_old']}|{first['page']}"
    )
    remaining = _planned_calls(plan, skip={skip_key}, remaining_budget=10)
    assert all(
        call["query"] != first["query"] or call["page"] != first["page"] for call in remaining
    )


def test_planned_tool_loop_collects_postings(fixture_client) -> None:
    settings = make_settings(talent_scout_max_tool_calls=4)
    context, token = make_context(client=fixture_client, settings=settings, attempt=1)
    try:
        run = run_planned_tool_loop(tool_obj=search_jobs, plan=_plan(), context=context)
        assert run.postings
        assert run.tool_calls
        assert run.llm_calls == 0
        assert run.fallback_used is False
        assert context.collector.unique_count() > 0
    finally:
        reset_context(token)


# ---------------------------------------------------------------------------
# LLM-driven loop
# ---------------------------------------------------------------------------


class FakeBound:
    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses = list(responses)

    def invoke(self, messages):
        return self.responses.pop(0)


class FakeModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = responses
        self.bind_calls = 0

    def bind_tools(self, tools):
        self.bind_calls += 1
        assert tools
        return FakeBound(self._responses)


def _tool_call(query: str, *, call_id: str, location: str = "Bengaluru") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobs",
                "args": {"query": query, "location": location, "country_code": "in"},
                "id": call_id,
            }
        ],
    )


def test_llm_tool_loop_executes_tool_calls(fixture_client) -> None:
    model = FakeModel([_tool_call("Data Analyst", call_id="c1"), AIMessage(content="Done.")])
    settings = make_settings(talent_scout_max_tool_calls=4)
    context, token = make_context(client=fixture_client, settings=settings, attempt=1)
    try:
        run = run_llm_tool_loop(
            model=model,
            tool_obj=search_jobs,
            plan=_plan(target_postings=10),
            context=context,
        )
        assert model.bind_calls == 1
        assert run.llm_calls == 2
        assert run.assistant_note == "Done."
        assert run.tool_calls
        assert context.collector.unique_count() > 0
    finally:
        reset_context(token)


def test_llm_tool_loop_handles_parallel_calls(fixture_client) -> None:
    parallel = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobs",
                "args": {"query": "Data Analyst", "location": "Bengaluru", "country_code": "in"},
                "id": "c1",
            },
            {
                "name": "search_jobs",
                "args": {
                    "query": "Business Analyst",
                    "location": "Bengaluru",
                    "country_code": "in",
                },
                "id": "c2",
            },
        ],
    )
    model = FakeModel([parallel, AIMessage(content="Done.")])
    settings = make_settings(talent_scout_max_tool_calls=4)
    context, token = make_context(client=fixture_client, settings=settings, attempt=1)
    try:
        run = run_llm_tool_loop(
            model=model,
            tool_obj=search_jobs,
            plan=_plan(target_postings=10),
            context=context,
        )
        assert context.collector.call_count() == 2
        assert run.tool_calls
    finally:
        reset_context(token)


def test_llm_tool_loop_falls_back_to_deterministic_coverage(fixture_client) -> None:
    model = FakeModel([AIMessage(content="I cannot search.")])
    settings = make_settings(talent_scout_max_tool_calls=4)
    context, token = make_context(client=fixture_client, settings=settings, attempt=1)
    try:
        run = run_llm_tool_loop(
            model=model,
            tool_obj=search_jobs,
            plan=_plan(target_postings=10),
            context=context,
        )
        assert run.assistant_note == "I cannot search."
        assert run.fallback_used is True
        assert run.postings
        assert context.collector.unique_count() > 0
    finally:
        reset_context(token)


def test_llm_tool_loop_falls_back_when_model_raises(fixture_client) -> None:
    class BrokenModel:
        def bind_tools(self, tools):
            raise RuntimeError("provider down")

    context, token = make_context(client=fixture_client, settings=make_settings(), attempt=1)
    try:
        run = run_llm_tool_loop(
            model=BrokenModel(),
            tool_obj=search_jobs,
            plan=_plan(target_postings=10),
            context=context,
        )
        assert run.fallback_used is True
        assert run.postings
        assert run.errors and "llm_tool_loop" in run.errors[0]
    finally:
        reset_context(token)
