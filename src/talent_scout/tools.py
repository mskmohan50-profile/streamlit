"""The jobs API as a LangChain tool, plus the bounded tool-calling loop.

The model only ever sees a compact search summary (counts + a few titles), not
50 full descriptions per call. The collector keeps the full postings for
analysis. That keeps tool context small and stops the model from "analysing"
raw postings inside the search step.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from talent_scout.config import Settings
from talent_scout.geo import SUPPORTED_COUNTRIES
from talent_scout.jobs import JobsAPIError, JobsClient
from talent_scout.models import JobPosting, SearchPlan, SearchRun, ToolCallRecord

logger = logging.getLogger(__name__)


@dataclass
class Collector:
    """Thread-safe accumulator for postings and tool-call telemetry."""

    postings: list[JobPosting] = field(default_factory=list)
    calls: list[ToolCallRecord] = field(default_factory=list)
    responses: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def has_call(self, key: str) -> bool:
        with self._lock:
            return key in self.responses

    def record(
        self,
        *,
        key: str,
        summary: dict[str, Any],
        call: ToolCallRecord,
        postings: list[JobPosting],
    ) -> None:
        with self._lock:
            self.responses[key] = summary
            self.calls.append(call)
            self.postings.extend(postings)
            if call.error:
                self.errors.append(call.error)

    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    def unique_count(self) -> int:
        with self._lock:
            keys = {
                (p.source, p.external_id)
                if p.external_id
                else (p.source, p.url or f"{p.title}|{p.company}|{p.location}")
                for p in self.postings
            }
            return len(keys)


@dataclass
class ToolContext:
    client: JobsClient
    collector: Collector
    settings: Settings
    attempt: int = 1
    max_calls: int = 10
    source_label: str = ""


_TOOL_CONTEXT: ContextVar[ToolContext | None] = ContextVar(
    "talent_scout_tool_context", default=None
)


def _error(message: str, *, kind: str = "tool_error", **extra: Any) -> str:
    return json.dumps({"ok": False, "error": kind, "message": message, **extra}, ensure_ascii=False)


@tool
def search_jobs(
    query: str,
    location: str = "",
    country_code: str = "in",
    max_days_old: int = 30,
    page: int = 1,
) -> str:
    """Search one page of live job postings for a title or keyword.

    Use one call per title variant. A page returns up to 50 postings. The result
    contains counts and a few titles; full postings are retained for analysis.
    Never invent postings: only results returned by this tool exist.

    Args:
        query: Job title or keyword phrase, e.g. "Data Analyst".
        location: City, state or country, e.g. "Bangalore" or "Austin, TX".
        country_code: Adzuna ISO-2 country code, e.g. "in", "us", "gb".
        max_days_old: Freshness window in days (1-180).
        page: 1-based result page.
    """
    context = _TOOL_CONTEXT.get()
    if context is None:
        return _error("Search tool called outside a run context.", kind="context_missing")
    query = (query or "").strip()
    if not query:
        return _error(
            "query must be a non-empty job title or keyword phrase.", kind="invalid_arguments"
        )
    country_code = (country_code or context.settings.adzuna_country).strip().lower()
    if country_code not in SUPPORTED_COUNTRIES:
        return _error(
            f"Unsupported country code '{country_code}'. Supported: {', '.join(sorted(SUPPORTED_COUNTRIES))}.",
            kind="invalid_country",
        )
    page = max(1, min(int(page), 10))
    max_days_old = max(1, min(int(max_days_old), 180))
    key = f"{query.lower()}|{(location or '').lower()}|{country_code}|{max_days_old}|{page}"

    if context.collector.has_call(key):
        return json.dumps(
            {
                "ok": True,
                "duplicate_call": True,
                "query": query,
                "page": page,
                "message": "This exact query/page was already executed; reuse those results and try a different variant.",
            }
        )
    if context.collector.call_count() >= context.max_calls:
        return _error(
            f"Tool-call budget of {context.max_calls} exhausted. Work with the results already returned.",
            kind="budget_exhausted",
        )

    started = time.perf_counter()
    try:
        response = context.client.search(
            query=query,
            location=location or "",
            country=country_code,
            max_days_old=max_days_old,
            page=page,
            results_per_page=context.settings.adzuna_results_per_page,
        )
    except JobsAPIError as exc:
        duration = int((time.perf_counter() - started) * 1000)
        record = ToolCallRecord(
            query=query,
            location=location or "",
            page=page,
            ok=False,
            error=f"{exc.kind}: {exc}",
            duration_ms=duration,
        )
        context.collector.record(
            key=key,
            summary={"ok": False, "error": exc.kind, "message": str(exc)},
            call=record,
            postings=[],
        )
        return _error(str(exc), kind=exc.kind, retryable=exc.retryable)
    except Exception as exc:
        logger.exception("Unexpected jobs API failure")
        duration = int((time.perf_counter() - started) * 1000)
        record = ToolCallRecord(
            query=query,
            location=location or "",
            page=page,
            ok=False,
            error=f"unexpected_error: {exc}",
            duration_ms=duration,
        )
        context.collector.record(
            key=key,
            summary={"ok": False, "error": "unexpected_error", "message": str(exc)},
            call=record,
            postings=[],
        )
        return _error(f"Unexpected jobs API failure: {exc}", kind="unexpected_error")

    duration = int((time.perf_counter() - started) * 1000)
    parsed: list[JobPosting] = []
    for raw in response.postings:
        try:
            posting = JobPosting.model_validate(raw)
        except Exception as exc:
            logger.warning("Skipping malformed posting: %s", exc)
            continue
        posting.fetch_attempt = context.attempt
        if not posting.found_by:
            posting.found_by = [query]
        parsed.append(posting)

    summary: dict[str, Any] = {
        "ok": True,
        "query": query,
        "location": location or "",
        "country_code": country_code,
        "page": page,
        "total_available": response.total,
        "returned": len(parsed),
        "cached": response.cached,
        "source": response.source,
        "titles_preview": [p.title for p in parsed[:5]],
        "message": (
            f"Returned {len(parsed)} postings for '{query}' in {location or country_code} "
            f"(page {page}, {response.total} matches available)."
        ),
    }
    if response.meta.get("warning"):
        summary["warning"] = response.meta["warning"]
    record = ToolCallRecord(
        query=query,
        location=location or "",
        page=page,
        ok=True,
        returned=len(parsed),
        total_available=response.total,
        cached=response.cached,
        duration_ms=duration,
    )
    context.collector.record(key=key, summary=summary, call=record, postings=parsed)
    return json.dumps(summary, ensure_ascii=False)


SEARCH_SYSTEM_PROMPT = """You are the search executor for a labour-market research agent.
You can only call the `search_jobs` tool. Do not write a search plan, do not invent postings, and do not analyse pay.

Rules:
1. Execute the supplied plan. Call search_jobs once per title variant, starting at page 1.
2. Use the plan's location, country_code and max_days_old. Do not change them.
3. Only request page 2+ if the target number of postings has not been reached.
4. Avoid duplicate queries. The tool budget is limited; stop when the target is met.
5. When finished, reply with one short sentence describing what you searched. No markdown.
"""


def _planned_calls(
    plan: SearchPlan, *, skip: set[str], remaining_budget: int
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for page in range(1, max(1, plan.pages_per_query) + 1):
        for title in plan.queries:
            key = f"{title.lower()}|{(plan.location or '').lower()}|{plan.country_code}|{plan.max_days_old}|{page}"
            if key in skip:
                continue
            calls.append(
                {
                    "query": title,
                    "location": plan.location,
                    "country_code": plan.country_code,
                    "max_days_old": plan.max_days_old,
                    "page": page,
                }
            )
            if len(calls) >= remaining_budget:
                return calls
    return calls


def _execute_tool_call(tool_obj, args: dict[str, Any]) -> str:
    try:
        return tool_obj.invoke(args)
    except Exception as exc:
        logger.exception("Tool invocation failed")
        return _error(f"Tool invocation failed: {exc}", kind="tool_invocation_error")


def run_llm_tool_loop(
    *,
    model,
    tool_obj,
    plan: SearchPlan,
    context: ToolContext,
) -> SearchRun:
    """Bounded ReAct-style loop with deterministic coverage as a safety net."""
    plan_payload = {
        "role_title": plan.role_title,
        "title_variants": plan.queries,
        "location": plan.location,
        "country_code": plan.country_code,
        "max_days_old": plan.max_days_old,
        "target_postings": plan.target_postings,
        "pages_per_query": plan.pages_per_query,
        "tool_budget": context.max_calls,
    }
    messages: list[Any] = [
        SystemMessage(content=SEARCH_SYSTEM_PROMPT),
        HumanMessage(content="SEARCH PLAN:\n" + json.dumps(plan_payload, indent=2)),
    ]
    llm_calls = 0
    assistant_note = ""
    try:
        # Binding can fail (auth/model errors) before any message is sent; keep
        # it inside the try so the deterministic coverage fallback still runs.
        bound = model.bind_tools([tool_obj])
        for _ in range(max(1, context.settings.talent_scout_max_tool_steps)):
            response = bound.invoke(messages)
            llm_calls += 1
            if not isinstance(response, AIMessage):
                break
            messages.append(response)
            tool_calls = response.tool_calls or []
            if not tool_calls:
                assistant_note = str(response.content)[:500]
                break
            calls = [
                call
                for call in tool_calls
                if call.get("name") == "search_jobs" and isinstance(call.get("args"), dict)
            ]
            if not calls:
                assistant_note = "Model requested no supported tools."
                break
            if len(calls) == 1:
                results = [_execute_tool_call(tool_obj, calls[0]["args"])]
            else:
                with ThreadPoolExecutor(max_workers=min(3, len(calls))) as pool:
                    futures = [
                        pool.submit(copy_context().run, _execute_tool_call, tool_obj, call["args"])
                        for call in calls
                    ]
                    results = [future.result() for future in futures]
            for call, result in zip(calls, results, strict=False):
                messages.append(
                    ToolMessage(
                        content=result,
                        tool_call_id=str(call.get("id") or "unknown"),
                        name="search_jobs",
                    )
                )
            if context.collector.call_count() >= context.max_calls:
                break
    except Exception as exc:
        logger.warning("Tool-calling loop failed: %s", exc)
        context.collector.errors.append(f"llm_tool_loop: {exc}")
        assistant_note = f"Tool-calling loop failed ({exc}); deterministic fallback used."

    fallback_used = False
    if (
        context.collector.unique_count() < plan.target_postings
        and context.collector.call_count() < context.max_calls
    ):
        remaining = context.max_calls - context.collector.call_count()
        fallback_calls = _planned_calls(
            plan, skip=set(context.collector.responses), remaining_budget=remaining
        )
        if fallback_calls:
            fallback_used = True
            for args in fallback_calls:
                if context.collector.call_count() >= context.max_calls:
                    break
                _execute_tool_call(tool_obj, args)
                if context.collector.unique_count() >= plan.target_postings:
                    break

    return SearchRun(
        postings=list(context.collector.postings),
        tool_calls=list(context.collector.calls),
        errors=list(context.collector.errors),
        assistant_note=assistant_note,
        fallback_used=fallback_used,
        llm_calls=llm_calls,
    )


def run_planned_tool_loop(*, tool_obj, plan: SearchPlan, context: ToolContext) -> SearchRun:
    """Deterministic executor used by the offline/heuristic backend.

    It still calls the real ``@tool`` exposed to the model, so the tool contract,
    budget, caching, errors and telemetry are exercised in tests and samples.
    """
    fallback_used = False
    for args in _planned_calls(plan, skip=set(), remaining_budget=context.max_calls):
        if context.collector.call_count() >= context.max_calls:
            break
        _execute_tool_call(tool_obj, args)
        if (
            context.collector.unique_count() >= plan.target_postings
            and context.collector.call_count() >= len(plan.queries)
        ):
            break
    if not context.collector.calls:
        fallback_used = True
    return SearchRun(
        postings=list(context.collector.postings),
        tool_calls=list(context.collector.calls),
        errors=list(context.collector.errors),
        assistant_note="Rule-based executor called the search tool for each planned variant.",
        fallback_used=fallback_used,
        llm_calls=0,
    )


def make_context(
    *,
    client: JobsClient,
    settings: Settings,
    attempt: int,
) -> tuple[ToolContext, Any]:
    collector = Collector()
    context = ToolContext(
        client=client,
        collector=collector,
        settings=settings,
        attempt=attempt,
        max_calls=settings.talent_scout_max_tool_calls,
        source_label=getattr(client, "source", "jobs API"),
    )
    token = _TOOL_CONTEXT.set(context)
    return context, token


def reset_context(token: Any) -> None:
    _TOOL_CONTEXT.reset(token)
