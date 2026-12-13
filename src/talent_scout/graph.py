"""The LangGraph state machine.

Flow
----
intake -> (clarify)* -> plan -> (approve plan)* -> fetch -> (broaden -> fetch)*
       -> dispatch (Send fan-out) -> analyze_batch x N -> merge -> write_brief

Human-in-the-loop pauses use ``interrupt()``. The graph is compiled with a
checkpointer, so a paused run can be resumed in another process (or another
Streamlit request) with ``Command(resume=...)``.

Every node is wrapped in a failure guard: a provider or API exception becomes a
``failed`` state with a readable error instead of a stack trace in the UI.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_store
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from talent_scout.analysis.metrics import assess_relevance, build_facts, dedupe_postings
from talent_scout.brief import assemble_brief
from talent_scout.config import Settings
from talent_scout.heuristics import _answers_as_dict
from talent_scout.jobs import JobsClient, build_jobs_client
from talent_scout.models import (
    QA,
    ClarifyingQuestion,
    DedupeStats,
    FetchAttempt,
    HiringRequest,
    IntakeAssessment,
    JobPosting,
    MarketFacts,
    ScoutState,
    SearchPlan,
)
from talent_scout.providers.base import Backend
from talent_scout.providers.llm import build_backend
from talent_scout.render import render_markdown
from talent_scout.tools import make_context, reset_context, search_jobs

logger = logging.getLogger(__name__)

MAX_BROADEN_LEVEL = 2


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _seconds_since(started_at: str | None) -> float:
    if not started_at:
        return 0.0
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return 0.0
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - started).total_seconds())


def _backend_calls(backend: Backend) -> int:
    invoker = getattr(backend, "invoker", None)
    return int(getattr(invoker, "last_calls", 0) or 0)


def _merge_counters(state: ScoutState, **increments: int) -> dict[str, int]:
    counters = dict(state.get("counters") or {})
    for key, value in increments.items():
        counters[key] = int(counters.get(key, 0)) + int(value)
    return counters


def _fail(name: str, exc: BaseException) -> dict[str, Any]:
    logger.exception("Node %s failed", name)
    return {
        "status": "failed",
        "error": f"{name}: {type(exc).__name__}: {exc}",
        "completed_at": _now(),
        "warnings": [f"{name} failed: {type(exc).__name__}: {exc}"],
    }


def guard(name: str, fn: Callable[[ScoutState], dict[str, Any]]):
    """Turn unexpected node errors into a terminal failed state.

    ``GraphInterrupt`` must bubble up so LangGraph can checkpoint the pause.
    """

    def wrapped(state: ScoutState) -> dict[str, Any]:
        try:
            return fn(state)
        except GraphInterrupt:
            raise
        except Exception as exc:
            return _fail(name, exc)

    wrapped.__name__ = f"{name}_node"
    return wrapped


def _failed(state: ScoutState) -> bool:
    return state.get("status") in {"failed", "cancelled"}


def _cancelled(reason: str) -> dict[str, Any]:
    return {
        "status": "cancelled",
        "error": None,
        "completed_at": _now(),
        "warnings": [reason],
    }


def _answer_map(answers: object, questions: list[ClarifyingQuestion]) -> dict[str, str]:
    raw = _answers_as_dict(answers)
    if raw:
        return raw
    if isinstance(answers, str) and answers.strip():
        required = next((q for q in questions if q.required), questions[0] if questions else None)
        if required:
            return {required.id: answers.strip()}
    return {}


def _qa_records(questions: list[ClarifyingQuestion], answers: object) -> list[QA]:
    answer_map = _answer_map(answers, questions)
    records: list[QA] = []
    for question in questions:
        answer = answer_map.get(question.id) or answer_map.get(question.field) or ""
        records.append(
            QA(
                question_id=question.id,
                field=question.field,
                question=question.question,
                answer=str(answer).strip(),
            )
        )
    return records


def _selected_postings(state: ScoutState) -> tuple[list[JobPosting], list[JobPosting]]:
    postings = [JobPosting.model_validate(item) for item in state.get("postings", [])]
    indices = [int(i) for i in state.get("analysis_indices", []) if 0 <= int(i) < len(postings)]
    if not indices:
        indices = [index for index, posting in enumerate(postings) if posting.relevant]
    return postings, [postings[index] for index in indices]


def _selection(state: ScoutState) -> list[int]:
    postings = state.get("postings", [])
    relevant = [
        (index, JobPosting.model_validate(item))
        for index, item in enumerate(postings)
        if item.get("relevant", True)
    ]
    if not relevant:
        return []
    # Most recent first, then strongest relevance. This keeps a capped sample
    # fresh instead of arbitrary.
    relevant.sort(
        key=lambda pair: (
            pair[1].created.timestamp() if pair[1].created else 0.0,
            pair[1].relevance_score,
        ),
        reverse=True,
    )
    return [index for index, _ in relevant]


def _load_preferences(user_id: str) -> dict[str, Any]:
    try:
        store = get_store()
    except Exception:
        return {}
    if store is None:
        return {}
    try:
        item = store.get(("profiles", user_id), "profile")
    except Exception:
        return {}
    value = getattr(item, "value", None)
    return dict(value) if isinstance(value, dict) else {}


def _save_preferences(user_id: str, request: HiringRequest) -> None:
    try:
        store = get_store()
        if store is None:
            return
        existing_item = store.get(("profiles", user_id), "profile")
        existing = getattr(existing_item, "value", None) or {}
        profile = dict(existing) if isinstance(existing, dict) else {}
        profile.update(
            {
                "default_country": request.country_code or profile.get("default_country"),
                "currency": request.currency or profile.get("currency"),
                "last_role": request.role,
                "last_location": request.location,
            }
        )
        if request.work_mode:
            profile["work_mode"] = request.work_mode.value
        store.put(("profiles", user_id), "profile", profile)
    except Exception:
        logger.debug("Could not persist long-term preferences", exc_info=True)


def _parse_plan_decision(decision: object, plan: SearchPlan) -> tuple[str, SearchPlan]:
    """Return (action, plan) for a plan-approval resume value."""
    if decision is None or decision is True:
        return "approve", plan
    if decision is False:
        return "reject", plan
    if isinstance(decision, str):
        low = decision.strip().lower()
        if low in {"reject", "cancel", "no", "n", "stop"}:
            return "reject", plan
        return "approve", plan
    if isinstance(decision, dict):
        action = str(decision.get("action") or "approve").lower()
        if action in {"reject", "cancel", "no", "stop"}:
            return "reject", plan
        edits = decision.get("plan") if isinstance(decision.get("plan"), dict) else decision
        assert isinstance(edits, dict)
        allowed = {
            key: value
            for key, value in edits.items()
            if key
            in {
                "role_title",
                "location",
                "country_code",
                "currency",
                "title_variants",
                "include_terms",
                "exclude_terms",
                "max_days_old",
                "target_postings",
                "pages_per_query",
                "notes",
            }
        }
        if allowed:
            plan = SearchPlan.model_validate({**plan.model_dump(mode="json"), **allowed})
        return "approve", plan
    return "approve", plan


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


@dataclass
class GraphRuntime:
    """Compiled graph plus the objects the caller may need to close."""

    graph: Any
    backend: Backend
    settings: Settings
    jobs_client: JobsClient
    owns_client: bool

    def close(self) -> None:
        if not self.owns_client:
            return
        closer = getattr(self.jobs_client, "close", None)
        if callable(closer):
            closer()


def build_graph(
    settings: Settings,
    *,
    backend: Backend | None = None,
    jobs_client: JobsClient | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> GraphRuntime:
    """Build and compile the agent graph.

    A ``GraphRuntime`` is returned so the same jobs client (and its circuit
    breaker/cache) is reused across fetch attempts and can be closed cleanly.
    """
    backend = backend or build_backend(settings)
    owns_client = jobs_client is None
    client = jobs_client or build_jobs_client(settings)
    checkpointer = checkpointer or MemorySaver()
    store = store or _default_store()

    # -- intake ---------------------------------------------------------
    def intake(state: ScoutState) -> dict[str, Any]:
        request = HiringRequest.model_validate(state["request"])
        preferences = _load_preferences(state.get("user_id", settings.talent_scout_user_id))
        started = time.perf_counter()
        assessment = backend.assess_intake(request, preferences)
        updated = request.model_copy(
            update={
                "role": assessment.normalized_role,
                "location": assessment.normalized_location or request.location,
                "country_code": assessment.country_code,
                "currency": assessment.currency,
                "seniority": assessment.seniority or request.seniority,
                "work_mode": assessment.work_mode or request.work_mode,
            }
        )
        # Save even when no clarification was needed, so long-term memory works
        # for clear requests too (not only the ambiguous path).
        _save_preferences(state.get("user_id", settings.talent_scout_user_id), updated)
        return {
            "request": updated.model_dump(mode="json"),
            "preferences": preferences,
            "intake": assessment.model_dump(mode="json"),
            "questions": [q.model_dump(mode="json") for q in assessment.questions],
            "assumptions": list(assessment.assumptions),
            "counters": _merge_counters(state, llm_calls=_backend_calls(backend)),
            "timings": {"intake": round(time.perf_counter() - started, 3)},
        }

    # -- clarify --------------------------------------------------------
    def clarify(state: ScoutState) -> dict[str, Any]:
        request = HiringRequest.model_validate(state["request"])
        assessment = IntakeAssessment.model_validate(state["intake"])
        questions = [ClarifyingQuestion.model_validate(q) for q in state.get("questions", [])]
        payload = {
            "kind": "clarification",
            "request": state.get("raw_request", ""),
            "questions": [q.model_dump(mode="json") for q in questions],
            "message": "Answer these questions to make the search specific enough.",
        }
        answers = interrupt(payload)
        if isinstance(answers, dict) and answers.get("cancel"):
            return _cancelled("Run cancelled by the user before searching.")
        if answers == "__cancel__":
            return _cancelled("Run cancelled by the user before searching.")

        started = time.perf_counter()
        outcome = backend.apply_clarifications(request, assessment, answers, questions)
        records = _qa_records(questions, answers)
        updated_intake = assessment.model_copy(
            update={
                "is_clear": True,
                "normalized_role": outcome.assessed_role,
                "normalized_location": outcome.assessed_location,
                "questions": [],
            }
        )
        _save_preferences(state.get("user_id", settings.talent_scout_user_id), outcome.request)
        return {
            "request": outcome.request.model_dump(mode="json"),
            "intake": updated_intake.model_dump(mode="json"),
            "questions": [],
            "clarifications": [
                *state.get("clarifications", []),
                *[qa.model_dump(mode="json") for qa in records],
            ],
            "clarification_rounds": int(state.get("clarification_rounds", 0)) + 1,
            "assumptions": list(outcome.assumptions),
            "counters": _merge_counters(state, llm_calls=_backend_calls(backend)),
            "timings": {"clarify": round(time.perf_counter() - started, 3)},
        }

    # -- plan -----------------------------------------------------------
    def plan(state: ScoutState) -> dict[str, Any]:
        request = HiringRequest.model_validate(state["request"])
        assessment = IntakeAssessment.model_validate(state["intake"])
        started = time.perf_counter()
        search_plan = backend.plan_search(request, assessment)
        approval_required = bool(
            state.get("plan_approval_required", settings.talent_scout_require_plan_approval)
        )
        return {
            "search_plan": search_plan.model_dump(mode="json"),
            "questions": [],
            "plan_approval_required": approval_required,
            "plan_approved": bool(state.get("plan_approved", False)) or not approval_required,
            "assumptions": list(search_plan.assumptions),
            "counters": _merge_counters(state, llm_calls=_backend_calls(backend)),
            "timings": {"plan": round(time.perf_counter() - started, 3)},
        }

    # -- optional plan approval pause ----------------------------------
    def approve_plan(state: ScoutState) -> dict[str, Any]:
        search_plan = SearchPlan.model_validate(state["search_plan"])
        decision = interrupt(
            {
                "kind": "plan_approval",
                "plan": search_plan.model_dump(mode="json"),
                "message": "Review the search plan before spending API calls.",
            }
        )
        action, final_plan = _parse_plan_decision(decision, search_plan)
        if action == "reject":
            return _cancelled("Search plan rejected by the user; no API calls were made.")
        return {
            "search_plan": final_plan.model_dump(mode="json"),
            "plan_approved": True,
            "assumptions": final_plan.assumptions,
        }

    # -- fetch ----------------------------------------------------------
    def fetch(state: ScoutState) -> dict[str, Any]:
        # Validate the request payload eagerly so a corrupt checkpoint fails here,
        # in the guarded node, rather than later in brief assembly.
        HiringRequest.model_validate(state["request"])
        search_plan = SearchPlan.model_validate(state["search_plan"])
        attempt = int(state.get("fetch_attempts", 0)) + 1
        started = time.perf_counter()
        context, token = make_context(client=client, settings=settings, attempt=attempt)
        try:
            run = backend.run_search(search_plan, search_jobs, context)
        finally:
            reset_context(token)

        previous = [JobPosting.model_validate(item) for item in state.get("postings", [])]
        new_postings = [posting.model_copy(deep=True) for posting in run.postings]
        all_postings = [*previous, *new_postings]
        deduped, dedupe = dedupe_postings(all_postings)
        assess_relevance(deduped, search_plan)
        latest_relevant = sum(
            1 for posting in deduped if posting.relevant and posting.fetch_attempt == attempt
        )
        cumulative_relevant = sum(1 for posting in deduped if posting.relevant)
        duration = round(time.perf_counter() - started, 2)
        history = FetchAttempt(
            attempt=attempt,
            broaden_level=search_plan.broaden_level,
            queries=list(search_plan.queries),
            tool_calls=run.tool_calls,
            postings_returned=len(new_postings),
            unique_after_dedupe=len(deduped),
            relevant=cumulative_relevant,
            errors=list(run.errors),
            duration_seconds=duration,
            broaden_action=search_plan.broaden_action,
            fallback_queries=[],
        )
        warnings = list(run.errors)
        if run.fallback_used:
            warnings.append(
                "Deterministic search coverage was used to top up the model's tool calls."
            )
        return {
            "postings": [posting.model_dump(mode="json") for posting in deduped],
            "dedupe": dedupe.model_dump(mode="json"),
            "fetch_attempts": attempt,
            "fetch_history": [*state.get("fetch_history", []), history.model_dump(mode="json")],
            "tool_calls": [call.model_dump(mode="json") for call in run.tool_calls],
            "last_fetch_relevant": latest_relevant,
            "warnings": warnings,
            "counters": _merge_counters(
                state, tool_calls=len(run.tool_calls), llm_calls=run.llm_calls
            ),
            "timings": {**dict(state.get("timings") or {}), f"fetch_{attempt}": duration},
        }

    # -- broaden --------------------------------------------------------
    def broaden(state: ScoutState) -> dict[str, Any]:
        request = HiringRequest.model_validate(state["request"])
        assessment = IntakeAssessment.model_validate(state["intake"])
        previous = SearchPlan.model_validate(state["search_plan"])
        level = min(previous.broaden_level + 1, MAX_BROADEN_LEVEL)
        started = time.perf_counter()
        next_plan = backend.plan_search(
            request,
            assessment,
            broaden_level=level,
            previous_plan=previous,
        )
        action = next_plan.broaden_action or f"Broadened search to level {level}."
        return {
            "search_plan": next_plan.model_dump(mode="json"),
            "assumptions": [action, *next_plan.assumptions],
            "counters": _merge_counters(state, llm_calls=_backend_calls(backend)),
            "timings": {
                **dict(state.get("timings") or {}),
                f"broaden_{level}": round(time.perf_counter() - started, 3),
            },
        }

    # -- fan out analysis ----------------------------------------------
    def dispatch(state: ScoutState) -> dict[str, Any]:
        selection = _selection(state)
        cap = max(1, settings.talent_scout_max_postings)
        capped = len(selection) > cap
        selected = selection[:cap]
        return {
            "analysis_indices": selected,
            "analysis_capped": capped,
            "timings": {"dispatch": 0.0},
        }

    def route_dispatch(state: ScoutState) -> object:
        if _failed(state):
            return END
        selection = state.get("analysis_indices", [])
        if not selection:
            return "merge_analysis"
        postings = state.get("postings", [])
        request = state.get("request", {})
        batch_size = max(1, settings.talent_scout_batch_size)
        sends: list[Send] = []
        for batch_id, start in enumerate(range(0, len(selection), batch_size)):
            indices = selection[start : start + batch_size]
            sends.append(
                Send(
                    "analyze_batch",
                    {
                        "batch_id": batch_id,
                        "global_offset": start,
                        "request": request,
                        "postings": [postings[index] for index in indices],
                        "thread_id": state.get("thread_id", ""),
                    },
                )
            )
        return sends

    # -- per-batch analysis --------------------------------------------
    def analyze_batch(payload: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        request = HiringRequest.model_validate(payload["request"])
        postings = [JobPosting.model_validate(item) for item in payload["postings"]]
        batch_id = int(payload["batch_id"])
        global_offset = int(payload["global_offset"])
        try:
            result = backend.analyze_batch(
                request,
                postings,
                global_offset=global_offset,
                batch_id=batch_id,
            )
            return {
                "analysis_batches": [result.model_dump(mode="json")],
                "warnings": list(result.warnings),
                "timings": {f"batch_{batch_id}": round(time.perf_counter() - started, 3)},
            }
        except GraphInterrupt:
            raise
        except Exception as exc:
            logger.exception("Batch %s failed", batch_id)
            return {
                "warnings": [f"Analysis batch {batch_id + 1} failed: {type(exc).__name__}: {exc}"],
                "timings": {f"batch_{batch_id}": round(time.perf_counter() - started, 3)},
            }

    # -- merge deterministic facts -------------------------------------
    def merge_analysis(state: ScoutState) -> dict[str, Any]:
        request = HiringRequest.model_validate(state["request"])
        search_plan = SearchPlan.model_validate(state["search_plan"])
        postings, analysed = _selected_postings(state)
        dedupe = DedupeStats.model_validate(state.get("dedupe") or {})
        started = time.perf_counter()
        facts = build_facts(
            request=request.model_dump(mode="json"),
            plan=search_plan,
            all_postings=postings,
            analysed_postings=analysed,
            dedupe=dedupe,
            fetch_history=list(state.get("fetch_history", [])),
            batch_results=list(state.get("analysis_batches", [])),
            data_source=getattr(client, "source", ""),
            sample_capped=bool(state.get("analysis_capped", False)),
        )
        batch_calls = sum(
            int(batch.get("llm_calls", 0)) for batch in state.get("analysis_batches", [])
        )
        return {
            "facts": facts.model_dump(mode="json"),
            "counters": _merge_counters(
                state,
                llm_calls=batch_calls,
                batches=len(state.get("analysis_batches", [])),
            ),
            "timings": {
                **dict(state.get("timings") or {}),
                "merge": round(time.perf_counter() - started, 3),
            },
        }

    # -- write the brief ------------------------------------------------
    def write_brief(state: ScoutState) -> dict[str, Any]:
        facts = MarketFacts.model_validate(state["facts"])
        postings, analysed = _selected_postings(state)
        started = time.perf_counter()
        draft = backend.write_brief(facts)
        questions = [QA.model_validate(item) for item in state.get("clarifications", [])]
        brief = assemble_brief(
            facts=facts,
            draft=draft,
            postings=analysed or postings,
            questions=questions,
            warnings=list(state.get("warnings", [])),
            assumptions=list(state.get("assumptions", [])),
            counters=dict(state.get("counters") or {}),
            elapsed_seconds=_seconds_since(state.get("started_at")),
            data_source=getattr(client, "source", ""),
            provider=getattr(backend, "provider", ""),
            model_name=getattr(backend, "model_name", ""),
            mode=settings.resolved_data_mode(),
        )
        markdown = render_markdown(brief)
        counters = _merge_counters(state, llm_calls=_backend_calls(backend))
        return {
            "brief": brief.model_dump(mode="json"),
            "brief_markdown": markdown,
            "status": "completed",
            "completed_at": _now(),
            "counters": counters,
            "timings": {
                **dict(state.get("timings") or {}),
                "write_brief": round(time.perf_counter() - started, 3),
            },
        }

    # -- routing --------------------------------------------------------
    def route_intake(state: ScoutState) -> str:
        if _failed(state):
            return END
        required = [q for q in state.get("questions", []) if q.get("required", True)]
        return "clarify" if required else "plan"

    def route_after_clarify(state: ScoutState) -> str:
        return END if _failed(state) else "plan"

    def route_plan(state: ScoutState) -> str:
        if _failed(state):
            return END
        if state.get("plan_approval_required") and not state.get("plan_approved"):
            return "approve_plan"
        return "fetch"

    def route_after_approval(state: ScoutState) -> str:
        return END if _failed(state) else "fetch"

    def route_fetch(state: ScoutState) -> str:
        if _failed(state):
            return END
        search_plan = SearchPlan.model_validate(state["search_plan"])
        attempts = int(state.get("fetch_attempts", 0))
        thin = int(state.get("last_fetch_relevant", 0)) < search_plan.enough_threshold
        can_broaden = (
            attempts < max(1, settings.talent_scout_max_fetch_attempts)
            and search_plan.broaden_level < MAX_BROADEN_LEVEL
        )
        return "broaden" if thin and can_broaden else "dispatch"

    def route_merge(state: ScoutState) -> str:
        return END if _failed(state) else "write_brief"

    # -- assemble -------------------------------------------------------
    builder = StateGraph(ScoutState)
    builder.add_node("intake", guard("intake", intake))
    builder.add_node("clarify", guard("clarify", clarify))
    builder.add_node("plan", guard("plan", plan))
    builder.add_node("approve_plan", guard("approve_plan", approve_plan))
    builder.add_node("fetch", guard("fetch", fetch))
    builder.add_node("broaden", guard("broaden", broaden))
    builder.add_node("dispatch", guard("dispatch", dispatch))
    builder.add_node("analyze_batch", analyze_batch)  # type: ignore[call-overload]
    builder.add_node("merge_analysis", guard("merge_analysis", merge_analysis))
    builder.add_node("write_brief", guard("write_brief", write_brief))

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake", route_intake, {"clarify": "clarify", "plan": "plan", END: END}
    )
    builder.add_conditional_edges("clarify", route_after_clarify, {"plan": "plan", END: END})
    builder.add_conditional_edges(
        "plan",
        route_plan,
        {"approve_plan": "approve_plan", "fetch": "fetch", END: END},
    )
    builder.add_conditional_edges(
        "approve_plan", route_after_approval, {"fetch": "fetch", END: END}
    )
    builder.add_conditional_edges(
        "fetch", route_fetch, {"broaden": "broaden", "dispatch": "dispatch", END: END}
    )
    builder.add_edge("broaden", "fetch")
    builder.add_conditional_edges(
        "dispatch",
        route_dispatch,
        {"analyze_batch": "analyze_batch", "merge_analysis": "merge_analysis", END: END},
    )
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_conditional_edges(
        "merge_analysis", route_merge, {"write_brief": "write_brief", END: END}
    )
    builder.add_edge("write_brief", END)

    compiled = builder.compile(checkpointer=checkpointer, store=store, name="talent_market_scout")
    return GraphRuntime(
        graph=compiled,
        backend=backend,
        settings=settings,
        jobs_client=client,
        owns_client=owns_client,
    )


def _default_store() -> BaseStore:
    from langgraph.store.memory import InMemoryStore

    return InMemoryStore()
