"""High-level runner around the compiled LangGraph.

The graph itself is deliberately oblivious to the UI. ``ScoutRunner`` owns the
checkpointer, the thread config and the translation between a graph snapshot and
the plain ``ScoutResult`` envelope that the CLI, Streamlit app, samples and tests
all consume.

Typical use::

    runner = ScoutRunner.create(settings)
    result = runner.start(request)
    while result.awaiting_input:
        result = runner.resume(result.thread_id, answer_payload)
    print(result.markdown)

The same instance can be kept in memory for a single process, or rebuilt in a
later process when a persistent checkpointer (Postgres, Redis, ...) is supplied.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import GraphRuntime, build_graph
from talent_scout.jobs import JobsClient
from talent_scout.models import (
    QA,
    ClarifyingQuestion,
    HiringRequest,
    MarketBrief,
    ScoutResult,
    empty_initial_state,
)
from talent_scout.providers.base import Backend

logger = logging.getLogger(__name__)

AWAITING_CLARIFICATION = "awaiting_clarification"
AWAITING_PLAN_APPROVAL = "awaiting_plan_approval"
AWAITING_INPUT = "awaiting_input"

_AWAITING = {AWAITING_CLARIFICATION, AWAITING_PLAN_APPROVAL, AWAITING_INPUT}


def new_thread_id() -> str:
    return f"scout-{uuid.uuid4().hex[:12]}"


@dataclass
class ScoutRunner:
    """Owns one compiled graph plus its checkpointer and store."""

    settings: Settings
    runtime: GraphRuntime
    checkpointer: BaseCheckpointSaver
    store: BaseStore
    _closed: bool = field(default=False, init=False, repr=False)

    # -- construction ---------------------------------------------------
    @classmethod
    def create(
        cls,
        settings: Settings | None = None,
        *,
        backend: Backend | None = None,
        jobs_client: JobsClient | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        store: BaseStore | None = None,
    ) -> ScoutRunner:
        settings = settings or Settings()
        checkpointer = checkpointer or MemorySaver()
        if store is None:
            from langgraph.store.memory import InMemoryStore

            store = InMemoryStore()
        runtime = build_graph(
            settings,
            backend=backend,
            jobs_client=jobs_client,
            checkpointer=checkpointer,
            store=store,
        )
        return cls(
            settings=settings,
            runtime=runtime,
            checkpointer=checkpointer,
            store=store,
        )

    # -- public API -----------------------------------------------------
    def start(
        self,
        request: HiringRequest,
        *,
        thread_id: str | None = None,
        user_id: str | None = None,
        raw_request: str | None = None,
        require_plan_approval: bool | None = None,
    ) -> ScoutResult:
        """Start a new run and return either a brief or a pause."""
        thread_id = thread_id or new_thread_id()
        user_id = user_id or self.settings.talent_scout_user_id
        if require_plan_approval is None:
            require_plan_approval = self.settings.talent_scout_require_plan_approval
        state = empty_initial_state(
            request,
            thread_id=thread_id,
            user_id=user_id,
            raw_request=raw_request,
            require_plan_approval=require_plan_approval,
        )
        raw = self.runtime.graph.invoke(state, self._config(thread_id, user_id))
        return self._to_result(thread_id, dict(raw))

    def resume(self, thread_id: str, value: object, *, user_id: str | None = None) -> ScoutResult:
        """Resume a paused run with the user's answer or decision."""
        user_id = user_id or self.settings.talent_scout_user_id
        raw = self.runtime.graph.invoke(Command(resume=value), self._config(thread_id, user_id))
        return self._to_result(thread_id, dict(raw))

    def answer_clarifications(
        self, thread_id: str, answers: dict[str, str] | str, *, user_id: str | None = None
    ) -> ScoutResult:
        """Convenience wrapper for the clarification pause."""
        return self.resume(thread_id, answers, user_id=user_id)

    def decide_plan(
        self,
        thread_id: str,
        *,
        approve: bool,
        plan: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> ScoutResult:
        """Convenience wrapper for the optional plan-approval pause."""
        payload: dict[str, Any] = {"action": "approve" if approve else "reject"}
        if plan is not None:
            payload["plan"] = plan
        return self.resume(thread_id, payload, user_id=user_id)

    def pending_interrupt(
        self, thread_id: str, *, user_id: str | None = None
    ) -> dict[str, Any] | None:
        """Return the pause payload for a thread without advancing it."""
        user_id = user_id or self.settings.talent_scout_user_id
        snapshot = self.runtime.graph.get_state(self._config(thread_id, user_id))
        interrupts = list(getattr(snapshot, "interrupts", ()) or ())
        if not interrupts:
            return None
        return _interrupt_value(interrupts[0])

    def get_state(self, thread_id: str, *, user_id: str | None = None) -> dict[str, Any]:
        user_id = user_id or self.settings.talent_scout_user_id
        snapshot = self.runtime.graph.get_state(self._config(thread_id, user_id))
        values = dict(getattr(snapshot, "values", {}) or {})
        return _public_state(values)

    def is_awaiting_input(self, result: ScoutResult) -> bool:
        return result.status in _AWAITING

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.runtime.close()
        finally:
            closer = getattr(self.store, "close", None)
            if callable(closer):
                closer()

    # -- context manager ------------------------------------------------
    def __enter__(self) -> ScoutRunner:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals ------------------------------------------------------
    def _config(self, thread_id: str, user_id: str) -> dict[str, Any]:
        return {
            "configurable": {
                "thread_id": thread_id,
                "user_id": user_id,
            }
        }

    def _to_result(self, thread_id: str, raw: dict[str, Any]) -> ScoutResult:
        payload = _interrupt_payload(raw)
        state = _public_state(raw)
        status = str(state.get("status") or "running")
        if payload is not None:
            kind = str(payload.get("kind") or "")
            status = {
                "clarification": AWAITING_CLARIFICATION,
                "plan_approval": AWAITING_PLAN_APPROVAL,
            }.get(kind, AWAITING_INPUT)

        request_payload = dict(state.get("request") or {})
        if not request_payload:
            request_payload = HiringRequest().model_dump(mode="json")
        request = HiringRequest.model_validate(request_payload)

        brief: MarketBrief | None = None
        if state.get("brief"):
            try:
                brief = MarketBrief.model_validate(state["brief"])
            except Exception:
                logger.exception("Could not parse the brief for thread %s", thread_id)

        clarifications = [QA.model_validate(item) for item in state.get("clarifications", [])]
        intermediate: list[ClarifyingQuestion] = []
        if status == AWAITING_CLARIFICATION and payload:
            for item in payload.get("questions", []) or []:
                try:
                    intermediate.append(ClarifyingQuestion.model_validate(item))
                except Exception:
                    logger.debug("Skipping malformed clarifying question", exc_info=True)
        elif state.get("questions"):
            for item in state.get("questions", []):
                try:
                    intermediate.append(ClarifyingQuestion.model_validate(item))
                except Exception:
                    logger.debug("Skipping malformed clarifying question", exc_info=True)

        return ScoutResult(
            thread_id=thread_id,
            status=status,
            request=request,
            brief=brief,
            markdown=str(state.get("brief_markdown") or ""),
            questions=[qa for qa in clarifications if qa.answer],
            intermediate_questions=intermediate,
            run_record=self._run_record(thread_id, raw, payload),
            state=state,
        )

    def _run_record(
        self, thread_id: str, raw: dict[str, Any], payload: dict[str, Any] | None
    ) -> dict[str, Any]:
        state = _public_state(raw)
        status = str(state.get("status") or "running")
        if payload is not None:
            kind = str(payload.get("kind") or "")
            status = {
                "clarification": AWAITING_CLARIFICATION,
                "plan_approval": AWAITING_PLAN_APPROVAL,
            }.get(kind, AWAITING_INPUT)

        batches = []
        for batch in state.get("analysis_batches", []) or []:
            batches.append(
                {
                    "batch_id": batch.get("batch_id"),
                    "analyzed": batch.get("analyzed", 0),
                    "posting_indices": batch.get("posting_indices", []),
                    "llm_calls": batch.get("llm_calls", 0),
                    "warnings": batch.get("warnings", []),
                    "error": batch.get("error"),
                }
            )

        brief_payload = state.get("brief") or {}
        return {
            "thread_id": thread_id,
            "status": status,
            "mode": self.settings.resolved_data_mode(),
            "data_source": getattr(self.runtime.jobs_client, "source", ""),
            "llm_provider": getattr(self.runtime.backend, "provider", ""),
            "llm_model": getattr(self.runtime.backend, "model_name", ""),
            "started_at": state.get("started_at"),
            "completed_at": state.get("completed_at"),
            "raw_request": state.get("raw_request"),
            "request": state.get("request"),
            "plan": state.get("search_plan"),
            "clarifications": state.get("clarifications", []),
            "questions_asked": [
                {
                    "id": qa.get("question_id"),
                    "field": qa.get("field"),
                    "question": qa.get("question"),
                    "answer": qa.get("answer"),
                }
                for qa in state.get("clarifications", []) or []
            ],
            "pending_interrupt": payload,
            "fetch_attempts": state.get("fetch_attempts", 0),
            "fetch_history": state.get("fetch_history", []),
            "dedupe": state.get("dedupe", {}),
            "tool_calls": state.get("tool_calls", []),
            "analysis": {
                "batch_size": self.settings.talent_scout_batch_size,
                "batch_count": len(batches),
                "batches": batches,
                "capped": bool(state.get("analysis_capped", False)),
                "analyzed_indices": state.get("analysis_indices", []),
            },
            "assumptions": state.get("assumptions", []),
            "warnings": state.get("warnings", []),
            "counters": state.get("counters", {}),
            "timings": state.get("timings", {}),
            "error": state.get("error"),
            "brief_id": brief_payload.get("brief_id"),
            "outlook": brief_payload.get("hiring_outlook"),
            "config": {
                "target_postings": self.settings.talent_scout_target_postings,
                "enough_threshold": self.settings.talent_scout_enough_threshold,
                "max_fetch_attempts": self.settings.talent_scout_max_fetch_attempts,
                "max_tool_calls": self.settings.talent_scout_max_tool_calls,
                "max_postings": self.settings.talent_scout_max_postings,
                "require_plan_approval": bool(state.get("plan_approval_required", False)),
            },
        }


# ---------------------------------------------------------------------------
# Checkpoint / interrupt helpers
# ---------------------------------------------------------------------------


def _interrupt_value(item: Any) -> dict[str, Any]:
    value = getattr(item, "value", item)
    if isinstance(value, dict):
        return value
    return {"kind": "unknown", "value": value}


def _interrupt_payload(raw: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = raw.get("__interrupt__") or ()
    if not interrupts:
        return None
    first = interrupts[0] if isinstance(interrupts, (list, tuple)) else interrupts
    return _interrupt_value(first)


def _public_state(raw: dict[str, Any]) -> dict[str, Any]:
    """Strip LangGraph-private keys so the state can be serialised anywhere."""
    return {key: value for key, value in raw.items() if not str(key).startswith("__")}


__all__ = [
    "AWAITING_CLARIFICATION",
    "AWAITING_INPUT",
    "AWAITING_PLAN_APPROVAL",
    "ScoutRunner",
    "new_thread_id",
]
