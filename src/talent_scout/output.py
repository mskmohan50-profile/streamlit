"""Write a finished run to disk as a reproducible artifact bundle.

A run directory contains:

  request.json     the structured request that was executed
  questions.json   every clarifying question and answer (the HITL record)
  brief.json       the typed, evidence-backed MarketBrief
  brief.md         the human-facing one-pager
  run.json         full observability record (attempts, tools, batches, timings)
  transcript.md    a readable end-to-end trace for reviewers

Keeping all six makes the samples auditable: a reviewer can diff the input, the
questions asked, the evidence and the prose.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from talent_scout.models import ScoutResult
from talent_scout.render import render_markdown


def _dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"


def _table(rows: list[tuple[str, str]]) -> str:
    if not rows:
        return "_None._"
    lines = ["| Field | Value |", "| --- | --- |"]
    for key, value in rows:
        lines.append(f"| {key} | {str(value).replace('|', chr(92) + '|')} |")
    return "\n".join(lines)


def render_transcript(result: ScoutResult, *, request_text: str | None = None) -> str:
    """A readable trace of the run: intake, HITL, plan, retrieval, output."""
    record = result.run_record or {}
    state = result.state or {}
    request = result.request
    plan = record.get("plan") or {}
    lines: list[str] = [
        f"# Run transcript — {request.role} in {request.location}",
        "",
        f"- **Thread:** `{result.thread_id}`",
        f"- **Status:** `{result.status}`",
        f"- **Mode:** `{record.get('mode', '')}`",
        f"- **Data source:** {record.get('data_source', '')}",
        f"- **LLM:** {record.get('llm_provider', '')}/{record.get('llm_model', '')}",
        f"- **Started:** {record.get('started_at', '')}",
        f"- **Completed:** {record.get('completed_at', '')}",
        "",
        "## 1. Request",
        "",
        "```text",
        request_text or str(state.get("raw_request") or request.describe()),
        "```",
        "",
        _table(
            [
                ("Role", request.role),
                ("Location", request.location),
                ("Country", request.country_code or ""),
                ("Currency", request.currency or ""),
                ("Seniority", request.seniority or ""),
                ("Work mode", request.work_mode.value if request.work_mode else ""),
            ]
        ),
        "",
        "## 2. Human-in-the-loop",
        "",
    ]

    questions = result.questions
    if questions:
        lines.extend(["| Question | Answer |", "| --- | --- |"])
        for qa in questions:
            lines.append(
                f"| {qa.question.replace('|', chr(92) + '|')} | "
                f"{(qa.answer or '_no answer_').replace('|', chr(92) + '|')} |"
            )
    else:
        lines.append("_No clarification was required; the request was specific enough to search._")
    lines.extend(
        [
            "",
            f"Clarification rounds: **{int(state.get('clarification_rounds', 0) or 0)}**. "
            f"Plan approval required: **{bool(state.get('plan_approval_required', False))}**.",
            "",
            "## 3. Search plan",
            "",
            _table(
                [
                    ("Role title", plan.get("role_title", "")),
                    ("Location", plan.get("location", "")),
                    ("Title variants", ", ".join(plan.get("title_variants", []))),
                    ("Date window", f"{plan.get('max_days_old', '')} days"),
                    ("Target postings", plan.get("target_postings", "")),
                    ("Enough threshold", plan.get("enough_threshold", "")),
                    ("Broaden level", plan.get("broaden_level", 0)),
                ]
            ),
            "",
            "## 4. Retrieval",
            "",
        ]
    )

    attempts = record.get("fetch_history", []) or []
    if attempts:
        lines.extend(
            [
                "| Attempt | Level | Location | Queries | Tool calls | Returned | Unique | Relevant | Errors |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for attempt in attempts:
            lines.append(
                "| {attempt} | {level} | {location} | {queries} | {calls} | {returned} | {unique} | "
                "{relevant} | {errors} |".format(
                    attempt=attempt.get("attempt", ""),
                    level=attempt.get("broaden_level", 0),
                    location=plan.get("location", ""),
                    queries=len(attempt.get("queries", []) or []),
                    calls=len(attempt.get("tool_calls", []) or []),
                    returned=attempt.get("postings_returned", 0),
                    unique=attempt.get("unique_after_dedupe", 0),
                    relevant=attempt.get("relevant", 0),
                    errors=len(attempt.get("errors", []) or []),
                )
            )
        broaden = [
            attempt.get("broaden_action") for attempt in attempts if attempt.get("broaden_action")
        ]
        if broaden:
            lines.extend(["", "**Broadening performed:**", ""])
            lines.extend(f"- {action}" for action in broaden)
    else:
        lines.append("_No retrieval attempts recorded._")

    dedupe = record.get("dedupe") or {}
    analysis = record.get("analysis") or {}
    counters = record.get("counters") or {}
    lines.extend(
        [
            "",
            "## 5. Analysis",
            "",
            _table(
                [
                    ("Raw postings", dedupe.get("input_count", 0)),
                    ("Unique postings", dedupe.get("unique_count", 0)),
                    ("Duplicates removed", dedupe.get("duplicates_removed", 0)),
                    ("Batches", analysis.get("batch_count", 0)),
                    ("Batch size", analysis.get("batch_size", "")),
                    ("Sample capped", analysis.get("capped", False)),
                    ("LLM calls", counters.get("llm_calls", 0)),
                    ("Tool calls", counters.get("tool_calls", 0)),
                ]
            ),
            "",
            "## 6. Warnings and assumptions",
            "",
            "### Warnings",
            "",
        ]
    )
    warnings = record.get("warnings", []) or []
    lines.extend([f"- {item}" for item in warnings] or ["_None._"])
    lines.extend(["", "### Assumptions", ""])
    assumptions = record.get("assumptions", []) or []
    lines.extend([f"- {item}" for item in assumptions] or ["_None._"])

    lines.extend(["", "## 7. Final brief", ""])
    if result.brief is not None:
        rendered = result.markdown or render_markdown(result.brief)
        # Demote the brief's headings so the transcript stays a single document.
        lines.append(
            "\n".join(
                f"##{line}" if line.startswith("#") else line for line in rendered.splitlines()
            )
        )
    else:
        lines.append(
            f"_No brief was produced. Status: `{result.status}`; error: {state.get('error')}._"
        )
    lines.append("")
    return "\n".join(lines)


def write_artifacts(
    result: ScoutResult,
    directory: str | Path,
    *,
    request_text: str | None = None,
    write_transcript: bool = True,
) -> dict[str, Path]:
    """Write the standard artifact bundle and return the paths written."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    request_path = out / "request.json"
    request_path.write_text(_dump(result.request.model_dump(mode="json")), encoding="utf-8")
    paths["request"] = request_path

    questions_path = out / "questions.json"
    payload = {
        "asked": [qa.model_dump(mode="json") for qa in result.questions],
        "pending": [q.model_dump(mode="json") for q in result.intermediate_questions]
        if result.intermediate_questions
        else [],
        "rounds": int((result.state or {}).get("clarification_rounds", 0) or 0),
    }
    questions_path.write_text(_dump(payload), encoding="utf-8")
    paths["questions"] = questions_path

    run_path = out / "run.json"
    run_path.write_text(_dump(result.run_record), encoding="utf-8")
    paths["run"] = run_path

    if result.brief is not None:
        brief_json = out / "brief.json"
        brief_json.write_text(_dump(result.brief.model_dump(mode="json")), encoding="utf-8")
        paths["brief_json"] = brief_json

        brief_md = out / "brief.md"
        brief_md.write_text(result.markdown or render_markdown(result.brief), encoding="utf-8")
        paths["brief_markdown"] = brief_md

    if write_transcript:
        transcript = out / "transcript.md"
        transcript.write_text(
            render_transcript(result, request_text=request_text), encoding="utf-8"
        )
        paths["transcript"] = transcript

    return paths


__all__ = ["render_transcript", "write_artifacts"]
