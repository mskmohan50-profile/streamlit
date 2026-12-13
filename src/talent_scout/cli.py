"""Command-line interface for Talent Market Scout.

Examples
--------
Interactive (default is live Adzuna + your configured LLM)::

    talent-scout run "Hiring a Data Analyst in Bengaluru, India" --out runs/data-analyst

Fully offline, deterministic demo::

    talent-scout run --fixture --heuristic "Data Analyst in Bengaluru, India"

Ambiguous request with scripted HITL answers::

    talent-scout run --fixture --heuristic "Engineer in Texas" \
        --answers '{"role_scope":"Software engineer","location_scope":"Austin metro"}'

Approve the search plan before spending API calls::

    talent-scout run --plan-approval --approve-plan "Data Analyst in Bengaluru"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from talent_scout.config import Settings
from talent_scout.models import ClarifyingQuestion, HiringRequest
from talent_scout.output import write_artifacts
from talent_scout.request_text import parse_request_text
from talent_scout.runner import ScoutRunner
from talent_scout.version import __version__

CANCEL = "__cancel__"
_EXIT_OK = 0
_EXIT_FAILED = 1
_EXIT_USAGE = 2
_EXIT_CANCELLED = 130


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="talent-scout",
        description=(
            "Turn a hiring request into an evidence-backed talent market brief, with a "
            "human-in-the-loop clarification pause."
        ),
    )
    parser.add_argument("--version", action="version", version=f"talent-scout {__version__}")
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override TALENT_SCOUT_LOG_LEVEL.",
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="Run the agent for one hiring request.")
    run.add_argument(
        "request", nargs="?", help="Free-text request, e.g. 'Data Analyst in Bangalore'."
    )
    run.add_argument("--role", help="Explicit role/title (overrides the parsed request role).")
    run.add_argument(
        "--location", help="Explicit location (overrides the parsed request location)."
    )
    run.add_argument("--country", help="ISO-2 country code, e.g. in, us, gb.")
    run.add_argument("--currency", help="ISO-3 currency code, e.g. INR, USD, GBP.")
    run.add_argument("--seniority", help="Seniority hint, e.g. senior, mid-level, entry.")
    run.add_argument(
        "--work-mode",
        choices=["onsite", "hybrid", "remote", "flexible"],
        help="Work arrangement for the role.",
    )
    run.add_argument("--details", help="Extra context to pass into intake.")

    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--fixture", action="store_true", help="Use bundled synthetic postings.")
    mode.add_argument("--live", action="store_true", help="Use the live Adzuna API.")

    llm = run.add_mutually_exclusive_group()
    llm.add_argument(
        "--heuristic", action="store_true", help="Use the deterministic offline backend."
    )
    llm.add_argument(
        "--provider",
        choices=["openai", "anthropic", "google"],
        help="LLM provider (overrides TALENT_SCOUT_LLM_PROVIDER).",
    )
    run.add_argument("--model", help="Model name (overrides TALENT_SCOUT_LLM_MODEL).")

    run.add_argument(
        "--plan-approval",
        action="store_true",
        help="Pause after planning so a human can approve or reject the search plan.",
    )
    run.add_argument(
        "--approve-plan",
        action="store_true",
        help="Automatically approve the plan (non-interactive). Implies --plan-approval.",
    )
    run.add_argument(
        "--answers",
        help=(
            "JSON object of scripted clarification answers, e.g. "
            '\'{"role_scope":"Software engineer"}\'. May also be a path to a JSON file.'
        ),
    )
    run.add_argument(
        "--answers-file",
        type=Path,
        help="Path to a JSON object of scripted clarification answers (shell-quoting friendly).",
    )
    run.add_argument(
        "--auto",
        action="store_true",
        help="Answer clarification questions with sensible defaults (non-interactive demo).",
    )
    run.add_argument(
        "--yes",
        action="store_true",
        help="Shorthand for --auto --approve-plan.",
    )
    run.add_argument("--thread-id", help="Reuse an existing checkpoint thread id.")
    run.add_argument(
        "--user-id", help="Long-term-memory profile key (default: TALENT_SCOUT_USER_ID)."
    )
    run.add_argument(
        "--out",
        type=Path,
        help="Directory for request/questions/brief/run/transcript artifacts.",
    )
    run.add_argument(
        "--json", action="store_true", help="Print the brief JSON instead of Markdown."
    )
    run.add_argument("--quiet", action="store_true", help="Suppress progress messages on stderr.")
    run.add_argument("--max-postings", type=int, help="Cap the number of postings analysed.")
    run.add_argument("--batch-size", type=int, help="Postings per analysis batch.")
    run.add_argument("--max-fetch-attempts", type=int, help="Maximum retrieval rounds (1-3).")

    sub.add_parser("providers", help="Show configured providers and data mode.")
    return parser


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings()
    updates: dict[str, Any] = {}

    if args.log_level:
        updates["talent_scout_log_level"] = args.log_level
    if getattr(args, "fixture", False):
        updates["talent_scout_data_mode"] = "fixture"
    elif getattr(args, "live", False):
        updates["talent_scout_data_mode"] = "live"
    if getattr(args, "heuristic", False):
        updates["talent_scout_llm_provider"] = "heuristic"
        updates.setdefault("talent_scout_llm_model", "deterministic-rules-v1")
    elif getattr(args, "provider", None):
        updates["talent_scout_llm_provider"] = args.provider
    if getattr(args, "model", None):
        updates["talent_scout_llm_model"] = args.model
    if getattr(args, "plan_approval", False) or getattr(args, "approve_plan", False):
        updates["talent_scout_require_plan_approval"] = True
    if getattr(args, "max_postings", None):
        updates["talent_scout_max_postings"] = max(1, args.max_postings)
    if getattr(args, "batch_size", None):
        updates["talent_scout_batch_size"] = max(1, args.batch_size)
    if getattr(args, "max_fetch_attempts", None):
        updates["talent_scout_max_fetch_attempts"] = max(1, min(3, args.max_fetch_attempts))
    if getattr(args, "user_id", None):
        updates["talent_scout_user_id"] = args.user_id

    return settings.model_copy(update=updates) if updates else settings


def describe_settings(settings: Settings) -> str:
    return (
        f"data={settings.resolved_data_mode()} "
        f"llm={settings.talent_scout_llm_provider}/{settings.talent_scout_llm_model} "
        f"batch={settings.talent_scout_batch_size} "
        f"max_postings={settings.talent_scout_max_postings}"
    )


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def request_from_args(args: argparse.Namespace) -> HiringRequest:
    request = parse_request_text(args.request) if args.request else HiringRequest()
    updates: dict[str, Any] = {}
    if args.role:
        updates["role"] = args.role
    if args.location:
        updates["location"] = args.location
    if args.country:
        updates["country_code"] = args.country.lower()
    if args.currency:
        updates["currency"] = args.currency.upper()
    if args.seniority:
        updates["seniority"] = args.seniority
    if args.work_mode:
        updates["work_mode"] = args.work_mode
    if args.details:
        updates["details"] = args.details
    if updates:
        request = request.model_copy(update=updates)
    raw = args.request or request.describe()
    if not request.raw_request:
        request = request.model_copy(update={"raw_request": raw})
    if not request.role.strip():
        raise SystemExit("A role is required. Pass a request sentence or --role.")
    return request


def load_scripted_answers(value: str) -> dict[str, str] | str:
    candidate = Path(value)
    text = candidate.read_text(encoding="utf-8") if candidate.is_file() else value
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--answers is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("--answers must be a JSON object of {question_id: answer}.")
    return {str(key): str(val) for key, val in payload.items()}


def _auto_answer(question: ClarifyingQuestion) -> str:
    if question.field == "seniority":
        return "Any level"
    if question.options:
        return question.options[0]
    return "Any"


def prompt_questions(
    questions: list[ClarifyingQuestion],
    *,
    auto: bool,
    scripted: dict[str, str] | str | None,
) -> dict[str, str] | str:
    if isinstance(scripted, dict):
        return scripted
    if scripted == CANCEL:
        return CANCEL
    if auto:
        return {question.id: _auto_answer(question) for question in questions}

    answers: dict[str, str] = {}
    print("\nThe agent needs a little more information:\n", file=sys.stderr)
    for index, question in enumerate(questions, start=1):
        required = "required" if question.required else "optional"
        print(f"{index}. {question.question} ({required})", file=sys.stderr)
        print(f"   Why: {question.why}", file=sys.stderr)
        if question.options:
            for option_index, option in enumerate(question.options, start=1):
                print(f"     {option_index}) {option}", file=sys.stderr)
        while True:
            hint = "number/text"
            raw = input(f"   Answer [{hint}, 'cancel' to stop]: ").strip()
            if raw.lower() in {"cancel", "quit", "exit"}:
                return CANCEL
            if not raw:
                if not question.required:
                    break
                print("   This question is required. Enter an answer or 'cancel'.", file=sys.stderr)
                continue
            if raw.isdigit() and question.options and 1 <= int(raw) <= len(question.options):
                raw = question.options[int(raw) - 1]
            answers[question.id] = raw
            break
    return answers


def prompt_plan(plan: dict[str, Any]) -> dict[str, Any] | str:
    print("\nSearch plan\n-----------", file=sys.stderr)
    print(f"  Role:        {plan.get('role_title')}", file=sys.stderr)
    print(f"  Location:    {plan.get('location')}", file=sys.stderr)
    print(f"  Variants:    {', '.join(plan.get('title_variants', []))}", file=sys.stderr)
    print(f"  Date window: {plan.get('max_days_old')} days", file=sys.stderr)
    print(f"  Target:      {plan.get('target_postings')} postings", file=sys.stderr)
    while True:
        raw = input("Approve this plan? [Y]es / [n]o / [e]dit / [c]ancel: ").strip().lower()
        if raw in {"", "y", "yes"}:
            return {"action": "approve"}
        if raw in {"n", "no"}:
            return {"action": "reject"}
        if raw in {"c", "cancel", "quit", "exit"}:
            return CANCEL
        if raw in {"e", "edit"}:
            print(
                "Paste a JSON object with any of: role_title, location, max_days_old, "
                "target_postings, title_variants, include_terms, exclude_terms, notes.",
                file=sys.stderr,
            )
            try:
                edits = json.loads(input("> ").strip() or "{}")
            except json.JSONDecodeError as exc:
                print(f"Invalid JSON: {exc}", file=sys.stderr)
                continue
            if not isinstance(edits, dict):
                print("The edits must be a JSON object.", file=sys.stderr)
                continue
            return {"action": "approve", "plan": edits}
        print("Please answer y, n, e or c.", file=sys.stderr)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _write_outputs(
    result: Any,
    out_dir: Path,
    *,
    request_text: str,
    quiet: bool,
) -> dict[str, Path]:
    paths = write_artifacts(result, out_dir, request_text=request_text)
    if not quiet:
        print(f"\nArtifacts written to {out_dir}:", file=sys.stderr)
        for name, path in paths.items():
            print(f"  - {name}: {path.name}", file=sys.stderr)
    return paths


def run_command(args: argparse.Namespace) -> int:
    settings = settings_from_args(args)
    logging.basicConfig(
        level=getattr(logging, settings.talent_scout_log_level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    request = request_from_args(args)
    raw_text = args.request or request.describe()
    if args.answers and args.answers_file:
        raise SystemExit("Use either --answers or --answers-file, not both.")
    scripted_source = args.answers_file or args.answers
    scripted = load_scripted_answers(str(scripted_source)) if scripted_source else None
    auto = bool(args.auto or args.yes)
    approve_plan = bool(args.approve_plan or args.yes)
    interactive = sys.stdin.isatty() and not auto and scripted is None

    if not args.quiet:
        print(f"Talent Market Scout · {describe_settings(settings)}", file=sys.stderr)
        print(f"Request: {request.describe()}", file=sys.stderr)
        if settings.resolved_data_mode() == "fixture":
            print(
                "Note: fixture mode uses synthetic postings, not live market data.", file=sys.stderr
            )

    try:
        with ScoutRunner.create(settings) as runner:
            result = runner.start(
                request,
                thread_id=args.thread_id,
                user_id=args.user_id,
                raw_request=raw_text,
                require_plan_approval=settings.talent_scout_require_plan_approval,
            )
            if not args.quiet:
                print(f"Thread: {result.thread_id} · status={result.status}", file=sys.stderr)

            while result.status.startswith("awaiting"):
                if result.status == "awaiting_clarification":
                    answers = prompt_questions(
                        result.intermediate_questions,
                        auto=auto,
                        scripted=scripted,
                    )
                    if answers == CANCEL:
                        runner.resume(result.thread_id, CANCEL, user_id=args.user_id)
                        print("Run cancelled.", file=sys.stderr)
                        return _EXIT_CANCELLED
                    if not args.quiet:
                        print(f"Answers: {answers}", file=sys.stderr)
                    result = runner.resume(result.thread_id, answers, user_id=args.user_id)
                elif result.status == "awaiting_plan_approval":
                    if approve_plan:
                        decision: Any = {"action": "approve"}
                    elif interactive:
                        decision = prompt_plan(result.state.get("search_plan", {}) or {})
                    else:
                        decision = {"action": "approve"}
                        if not args.quiet:
                            print(
                                "Auto-approving the plan because stdin is not interactive. "
                                "Use --answers/--auto/--approve-plan for scripted runs.",
                                file=sys.stderr,
                            )
                    if decision == CANCEL:
                        runner.resume(result.thread_id, CANCEL, user_id=args.user_id)
                        print("Run cancelled.", file=sys.stderr)
                        return _EXIT_CANCELLED
                    result = runner.resume(result.thread_id, decision, user_id=args.user_id)
                else:
                    print(f"Unhandled pause state: {result.status}", file=sys.stderr)
                    return _EXIT_FAILED
                if not args.quiet:
                    print(f"status={result.status}", file=sys.stderr)

            if result.brief is None:
                print(f"Run did not produce a brief (status={result.status}).", file=sys.stderr)
                if result.state.get("error"):
                    print(f"Error: {result.state['error']}", file=sys.stderr)
                payload = json.dumps(result.run_record, indent=2, ensure_ascii=False)
                if args.json:
                    print(payload)
                elif args.out:
                    _write_outputs(result, args.out, request_text=raw_text, quiet=args.quiet)
                return _EXIT_FAILED

            if args.out:
                _write_outputs(result, args.out, request_text=raw_text, quiet=args.quiet)
            if args.json:
                print(
                    json.dumps(result.brief.model_dump(mode="json"), indent=2, ensure_ascii=False)
                )
            elif not args.out:
                print(result.markdown)
            elif not args.quiet:
                print(
                    f"Brief ID: {result.brief.brief_id} · {result.brief.hiring_outlook.value}",
                    file=sys.stderr,
                )
            return _EXIT_OK
    except KeyboardInterrupt:
        print(
            "\nInterrupted. The checkpoint remains in memory for this process only.",
            file=sys.stderr,
        )
        return _EXIT_CANCELLED
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return _EXIT_USAGE


def providers_command(args: argparse.Namespace) -> int:
    settings = Settings()
    print(
        f"Data mode: {settings.resolved_data_mode()} (configured: {settings.talent_scout_data_mode})"
    )
    print(
        "Adzuna:     "
        + ("configured" if settings.adzuna_app_id and settings.adzuna_app_key else "no credentials")
    )
    print(f"LLM:        {settings.talent_scout_llm_provider}/{settings.talent_scout_llm_model}")
    for provider in ("openai", "anthropic", "google"):
        state = "key set" if settings.api_key_for(provider) else "no key"
        print(f"  - {provider}: {state}")
    return _EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {None, ""}:
        parser.print_help()
        return _EXIT_USAGE
    if args.command == "run":
        return run_command(args)
    if args.command == "providers":
        return providers_command(args)
    parser.error(f"Unknown command: {args.command}")
    return _EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
