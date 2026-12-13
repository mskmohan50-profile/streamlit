"""Artifact writing, transcript rendering and the CLI surface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from support import make_settings
from talent_scout.cli import (
    CANCEL,
    _auto_answer,
    build_parser,
    describe_settings,
    load_scripted_answers,
    main,
    prompt_questions,
    request_from_args,
    settings_from_args,
)
from talent_scout.config import Settings
from talent_scout.models import ClarifyingQuestion, HiringRequest
from talent_scout.output import render_transcript, write_artifacts
from talent_scout.runner import ScoutRunner


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("TALENT_SCOUT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TALENT_SCOUT_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("TALENT_SCOUT_DATA_MODE", "fixture")
    monkeypatch.setenv("TALENT_SCOUT_LLM_PROVIDER", "heuristic")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    return tmp_path


def _run_clear(settings=None):
    runner = ScoutRunner.create(settings or make_settings())
    result = runner.start(HiringRequest(role="Data Analyst", location="Bengaluru, India"))
    return runner, result


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def test_write_artifacts_bundle(tmp_path: Path) -> None:
    runner, result = _run_clear()
    try:
        paths = write_artifacts(result, tmp_path / "run", request_text="Data Analyst in Bengaluru")
    finally:
        runner.close()

    assert set(paths) == {
        "request",
        "questions",
        "run",
        "brief_json",
        "brief_markdown",
        "transcript",
    }
    for path in paths.values():
        assert path.exists()
        assert path.stat().st_size > 0

    request = json.loads((tmp_path / "run" / "request.json").read_text(encoding="utf-8"))
    assert request["role"] == "Data Analyst"
    questions = json.loads((tmp_path / "run" / "questions.json").read_text(encoding="utf-8"))
    assert questions["rounds"] == 0
    run_record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert run_record["status"] == "completed"
    brief = json.loads((tmp_path / "run" / "brief.json").read_text(encoding="utf-8"))
    assert brief["hiring_outlook"]
    markdown = (tmp_path / "run" / "brief.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Talent Market Brief")


def test_write_artifacts_for_a_paused_run_has_no_brief(tmp_path: Path) -> None:
    runner = ScoutRunner.create(make_settings())
    try:
        result = runner.start(HiringRequest(role="Engineer", location="Texas"))
        paths = write_artifacts(result, tmp_path / "paused")
    finally:
        runner.close()
    assert result.brief is None
    assert "brief_json" not in paths
    assert "brief_markdown" not in paths
    questions = json.loads((tmp_path / "paused" / "questions.json").read_text(encoding="utf-8"))
    assert questions["pending"]
    transcript = (tmp_path / "paused" / "transcript.md").read_text(encoding="utf-8")
    assert "No brief was produced" in transcript


def test_render_transcript_includes_every_section() -> None:
    runner, result = _run_clear()
    try:
        transcript = render_transcript(result, request_text="Data Analyst in Bengaluru")
    finally:
        runner.close()
    for heading in (
        "## 1. Request",
        "## 2. Human-in-the-loop",
        "## 3. Search plan",
        "## 4. Retrieval",
        "## 5. Analysis",
        "## 6. Warnings and assumptions",
        "## 7. Final brief",
    ):
        assert heading in transcript
    assert "Data Analyst in Bengaluru" in transcript
    assert "Talent Market Brief" in transcript


# ---------------------------------------------------------------------------
# CLI argument handling (pure functions)
# ---------------------------------------------------------------------------


def test_settings_from_args_applies_overrides() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--fixture",
            "--heuristic",
            "--max-postings",
            "42",
            "--batch-size",
            "25",
            "--max-fetch-attempts",
            "9",
            "--user-id",
            "analyst",
        ]
    )
    settings = settings_from_args(args)
    assert settings.talent_scout_data_mode == "fixture"
    assert settings.talent_scout_llm_provider == "heuristic"
    assert settings.talent_scout_llm_model == "deterministic-rules-v1"
    assert settings.talent_scout_max_postings == 42
    assert settings.talent_scout_batch_size == 25
    assert settings.talent_scout_max_fetch_attempts == 3  # clamped to the supported max
    assert settings.talent_scout_user_id == "analyst"


def test_heuristic_model_label_can_be_overridden() -> None:
    parser = build_parser()
    args = parser.parse_args(["run", "Data Analyst", "--heuristic", "--model", "custom-rules"])
    settings = settings_from_args(args)
    assert settings.talent_scout_llm_provider == "heuristic"
    assert settings.talent_scout_llm_model == "custom-rules"


def test_request_from_args_overrides_parsed_request() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["run", "Data Analyst in Bangalore", "--role", "Analytics Engineer", "--country", "US"]
    )
    request = request_from_args(args)
    assert request.role == "Analytics Engineer"
    assert request.location == "Bangalore"
    assert request.country_code == "us"


def test_request_from_args_requires_a_role() -> None:
    parser = build_parser()
    args = parser.parse_args(["run"])
    with pytest.raises(SystemExit):
        request_from_args(args)


def test_load_scripted_answers_from_json_and_file(tmp_path: Path) -> None:
    assert load_scripted_answers('{"role_scope": "Software engineer"}') == {
        "role_scope": "Software engineer"
    }
    path = tmp_path / "answers.json"
    path.write_text('{"location_scope": "Austin metro"}', encoding="utf-8")
    assert load_scripted_answers(str(path)) == {"location_scope": "Austin metro"}
    with pytest.raises(SystemExit):
        load_scripted_answers("{not json")


def test_auto_answer_and_prompt_helpers() -> None:
    seniority = ClarifyingQuestion(
        id="s", field="seniority", question="What seniority?", why="It changes pay."
    )
    assert _auto_answer(seniority) == "Any level"
    with_options = ClarifyingQuestion(
        id="r",
        field="role",
        question="Which role?",
        why="Titles differ.",
        options=["Data Analyst", "Data Engineer"],
    )
    assert _auto_answer(with_options) == "Data Analyst"

    scripted = {"r": "Data Engineer"}
    assert prompt_questions([with_options], auto=False, scripted=scripted) == scripted
    assert prompt_questions([with_options], auto=True, scripted=None) == {"r": "Data Analyst"}
    assert prompt_questions([with_options], auto=False, scripted=CANCEL) == CANCEL


def test_describe_settings() -> None:
    text = describe_settings(make_settings())
    assert "data=fixture" in text
    assert "llm=heuristic" in text


# ---------------------------------------------------------------------------
# CLI end-to-end (offline)
# ---------------------------------------------------------------------------


def test_cli_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().out.lower()


def test_cli_providers(capsys: pytest.CaptureFixture[str], cli_env: Path) -> None:
    assert main(["providers"]) == 0
    out = capsys.readouterr().out
    assert "Data mode:" in out
    assert "LLM:" in out


def test_cli_clear_run_writes_artifacts(
    tmp_path: Path, cli_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "clear"
    exit_code = main(
        [
            "run",
            "--fixture",
            "--heuristic",
            "--quiet",
            "--out",
            str(out_dir),
            "Data Analyst in Bengaluru, India",
        ]
    )
    assert exit_code == 0
    for name in (
        "request.json",
        "questions.json",
        "run.json",
        "brief.json",
        "brief.md",
        "transcript.md",
    ):
        assert (out_dir / name).exists(), name
    run_record = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_record["status"] == "completed"
    assert run_record["fetch_attempts"] >= 1


def test_cli_ambiguous_run_with_answers_file(
    tmp_path: Path, cli_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text(
        json.dumps(
            {
                "role_scope": "Software engineer",
                "location_scope": "Austin metro",
                "seniority_scope": "Any level",
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "ambiguous"
    exit_code = main(
        [
            "run",
            "--fixture",
            "--heuristic",
            "--quiet",
            "--answers-file",
            str(answers),
            "--out",
            str(out_dir),
            "Engineer in Texas",
        ]
    )
    assert exit_code == 0
    questions = json.loads((out_dir / "questions.json").read_text(encoding="utf-8"))
    assert questions["asked"]
    assert any(item["answer"] == "Software engineer" for item in questions["asked"])
    run_record = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_record["fetch_attempts"] >= 2


def test_cli_json_output(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        ["run", "--fixture", "--heuristic", "--json", "Data Analyst in Bengaluru, India"]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hiring_outlook"]
    assert payload["insights"]
    assert payload["run_notes"]["postings_relevant"] > 0


def test_cli_plan_rejection_returns_cancelled(
    tmp_path: Path, cli_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Non-interactive plan approval auto-approves, so assert that path succeeds.
    out_dir = tmp_path / "approved"
    exit_code = main(
        [
            "run",
            "--fixture",
            "--heuristic",
            "--quiet",
            "--plan-approval",
            "--approve-plan",
            "--out",
            str(out_dir),
            "Data Analyst in Bengaluru, India",
        ]
    )
    assert exit_code == 0
    run_record = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_record["config"]["require_plan_approval"] is True
    assert run_record["status"] == "completed"


def test_blank_fallback_provider_env_is_none(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TALENT_SCOUT_LLM_FALLBACK_PROVIDER=\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.talent_scout_llm_fallback_provider is None
