"""Streamlit UI for Talent Market Scout.

Run with::

    streamlit run streamlit_app.py

The app keeps the compiled graph and its in-memory checkpointer in
``st.session_state``. That is what makes the clarification and plan-approval
pauses resumable across Streamlit reruns without re-running earlier nodes.
"""

from __future__ import annotations

import contextlib
import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st

from talent_scout.config import Settings
from talent_scout.models import ClarifyingQuestion, HiringRequest, MarketBrief, ScoutResult
from talent_scout.output import render_transcript, write_artifacts
from talent_scout.request_text import parse_request_text
from talent_scout.runner import ScoutRunner

CLEAR_SAMPLE = "Hiring a Data Analyst in Bengaluru, India"
AMBIGUOUS_SAMPLE = "We need an Engineer in Texas"
PROVIDER_OPTIONS = {
    "heuristic (offline)": "heuristic",
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google",
}
MODEL_DEFAULTS = {
    "heuristic": "deterministic-rules-v1",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "google": "gemini-2.0-flash",
}


def _inject_styles() -> None:
    """White canvas, navy sidebar, blue actions and rounded cards."""
    st.markdown(
        """
<style>
:root {
  --ts-navy: #0b1f3a;
  --ts-navy-2: #12305c;
  --ts-blue: #2563eb;
  --ts-blue-dark: #1d4ed8;
  --ts-ink: #0f172a;
  --ts-muted: #64748b;
  --ts-line: #e2e8f0;
}

html, body, .stApp {
  background: #ffffff;
  color: var(--ts-ink);
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}
[data-testid="stHeader"] {
  background: rgba(255, 255, 255, 0.88);
  backdrop-filter: blur(8px);
}
.block-container {
  max-width: 1180px;
  padding-top: 2rem;
  padding-bottom: 4rem;
}

/* Navy sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--ts-navy) 0%, var(--ts-navy-2) 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}
section[data-testid="stSidebar"] * { color: #eaf1fb; }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] strong { color: #ffffff; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] small { color: #b9c8de !important; }
section[data-testid="stSidebar"] label { color: #dbe6f6 !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, 0.14); }
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="select"] * {
  color: var(--ts-ink) !important;
}
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: #ffffff !important;
  border-radius: 10px !important;
  border-color: rgba(255, 255, 255, 0.35) !important;
}
section[data-testid="stSidebar"] input::placeholder,
section[data-testid="stSidebar"] textarea::placeholder { color: #94a3b8 !important; }
section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.28);
  background: rgba(255, 255, 255, 0.08);
  color: #ffffff;
  font-weight: 600;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255, 255, 255, 0.16);
  border-color: rgba(255, 255, 255, 0.55);
  color: #ffffff;
}

/* Blue primary actions */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(180deg, var(--ts-blue), var(--ts-blue-dark));
  border: 1px solid var(--ts-blue-dark);
  color: #ffffff;
  border-radius: 10px;
  font-weight: 650;
  padding: 0.55rem 1.1rem;
  box-shadow: 0 6px 16px rgba(37, 99, 235, 0.22);
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
  background: var(--ts-blue-dark);
  border-color: var(--ts-blue-dark);
  color: #ffffff;
  box-shadow: 0 8px 20px rgba(37, 99, 235, 0.3);
}

/* Quiet secondary actions */
.stButton > button[kind="secondary"],
.stDownloadButton > button {
  background: #ffffff;
  border: 1px solid var(--ts-line);
  border-radius: 10px;
  color: var(--ts-ink);
  font-weight: 600;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
  border-color: #93c5fd;
  color: var(--ts-blue-dark);
}

/* Rounded bordered containers become cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #ffffff;
  border: 1px solid var(--ts-line) !important;
  border-radius: 18px !important;
  padding: 1rem 1.15rem !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: #cbd5e1 !important;
  box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
}

/* Metric cards */
div[data-testid="stMetric"] {
  background: linear-gradient(180deg, #ffffff, #f8fafc);
  border: 1px solid var(--ts-line);
  border-radius: 16px;
  padding: 1rem 1.1rem;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
div[data-testid="stMetric"] label { color: var(--ts-muted); font-weight: 600; }
div[data-testid="stMetricValue"] { color: var(--ts-navy); font-weight: 750; }

/* Tabs */
button[data-baseweb="tab"] { border-radius: 10px 10px 0 0; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--ts-blue); }
div[data-baseweb="tab-highlight"] { background-color: var(--ts-blue); }

/* Job posting cards */
.ts-job-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
  gap: 14px;
  margin: 0.5rem 0 1.5rem;
}
a.ts-job-card, div.ts-job-card {
  display: flex;
  flex-direction: column;
  min-height: 132px;
  background: #ffffff;
  border: 1px solid var(--ts-line);
  border-radius: 16px;
  padding: 16px 16px 14px;
  text-decoration: none !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
}
a.ts-job-card:hover {
  transform: translateY(-2px);
  border-color: #93c5fd;
  box-shadow: 0 14px 30px rgba(37, 99, 235, 0.13);
}
.ts-job-title { color: var(--ts-navy) !important; font-weight: 750; font-size: 0.98rem; line-height: 1.32; }
.ts-job-company { color: #475569 !important; font-size: 0.86rem; margin-top: 5px; }
.ts-job-foot {
  margin-top: auto;
  padding-top: 14px;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  color: var(--ts-blue) !important;
  font-size: 0.78rem;
  font-weight: 700;
}
.ts-job-badge {
  color: #1d4ed8 !important;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 0.68rem;
  font-weight: 700;
}

div[data-testid="stAlert"] { border-radius: 14px; }
h1, h2, h3, h4 { color: var(--ts-navy); letter-spacing: -0.01em; }
</style>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------


def _reset() -> None:
    runner = st.session_state.pop("runner", None)
    if runner is not None:
        with contextlib.suppress(Exception):
            runner.close()
    for key in ("result", "settings", "request_text", "saved_dir"):
        st.session_state.pop(key, None)


def _result() -> ScoutResult | None:
    return st.session_state.get("result")


def _store_result(result: ScoutResult) -> None:
    st.session_state.result = result


# ---------------------------------------------------------------------------
# Sidebar / settings
# ---------------------------------------------------------------------------


def _sidebar_settings() -> tuple[Settings, bool]:
    st.sidebar.header("Configuration")

    provider_label = st.sidebar.selectbox(
        "Reasoning engine",
        list(PROVIDER_OPTIONS),
        index=0,
        help=(
            "Heuristic is fully offline and deterministic. The other providers call a "
            "real model with structured output, using the same Pydantic contracts."
        ),
    )
    provider = PROVIDER_OPTIONS[provider_label]
    default_model = MODEL_DEFAULTS[provider]
    model = st.sidebar.text_input("Model", value=default_model, disabled=provider == "heuristic")

    data_label = st.sidebar.radio(
        "Jobs data",
        ["fixture (synthetic)", "live (Adzuna)", "auto"],
        index=0,
        help="Fixture data is bundled and reproducible. Live calls the Adzuna API.",
    )
    data_mode = {
        "fixture (synthetic)": "fixture",
        "live (Adzuna)": "live",
        "auto": "auto",
    }[data_label]

    plan_approval = st.sidebar.checkbox(
        "Pause for plan approval",
        value=False,
        help="Adds a second human-in-the-loop pause before any jobs API calls are made.",
    )

    with st.sidebar.expander("Advanced", expanded=False):
        batch_size = st.slider("Postings per analysis batch", 10, 100, 50, 10)
        max_postings = st.slider("Maximum postings analysed", 50, 1000, 500, 50)
        max_attempts = st.slider("Maximum retrieval rounds", 1, 3, 3)
        user_id = st.text_input("Memory profile", value="default")

    settings = Settings(
        talent_scout_llm_provider=provider,
        talent_scout_llm_model=model or default_model,
        talent_scout_data_mode=data_mode,
        talent_scout_require_plan_approval=plan_approval,
        talent_scout_batch_size=batch_size,
        talent_scout_max_postings=max_postings,
        talent_scout_max_fetch_attempts=max_attempts,
        talent_scout_user_id=user_id or "default",
    )

    st.sidebar.divider()
    st.sidebar.caption("Samples")
    if st.sidebar.button("Load clear sample", width="stretch"):
        st.session_state.request_text = CLEAR_SAMPLE
        st.rerun()
    if st.sidebar.button("Load ambiguous sample", width="stretch"):
        st.session_state.request_text = AMBIGUOUS_SAMPLE
        st.rerun()
    st.sidebar.divider()
    if st.sidebar.button("Start a new run", width="stretch", type="secondary"):
        _reset()
        st.rerun()
    st.sidebar.caption(
        "A run keeps its checkpoint in this browser session. The CLI writes the same "
        "artifact bundle to disk."
    )
    return settings, plan_approval


def _configured_status(settings: Settings) -> None:
    mode = settings.resolved_data_mode()
    if mode == "fixture":
        st.warning(
            "Fixture mode: postings are synthetic and reproducible. Numbers demonstrate the "
            "agent, not the real market. Add Adzuna keys and switch to live for real data.",
            icon="⚠️",
        )
    elif mode == "live" and not (settings.adzuna_app_id and settings.adzuna_app_key):
        st.error(
            "Live mode selected but ADZUNA_APP_ID / ADZUNA_APP_KEY are not configured. "
            "Switch to fixture or add credentials to .env.",
            icon="🔑",
        )
    if settings.talent_scout_llm_provider != "heuristic":
        key = settings.api_key_for(settings.talent_scout_llm_provider)
        if not key:
            st.error(
                f"No API key for {settings.talent_scout_llm_provider}. "
                "Choose the heuristic engine or add the key to .env.",
                icon="🔑",
            )


# ---------------------------------------------------------------------------
# Start form
# ---------------------------------------------------------------------------


def _start_form(settings: Settings) -> None:
    st.subheader("Describe the hire")
    st.caption(
        "Write it like a message to a recruiter. Vague requests are expected: the agent will "
        "pause and ask before spending API calls."
    )
    default_text = st.session_state.get("request_text", "")
    with st.form("start_run", clear_on_submit=False):
        request_text = st.text_area(
            "Hiring request",
            value=default_text,
            height=90,
            placeholder="e.g. Hiring a Senior Data Analyst in Bengaluru, India",
        )
        with st.expander("Structured overrides (optional)", expanded=False):
            col_a, col_b = st.columns(2)
            role = col_a.text_input("Role / title")
            location = col_b.text_input("Location")
            col_c, col_d = st.columns(2)
            country = col_c.text_input("Country code", placeholder="in / us / gb")
            currency = col_d.text_input("Currency", placeholder="INR / USD / GBP")
            col_e, col_f = st.columns(2)
            seniority = col_e.text_input("Seniority", placeholder="senior / mid / entry")
            work_mode = col_f.selectbox("Work mode", ["", "onsite", "hybrid", "remote", "flexible"])
        submitted = st.form_submit_button("Start research", type="primary", width="stretch")

    if not submitted:
        with st.expander("How this works", expanded=False):
            st.markdown(
                """
1. **Intake** parses the request and decides whether it is specific enough.
2. **Clarification** pauses with `interrupt()` if the role, location or country is ambiguous.
3. **Plan** chooses title variants, filters and a date window.
4. **Retrieval** calls the jobs tool (Adzuna or fixtures), dedupes and filters relevance,
   and broadens the search up to two times if the market is thin.
5. **Analysis** fans out batches with LangGraph `Send` and merges them.
6. **Brief** is assembled by code from deterministic facts; the model only drafts prose,
   and any unsupported number is replaced with a grounded template.
                """
            )
        return

    text = (request_text or "").strip()
    if not text and not (role or location):
        st.error("Enter a hiring request or at least a role/location.")
        return

    request = parse_request_text(text) if text else HiringRequest()
    updates: dict[str, Any] = {}
    if role:
        updates["role"] = role
    if location:
        updates["location"] = location
    if country:
        updates["country_code"] = country.strip().lower()
    if currency:
        updates["currency"] = currency.strip().upper()
    if seniority:
        updates["seniority"] = seniority
    if work_mode:
        updates["work_mode"] = work_mode
    if updates:
        request = request.model_copy(update=updates)
    if not request.role.strip():
        st.error("A role is required. Add one in the request or in the structured overrides.")
        return

    raw = text or request.describe()
    _configured_status(settings)
    if settings.resolved_data_mode() == "live" and not (
        settings.adzuna_app_id and settings.adzuna_app_key
    ):
        return
    if settings.talent_scout_llm_provider != "heuristic" and not settings.api_key_for(
        settings.talent_scout_llm_provider
    ):
        return

    with st.spinner("Starting the agent..."):
        runner = ScoutRunner.create(settings)
        try:
            result = runner.start(
                request,
                raw_request=raw,
                user_id=settings.talent_scout_user_id,
                require_plan_approval=settings.talent_scout_require_plan_approval,
            )
        except Exception as exc:
            runner.close()
            st.error(f"Could not start the run: {type(exc).__name__}: {exc}")
            return
    st.session_state.runner = runner
    st.session_state.settings = settings
    st.session_state.request_text = raw
    _store_result(result)
    st.rerun()


# ---------------------------------------------------------------------------
# Pause views
# ---------------------------------------------------------------------------


def _clarify_view(runner: ScoutRunner, result: ScoutResult) -> None:
    st.subheader("A quick clarification")
    st.write(
        "The request is ambiguous in a way that would change the search. "
        "Answer below and the agent will continue from its checkpoint."
    )
    questions = result.intermediate_questions
    with st.form(f"clarify_{result.thread_id}"):
        responses: dict[str, str] = {}
        for index, question in enumerate(questions):
            _question_widget(index, question, responses)
        submitted = st.form_submit_button("Send answers", type="primary")
    if st.button("Cancel this run", type="secondary"):
        _store_result(runner.resume(result.thread_id, "__cancel__"))
        st.rerun()
    if submitted:
        missing = [
            question.question
            for question in questions
            if question.required and not (responses.get(question.id) or "").strip()
        ]
        if missing:
            st.error("Please answer: " + "; ".join(missing))
            return
        with st.spinner("Continuing..."):
            _store_result(runner.resume(result.thread_id, responses))
        st.rerun()


def _question_widget(index: int, question: ClarifyingQuestion, responses: dict[str, str]) -> None:
    label = question.question + (" *" if question.required else " (optional)")
    key = f"q_{question.id}_{index}"
    if question.options:
        choices = [*question.options, "Other (type below)"]
        selected = st.selectbox(
            label,
            choices,
            index=None,
            placeholder="Choose an option",
            help=question.why,
            key=f"{key}_select",
        )
        if selected == "Other (type below)":
            responses[question.id] = st.text_input(
                "Your answer", key=f"{key}_other", help=question.why
            )
        elif selected:
            responses[question.id] = selected
    else:
        responses[question.id] = st.text_input(label, key=f"{key}_text", help=question.why)


def _plan_view(runner: ScoutRunner, result: ScoutResult) -> None:
    plan = result.state.get("search_plan", {}) or {}
    st.subheader("Approve the search plan")
    st.write(
        "No jobs API calls have been made yet. Review the role variants, location and date "
        "window, then approve or edit the plan."
    )
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Role", plan.get("role_title", ""))
    col_b.metric("Location", plan.get("location", "") or "—")
    col_c.metric("Date window", f"{plan.get('max_days_old', '')} days")
    st.caption("Title variants: " + ", ".join(plan.get("title_variants", [])))

    with st.form(f"plan_{result.thread_id}"):
        location = st.text_input("Location", value=plan.get("location", ""))
        col_d, col_e = st.columns(2)
        max_days = col_d.slider("Date window (days)", 7, 120, int(plan.get("max_days_old", 30)), 1)
        target = col_e.number_input(
            "Target postings", 10, 500, int(plan.get("target_postings", 60)), 10
        )
        notes = st.text_area("Notes for the run record", value=plan.get("notes", ""))
        col_f, col_g = st.columns(2)
        approve = col_f.form_submit_button("Approve and search", type="primary")
        reject = col_g.form_submit_button("Reject plan")
    if st.button("Cancel this run", type="secondary"):
        _store_result(runner.resume(result.thread_id, "__cancel__"))
        st.rerun()
    if approve:
        edits = {
            "location": location,
            "max_days_old": int(max_days),
            "target_postings": int(target),
            "notes": notes,
        }
        with st.spinner("Searching..."):
            _store_result(runner.resume(result.thread_id, {"action": "approve", "plan": edits}))
        st.rerun()
    if reject:
        _store_result(runner.resume(result.thread_id, {"action": "reject"}))
        st.rerun()


# ---------------------------------------------------------------------------
# Result view
# ---------------------------------------------------------------------------


def _confidence_chip(confidence: str) -> str:
    return {
        "high": "🟢 High",
        "medium": "🟡 Medium",
        "low": "🔴 Low",
    }.get(str(confidence), str(confidence))


def _safe_url(url: str) -> str:
    candidate = (url or "").strip()
    parsed = urlparse(candidate)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return candidate
    return ""


def _job_cards(brief: MarketBrief) -> None:
    """Render the brief's source postings as rounded, clickable job cards."""
    st.markdown("### Job postings")
    sources = list(brief.sources or [])
    if not sources:
        st.caption("No source postings were returned for this brief.")
        return

    cards: list[str] = []
    for source in sources:
        title = html.escape(source.title or "Role")
        company = html.escape(source.company or "Employer")
        body = (
            '<div class="ts-job-badge">Posting</div>'
            f'<div class="ts-job-title">{title}</div>'
            f'<div class="ts-job-company">{company}</div>'
        )
        url = _safe_url(source.url)
        if url:
            cards.append(
                f'<a class="ts-job-card" href="{html.escape(url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{body}'
                '<div class="ts-job-foot"><span>View posting</span><span>↗</span></div></a>'
            )
        else:
            cards.append(
                f'<div class="ts-job-card">{body}'
                '<div class="ts-job-foot"><span>No link available</span></div></div>'
            )
    st.markdown(f'<div class="ts-job-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _brief_view(result: ScoutResult) -> None:
    brief = result.brief
    assert brief is not None
    st.subheader("Talent market brief")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Relevant postings", brief.market.relevant_postings)
    col_b.metric("Employers", brief.market.unique_employers)
    col_c.metric(
        "Median disclosed pay",
        f"{brief.market.currency} {brief.market.median_salary:,.0f}"
        if brief.market.median_salary
        else "Not disclosed",
    )
    col_d.metric("Hiring outlook", brief.hiring_outlook.value)

    st.info(
        brief.outlook_reason or "Demand-side outlook based on posting volume and mix.", icon="📈"
    )
    st.markdown("### Summary")
    with st.container(border=True):
        st.write(brief.summary)

    st.markdown("### Insights")
    for insight in brief.insights:
        with st.container(border=True):
            st.markdown(
                f"**{insight.kind.value.replace('_', ' ').title()}** · "
                f"{_confidence_chip(insight.confidence.value)} · "
                f"{insight.posting_count} postings"
            )
            st.write(insight.text)
            st.caption(insight.confidence_rationale)
            if insight.evidence_urls:
                st.markdown(
                    "Evidence: "
                    + " · ".join(
                        f"[source {i}]({url})" for i, url in enumerate(insight.evidence_urls, 1)
                    )
                )

    recommendation = brief.recommendations
    st.markdown("### Recommendation")
    with st.container(border=True):
        col_e, col_f = st.columns(2)
        col_e.write(f"**Suggested title**  \n{recommendation.suggested_title}")
        col_f.write(f"**Advertised band**  \n{recommendation.salary_band_text}")
        st.write(f"**Lead skills:** {', '.join(recommendation.lead_skills) or 'n/a'}")
        st.caption(recommendation.rationale)

    st.markdown("### Limitations")
    with st.container(border=True):
        if brief.limitations:
            for item in brief.limitations:
                st.markdown(f"- {item}")
        else:
            st.caption("None recorded.")

    _job_cards(brief)


def _downloads(result: ScoutResult) -> None:
    st.markdown("### Download")
    col_a, col_b, col_c = st.columns(3)
    if result.brief is not None:
        col_a.download_button(
            "Brief JSON",
            data=json.dumps(result.brief.model_dump(mode="json"), indent=2, ensure_ascii=False),
            file_name=f"brief-{result.brief.brief_id}.json",
            mime="application/json",
            width="stretch",
            key=f"download_brief_json_{result.thread_id}",
        )
        col_b.download_button(
            "Brief Markdown",
            data=result.markdown,
            file_name=f"brief-{result.brief.brief_id}.md",
            mime="text/markdown",
            width="stretch",
            key=f"download_brief_md_{result.thread_id}",
        )
    col_c.download_button(
        "Run record JSON",
        data=json.dumps(result.run_record, indent=2, ensure_ascii=False, default=str),
        file_name=f"run-{result.thread_id}.json",
        mime="application/json",
        width="stretch",
        key=f"download_run_json_{result.thread_id}",
    )
    with st.expander("Full transcript", expanded=False):
        st.markdown(render_transcript(result))
        st.download_button(
            "Download transcript",
            data=render_transcript(result),
            file_name=f"transcript-{result.thread_id}.md",
            mime="text/markdown",
            key=f"download_transcript_expander_{result.thread_id}",
        )


def _run_record_view(result: ScoutResult) -> None:
    record = result.run_record or {}
    counters = record.get("counters", {}) or {}
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Fetch attempts", record.get("fetch_attempts", 0))
    col_b.metric("Analysis batches", (record.get("analysis") or {}).get("batch_count", 0))
    col_c.metric("LLM calls", counters.get("llm_calls", 0))
    col_d.metric("Tool calls", counters.get("tool_calls", 0))

    attempts = record.get("fetch_history", []) or []
    if attempts:
        st.markdown("#### Retrieval attempts")
        st.dataframe(
            [
                {
                    "attempt": item.get("attempt"),
                    "level": item.get("broaden_level"),
                    "queries": len(item.get("queries", [])),
                    "tool calls": len(item.get("tool_calls", [])),
                    "returned": item.get("postings_returned"),
                    "unique": item.get("unique_after_dedupe"),
                    "relevant": item.get("relevant"),
                    "errors": len(item.get("errors", [])),
                    "broaden action": item.get("broaden_action") or "",
                }
                for item in attempts
            ],
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### Warnings")
    warnings = record.get("warnings", []) or []
    if warnings:
        for item in warnings:
            st.warning(item)
    else:
        st.caption("No warnings.")
    st.markdown("#### Assumptions")
    assumptions = record.get("assumptions", []) or []
    if assumptions:
        for item in assumptions:
            st.markdown(f"- {item}")
    else:
        st.caption("No assumptions recorded.")

    with st.expander("Raw run JSON", expanded=False):
        st.json(record)


def _save_artifacts(result: ScoutResult) -> None:
    target = Path("runs") / result.thread_id
    try:
        write_artifacts(result, target, request_text=st.session_state.get("request_text"))
    except Exception as exc:
        st.error(f"Could not write artifacts: {exc}")
        return
    st.session_state.saved_dir = str(target)
    st.success(f"Saved to {target}")


def _result_view(runner: ScoutRunner, result: ScoutResult) -> None:
    if result.status == "awaiting_clarification":
        _clarify_view(runner, result)
        return
    if result.status == "awaiting_plan_approval":
        _plan_view(runner, result)
        return

    st.caption(
        f"Thread `{result.thread_id}` · status **{result.status}** · "
        f"`{result.run_record.get('data_source', '')}` · "
        f"`{result.run_record.get('llm_provider', '')}/"
        f"{result.run_record.get('llm_model', '')}`"
    )
    if result.status == "cancelled":
        st.warning("This run was cancelled. Start a new run from the sidebar.")
        return
    if result.brief is None:
        st.error(f"The run did not produce a brief (status: {result.status}).")
        if result.state.get("error"):
            st.code(str(result.state["error"]))
        with st.expander("Run record", expanded=True):
            st.json(result.run_record)
        return

    if (result.run_record.get("mode") or "") != "live":
        st.info(
            "This brief was generated from synthetic fixture data. It is reproducible and "
            "safe to share as a demo, but it is not a live market reading.",
            icon="🧪",
        )

    tab_brief, tab_record, tab_transcript = st.tabs(["Brief", "Run record", "Transcript"])
    with tab_brief:
        _brief_view(result)
        _downloads(result)
        col_a, col_b = st.columns([1, 3])
        if col_a.button("Save artifact bundle", type="primary"):
            _save_artifacts(result)
        if st.session_state.get("saved_dir"):
            col_b.caption(f"Saved to `{st.session_state.saved_dir}`")
    with tab_record:
        _run_record_view(result)
    with tab_transcript:
        st.markdown(render_transcript(result, request_text=st.session_state.get("request_text")))
        st.download_button(
            "Download transcript",
            data=render_transcript(result, request_text=st.session_state.get("request_text")),
            file_name=f"transcript-{result.thread_id}.md",
            mime="text/markdown",
            key=f"download_transcript_tab_{result.thread_id}",
        )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Talent Market Scout",
        page_icon="🔭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    settings, _ = _sidebar_settings()
    st.title("🔭 Talent Market Scout")
    st.caption(
        "A human-in-the-loop LangGraph agent that turns a hiring request into an "
        "evidence-backed talent market brief."
    )

    result = _result()
    runner = st.session_state.get("runner")
    if result is None or runner is None:
        _start_form(settings)
        return
    _result_view(runner, result)


if __name__ == "__main__":  # pragma: no cover
    main()
