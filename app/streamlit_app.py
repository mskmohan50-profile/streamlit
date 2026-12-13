from __future__ import annotations

import contextlib
import html
import json
from pathlib import Path
from string import Template
from typing import Any, Literal
from urllib.parse import urlparse

import streamlit as st

from talent_scout.config import Settings
from talent_scout.models import ClarifyingQuestion, HiringRequest, MarketBrief, ScoutResult
from talent_scout.output import render_transcript, write_artifacts
from talent_scout.request_text import parse_request_text
from talent_scout.runner import ScoutRunner

CLEAR_SAMPLE = "Hiring a Data Analyst in Bengaluru, India"
AMBIGUOUS_SAMPLE = "We need an Engineer in Texas"
ProviderName = Literal["heuristic", "openai", "anthropic", "google"]
DataModeName = Literal["fixture", "live", "auto"]

PROVIDER_OPTIONS: dict[str, ProviderName] = {
    "heuristic (offline)": "heuristic",
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google",
}
MODEL_DEFAULTS: dict[ProviderName, str] = {
    "heuristic": "deterministic-rules-v1",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "google": "gemini-2.0-flash",
}


THEMES: dict[str, dict[str, str]] = {
    "Purple": {
        "bg": "#fdf3ee",
        "bg_2": "#f8ebe3",
        "surface": "#ffffff",
        "surface_2": "#fff8f4",
        "sidebar": "#000000",
        "sidebar_2": "#0a0a0c",
        "accent": "#a78bfa",
        "accent_dark": "#7c4dff",
        "accent_soft": "#efe6ff",
        "accent_line": "#d3bdff",
        "accent_rgb": "167, 139, 250",
        "mint": "#8fe3a7",
        "ink": "#0a0a0a",
        "muted": "#6b6b73",
        "line": "#0a0a0a",
        "glow": "rgba(167, 139, 250, 0.0)",
        "shadow_rgb": "0, 0, 0",
    },
    "Green": {
        "bg": "#f3f8f1",
        "bg_2": "#e9f2e6",
        "surface": "#ffffff",
        "surface_2": "#f8fcf6",
        "sidebar": "#000000",
        "sidebar_2": "#0a0c0a",
        "accent": "#86e3a0",
        "accent_dark": "#2f9e5a",
        "accent_soft": "#e6f9ec",
        "accent_line": "#b5eec7",
        "accent_rgb": "134, 227, 160",
        "mint": "#a78bfa",
        "ink": "#0a0a0a",
        "muted": "#66706a",
        "line": "#0a0a0a",
        "glow": "rgba(134, 227, 160, 0.0)",
        "shadow_rgb": "0, 0, 0",
    },
    "Amber": {
        "bg": "#fdf6e9",
        "bg_2": "#f8ecd4",
        "surface": "#ffffff",
        "surface_2": "#fffaf0",
        "sidebar": "#000000",
        "sidebar_2": "#0c0a07",
        "accent": "#fbbf24",
        "accent_dark": "#b45309",
        "accent_soft": "#fff3d1",
        "accent_line": "#f6d98a",
        "accent_rgb": "251, 191, 36",
        "mint": "#8fe3a7",
        "ink": "#0a0a0a",
        "muted": "#716a5c",
        "line": "#0a0a0a",
        "glow": "rgba(251, 191, 36, 0.0)",
        "shadow_rgb": "0, 0, 0",
    },
}

DEFAULT_THEME = "Purple"

HERO_HTML = """
<section class="ts-hero">
  <div class="ts-eyebrow">Human-in-the-loop market research</div>
  <h1>Talent Market Scout</h1>
  <p>
    Turn a hiring request into an evidence-backed talent market brief. The agent pauses
    for clarification and plan approval, then grounds every number in retrieved postings.
  </p>
  <span class="ts-hero-pill">● Live theme · switch palette from Configuration</span>
</section>
"""


def _inject_styles(theme: str) -> None:
    """Apply the selected live theme to every surface in the app."""
    palette = THEMES.get(theme, THEMES[DEFAULT_THEME])
    css = Template(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --ts-bg: $bg;
  --ts-bg-2: $bg_2;
  --ts-surface: $surface;
  --ts-surface-2: $surface_2;
  --ts-sidebar: $sidebar;
  --ts-sidebar-2: $sidebar_2;
  --ts-accent: $accent;
  --ts-accent-dark: $accent_dark;
  --ts-accent-soft: $accent_soft;
  --ts-accent-line: $accent_line;
  --ts-accent-rgb: $accent_rgb;
  --ts-mint: $mint;
  --ts-ink: $ink;
  --ts-muted: $muted;
  --ts-line: $line;
  --ts-glow: $glow;
  --ts-shadow-rgb: $shadow_rgb;
  --ts-border: 1.5px solid $ink;
}

html, body, .stApp,
.stApp button, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"] {
  font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
}
html, body, .stApp {
  background-color: var(--ts-bg);
  color: var(--ts-ink);
}
.stApp {
  background-image:
    radial-gradient(900px 480px at 100% -10%, rgba(var(--ts-accent-rgb), 0.40), transparent 65%),
    radial-gradient(800px 420px at -5% -8%, rgba(253, 224, 71, 0.36), transparent 62%),
    radial-gradient(rgba(10, 10, 10, 0.11) 1px, transparent 1.3px);
  background-size: auto, auto, 22px 22px;
  background-attachment: fixed;
}

/* Main-area text always readable, even in OS dark mode */
.block-container,
.block-container p,
.block-container li,
.block-container label,
.block-container [data-testid="stMarkdownContainer"],
.block-container [data-testid="stWidgetLabel"] {
  color: var(--ts-ink);
}
.block-container [data-testid="stCaptionContainer"],
.block-container small { color: var(--ts-muted) !important; }
.block-container input,
.block-container textarea,
.block-container [data-baseweb="select"] > div {
  background: var(--ts-surface) !important;
  color: var(--ts-ink) !important;
  border: var(--ts-border) !important;
  border-radius: 0 !important;
}
.block-container input:focus,
.block-container textarea:focus,
.block-container [data-baseweb="select"] > div:focus-within {
  box-shadow: 3px 3px 0 var(--ts-accent) !important;
}

/* Top bar: flat with a black rule, like the reference */
[data-testid="stHeader"] {
  background: color-mix(in srgb, var(--ts-bg) 82%, transparent);
  backdrop-filter: blur(10px);
  border-bottom: var(--ts-border);
}
.block-container {
  max-width: 1240px;
  padding-top: 4.5rem;
  padding-bottom: 4rem;
}

/* ---------- Sidebar: light themed panel ---------- */
section[data-testid="stSidebar"] {
  background-color: var(--ts-accent-soft);
  background-image:
    radial-gradient(440px 340px at 0% 100%, rgba(var(--ts-accent-rgb), 0.50), transparent 70%),
    radial-gradient(rgba(10, 10, 10, 0.10) 1px, transparent 1.3px);
  background-size: auto, 20px 20px;
  border-right: var(--ts-border);
}
section[data-testid="stSidebar"] > div { background: transparent !important; }
section[data-testid="stSidebar"] * { color: var(--ts-ink); }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] strong { color: var(--ts-ink); }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] small { color: var(--ts-muted) !important; }
section[data-testid="stSidebar"] label { color: var(--ts-ink) !important; font-weight: 700; }
section[data-testid="stSidebar"] hr { border-color: rgba(10, 10, 10, 0.22); }
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background-color: #ffffff !important;
  border: var(--ts-border) !important;
  border-radius: 0 !important;
  min-height: 2.4rem;
}
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] [data-baseweb="select"] * { color: var(--ts-ink) !important; }
section[data-testid="stSidebar"] input::placeholder,
section[data-testid="stSidebar"] textarea::placeholder { color: #8a8a93 !important; }
section[data-testid="stSidebar"] input:focus,
section[data-testid="stSidebar"] textarea:focus,
section[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
  box-shadow: 3px 3px 0 var(--ts-ink) !important;
}
section[data-testid="stSidebar"] [data-testid="stCheckbox"] svg { color: var(--ts-accent-dark) !important; }
section[data-testid="stSidebar"] [data-baseweb="radio"] div[aria-checked="true"] {
  border-color: var(--ts-ink) !important;
  background-color: var(--ts-accent) !important;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] details {
  background: rgba(255, 255, 255, 0.6);
  border: var(--ts-border);
  border-radius: 0;
}
section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  border-radius: 0;
  border: var(--ts-border);
  background: #ffffff;
  font-weight: 700;
  min-height: 2.35rem;
}
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] .stButton > button * { color: var(--ts-ink) !important; }
section[data-testid="stSidebar"] .stButton > button:hover {
  background: #ffffff;
  transform: translate(-2px, -2px);
  box-shadow: 3px 3px 0 var(--ts-ink);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: var(--ts-accent);
}

/* Dropdown arrow: an opaque tile laid over the right edge of every select box.
   It hides whatever Streamlit draws there and shows a themed chevron. */
section[data-testid="stSidebar"] [data-baseweb="select"],
.block-container [data-baseweb="select"] { position: relative; }
section[data-testid="stSidebar"] [data-baseweb="select"] svg,
.block-container [data-baseweb="select"] svg { display: none !important; }
section[data-testid="stSidebar"] [data-baseweb="select"]::after,
.block-container [data-baseweb="select"]::after {
  content: "";
  position: absolute;
  top: 1.5px;
  right: 1.5px;
  bottom: 1.5px;
  width: 38px;
  background-color: #ffffff;
  border-left: var(--ts-border);
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%23$arrow' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: center;
  background-size: 18px 18px;
  pointer-events: none;
  z-index: 5;
}

/* Sidebar toggle always clearly visible */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
  background: var(--ts-accent) !important;
  border: var(--ts-border) !important;
  border-radius: 0 !important;
}
[data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"] *,
[data-testid="stSidebarCollapseButton"] * {
  color: var(--ts-ink) !important;
  fill: var(--ts-ink) !important;
}

/* Sidebar brand and grouped control labels */
.ts-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 0.3rem 0 0.9rem;
}
.ts-brand-mark {
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  background: var(--ts-accent);
  border: var(--ts-border);
  color: var(--ts-ink) !important;
  font-size: 1.15rem;
  font-weight: 800;
}
.ts-brand-name {
  color: var(--ts-ink) !important;
  font-weight: 800;
  font-size: 1.15rem;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.ts-brand-sub {
  color: #55555f !important;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}
.ts-side-label {
  color: #3d3d46 !important;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  margin: 1.1rem 0 0.3rem;
}

/* ---------- Hero ---------- */
.ts-hero { padding: 1rem 0 0.6rem; }
.ts-eyebrow {
  display: inline-block;
  background: var(--ts-ink);
  color: #ffffff !important;
  padding: 5px 12px;
  font-size: 0.74rem;
  font-weight: 800;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.ts-hero h1 {
  color: var(--ts-ink);
  font-size: clamp(2.2rem, 4vw, 3.2rem);
  font-weight: 800;
  line-height: 1.02;
  letter-spacing: -0.04em;
  margin: 0.3rem 0 0.5rem;
}
.ts-hero p {
  max-width: 760px;
  color: var(--ts-muted);
  font-size: 1rem;
  line-height: 1.6;
  margin: 0;
}
.ts-hero .ts-hero-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-top: 0.9rem;
  padding: 4px 12px;
  border: var(--ts-border);
  background: var(--ts-accent);
  color: var(--ts-ink) !important;
  font-size: 0.72rem;
  font-weight: 700;
}

/* Live configuration chips */
.ts-config { display: flex; flex-wrap: wrap; gap: 8px; margin: 0.3rem 0 1.2rem; }
.ts-chip {
  padding: 4px 12px;
  background: var(--ts-surface);
  border: var(--ts-border);
  color: var(--ts-muted) !important;
  font-size: 0.76rem;
  font-weight: 600;
}
.ts-chip b { color: var(--ts-ink); font-weight: 800; margin-left: 4px; }

/* ---------- Buttons ---------- */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  background: var(--ts-accent);
  border: var(--ts-border);
  border-radius: 0;
  font-weight: 700;
  min-height: 2.6rem;
  padding: 0.5rem 1.2rem;
  box-shadow: none;
}
.stButton > button[kind="primary"],
.stButton > button[kind="primary"] *,
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
button[data-testid="stBaseButton-primary"] { color: var(--ts-ink) !important; }
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
  background: var(--ts-accent);
  border: var(--ts-border);
  box-shadow: 4px 4px 0 var(--ts-ink);
  transform: translate(-2px, -2px);
}

.stButton > button[kind="secondary"],
.stFormSubmitButton > button[kind="secondary"],
.stDownloadButton > button {
  background: var(--ts-surface);
  border: var(--ts-border);
  border-radius: 0;
  font-weight: 700;
  min-height: 2.5rem;
}
.stButton > button[kind="secondary"],
.stButton > button[kind="secondary"] *,
.stFormSubmitButton > button[kind="secondary"] *,
.stDownloadButton > button,
.stDownloadButton > button * { color: var(--ts-ink) !important; }
.stButton > button[kind="secondary"]:hover,
.stFormSubmitButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
  border: var(--ts-border);
  box-shadow: 4px 4px 0 var(--ts-ink);
  transform: translate(-2px, -2px);
}

/* ---------- Cards, forms, expanders ---------- */
.block-container div[data-testid="stVerticalBlockBorderWrapper"],
.block-container div[data-testid="stForm"],
.block-container div[data-testid="stExpander"] details {
  background: var(--ts-surface);
  border: var(--ts-border) !important;
  border-radius: 0 !important;
  box-shadow: none;
}
.block-container div[data-testid="stVerticalBlockBorderWrapper"] {
  padding: 1.05rem 1.2rem !important;
}
.block-container div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: 4px 4px 0 var(--ts-ink);
}

/* Metric tiles */
div[data-testid="stMetric"] {
  background: var(--ts-surface);
  border: var(--ts-border);
  border-radius: 0;
  padding: 1rem 1.1rem;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] { color: var(--ts-muted); font-weight: 600; }
div[data-testid="stMetricValue"] { color: var(--ts-ink); font-weight: 800; }

/* ---------- Tabs: black active pill like "All Tasks" ---------- */
div[data-baseweb="tab-list"] {
  gap: 8px;
  width: fit-content;
  padding: 0;
  background: transparent;
  border: none;
  border-radius: 0;
}
button[data-baseweb="tab"] {
  height: auto;
  padding: 0.5rem 1.1rem;
  border-radius: 0;
  font-weight: 700;
  background: transparent;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: #000000;
  box-shadow: none;
}
button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] * { color: #ffffff !important; }
button[data-baseweb="tab"][aria-selected="false"] * { color: var(--ts-ink) !important; }
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] { display: none !important; }

/* ---------- Job posting cards ---------- */
.ts-job-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
  gap: 16px;
  margin: 0.5rem 0 1.5rem;
}
a.ts-job-card, div.ts-job-card {
  display: flex;
  flex-direction: column;
  min-height: 132px;
  background: var(--ts-surface);
  border: var(--ts-border);
  border-radius: 0;
  padding: 16px 16px 14px;
  text-decoration: none !important;
  transition: transform 0.12s ease, box-shadow 0.12s ease;
}
a.ts-job-card:hover {
  transform: translate(-2px, -2px);
  box-shadow: 4px 4px 0 var(--ts-ink);
}
.ts-job-title {
  color: var(--ts-ink) !important;
  font-weight: 800;
  font-size: 1rem;
  line-height: 1.3;
}
.ts-job-company { color: var(--ts-muted) !important; font-size: 0.86rem; margin-top: 5px; }
.ts-job-foot {
  margin-top: auto;
  padding-top: 14px;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  color: var(--ts-ink) !important;
  font-size: 0.78rem;
  font-weight: 800;
}
.ts-job-badge {
  align-self: flex-start;
  color: var(--ts-ink) !important;
  background: var(--ts-accent);
  border: var(--ts-border);
  padding: 2px 8px;
  margin-bottom: 8px;
  font-size: 0.68rem;
  font-weight: 800;
}

/* ---------- Alerts, headings, data ---------- */
div[data-testid="stAlert"] {
  border: var(--ts-border);
  border-radius: 0;
}
.block-container h1,
.block-container h2,
.block-container h3,
.block-container h4 { color: var(--ts-ink); font-weight: 800; letter-spacing: -0.02em; }
.block-container h3 { display: flex; align-items: center; gap: 0.55rem; }
.block-container h3::before {
  content: "";
  display: inline-block;
  width: 10px;
  height: 10px;
  background: var(--ts-accent);
  border: 1.5px solid var(--ts-ink);
  flex: 0 0 auto;
}
div[data-testid="stDataFrame"] {
  border: var(--ts-border);
  border-radius: 0;
  overflow: hidden;
}
</style>
"""
    ).substitute({**palette, "arrow": palette["accent_dark"].lstrip("#")})
    st.markdown(css, unsafe_allow_html=True)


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


def _sidebar_settings() -> tuple[Settings, bool, str]:
    st.sidebar.markdown(
        """
<div class="ts-brand">
  <div class="ts-brand-mark">◎</div>
  <div>
    <div class="ts-brand-name">Scout Console</div>
    <div class="ts-brand-sub">Configuration</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # `key` owns the state, so no `index` is passed (avoids Streamlit's
    # "widget created with default value but also set via Session State" warning).
    st.session_state.setdefault("theme", DEFAULT_THEME)
    if st.session_state["theme"] not in THEMES:
        st.session_state["theme"] = DEFAULT_THEME
    theme = st.sidebar.selectbox(
        "Appearance",
        list(THEMES),
        key="theme",
        help="Switches the whole palette live on the next rerun.",
    )

    st.sidebar.markdown('<div class="ts-side-label">Reasoning</div>', unsafe_allow_html=True)
    provider_label = st.sidebar.selectbox(
        "Engine",
        list(PROVIDER_OPTIONS),
        index=0,
        help=(
            "Heuristic is fully offline and deterministic. The other providers call a "
            "real model with structured output, using the same Pydantic contracts."
        ),
    )
    provider = PROVIDER_OPTIONS[provider_label]
    default_model = MODEL_DEFAULTS[provider]
    model = st.sidebar.text_input(
        "Model",
        value=default_model,
        disabled=provider == "heuristic",
        key=f"model_{provider}",
    )

    st.sidebar.markdown('<div class="ts-side-label">Market data</div>', unsafe_allow_html=True)
    data_label = st.sidebar.radio(
        "Source",
        ["fixture (synthetic)", "live (Adzuna)", "auto"],
        index=0,
        help="Fixture data is bundled and reproducible. Live calls the Adzuna API.",
    )
    data_modes: dict[str, DataModeName] = {
        "fixture (synthetic)": "fixture",
        "live (Adzuna)": "live",
        "auto": "auto",
    }
    data_mode = data_modes[data_label]

    plan_approval = st.sidebar.checkbox(
        "Pause for plan approval",
        value=False,
        help="Adds a second human-in-the-loop pause before any jobs API calls are made.",
    )

    with st.sidebar.expander("Advanced controls", expanded=False):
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
    st.sidebar.markdown('<div class="ts-side-label">Quick starts</div>', unsafe_allow_html=True)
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
        "Settings apply live. Collapse this panel for a wider canvas; "
        "the active configuration stays visible above the brief."
    )
    return settings, plan_approval, theme


def _config_summary(settings: Settings, theme: str) -> None:
    """Always-visible, live summary of the sidebar configuration."""
    provider = settings.talent_scout_llm_provider
    items = [
        ("Theme", theme),
        ("Engine", provider),
        ("Model", "rules" if provider == "heuristic" else settings.talent_scout_llm_model),
        ("Data", settings.resolved_data_mode()),
        ("Plan approval", "on" if settings.talent_scout_require_plan_approval else "off"),
        ("Profile", settings.talent_scout_user_id),
    ]
    chips = "".join(
        f'<span class="ts-chip">{html.escape(label)} <b>{html.escape(str(value))}</b></span>'
        for label, value in items
    )
    st.markdown(f'<div class="ts-config">{chips}</div>', unsafe_allow_html=True)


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


def _run_data_mode(result: ScoutResult) -> str:
    """Best-effort data mode of the finished run (record first, then the run's settings)."""
    record = result.run_record or {}
    mode = record.get("mode") or record.get("data_mode") or ""
    if mode:
        return str(mode)
    run_settings = st.session_state.get("settings")
    if run_settings is not None:
        return run_settings.resolved_data_mode()
    return ""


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

    if _run_data_mode(result) != "live":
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
    settings, _, theme = _sidebar_settings()
    _inject_styles(theme)
    st.markdown(HERO_HTML, unsafe_allow_html=True)

    result = _result()
    runner = st.session_state.get("runner")
    if result is None or runner is None:
        _start_form(settings)
        return
    _result_view(runner, result)


if __name__ == "__main__":  # pragma: no cover
    main()