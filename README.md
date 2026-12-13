# Talent Market Scout

A human-in-the-loop LangGraph agent that turns a hiring request into an **evidence-backed
talent market brief**: what the postings actually say about demand, pay, skills and hiring
patterns — with confidence tags, posting counts, source links and a full run record.

It works with live [Adzuna](https://developer.adzuna.com/) data and a real LLM, but ships
with an **offline deterministic mode** so the whole flow (including the clarification
interrupt) can be reviewed, tested and demoed with no keys and no network.

---

## Quickstart (offline, no keys)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: . .venv/bin/activate
pip install -e ".[ui,dev]"

# 1. A clear request: straight through to a brief
talent-scout run --fixture --heuristic \
  "Hiring a Data Analyst in Bengaluru, India"

# 2. An ambiguous request: pauses for answers, then broadens a thin search
talent-scout run --fixture --heuristic \
  --answers-file samples/02-ambiguous-engineer-texas/answers.json \
  "I need an Engineer in Texas."

# 3. Explore in the browser
streamlit run streamlit_app.py
```

Both sample runs are checked in under [`samples/`](samples/README.md), including the exact
questions asked, the brief JSON/Markdown and a full run transcript. Fixture data is
synthetic and is labelled as such in every generated brief.

> On Windows, prefer `--answers-file` over inline `--answers` JSON: PowerShell's native
> argument handling strips the quotes inside an inline JSON object.

---

## Live mode

1. Copy `.env.example` → `.env` and fill in:
   - `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` (free key from the Adzuna developer portal)
   - one of `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`
   - optionally `TALENT_SCOUT_LLM_PROVIDER` / `TALENT_SCOUT_LLM_MODEL`, and a
     fallback model for malformed structured output.
2. Run:

```bash
talent-scout run "Senior Data Analyst in London" --out runs/london-analyst
talent-scout providers        # check what is configured
```

`TALENT_SCOUT_DATA_MODE=auto` (the default) uses live Adzuna when credentials exist and
falls back to fixtures otherwise. Use `--live` or `--fixture` to force a mode. Secrets are
read from the environment/`.env` only; `.env` is git-ignored and `.env.example` contains
no real values.

---

## What makes this more than a prompt chain

| Concern | How it is handled |
| --- | --- |
| Vague request | Typed intake assessment asks up to three focused questions; the graph **interrupts** and waits. Answers can be edited in the UI or supplied with `--answers`/`--auto`. |
| Human approval before spending calls | Optional second pause shows the search plan for approve / edit / reject. |
| Thin data | If a fetch round is below the relevance threshold, the agent broadens the date window and geography — at most **two** retries. |
| Too many postings | Retrieval is bounded by a tool-call budget; analysis fans out over batches (`Send`) and merges deterministic facts. A hard cap (`--max-postings`) keeps cost predictable. |
| Hallucinated numbers | The LLM never owns a number. Python computes counts, salary stats, skills, confidence and the outlook; any prose containing an unsupported number is replaced with a deterministic template. |
| Provider/API failure | Structured-output retries + optional fallback model; Adzuna retries with backoff, a disk cache with stale fallback and a circuit breaker. LLM failures degrade to rule-based behaviour. No stack traces leak into the UI. |
| Auditability | `brief.json` is the API contract; `brief.md` the human view; `run.json` records attempts, tool calls, batches, timings and config; `transcript.md` tells the story. |

The hiring outlook is explicitly a **demand-side proxy** (volume, employer breadth,
seniority mix and concentration). Candidate supply is not observed and the brief says so.

---

## Interfaces

### CLI

```bash
talent-scout run --help
talent-scout run --fixture --heuristic --json "Data Analyst in Bengaluru"
talent-scout run --plan-approval --approve-plan "Data Analyst in Bengaluru"
talent-scout run --fixture --heuristic --auto --out runs/auto "Engineer in Texas"
talent-scout providers
```

Useful flags: `--role`, `--location`, `--country`, `--currency`, `--seniority`,
`--work-mode`, `--details`, `--answers`, `--answers-file`, `--auto`, `--yes`,
`--plan-approval`, `--approve-plan`, `--thread-id`, `--user-id`, `--out`, `--json`,
`--quiet`, `--max-postings`, `--batch-size`, `--max-fetch-attempts`.

Interactive runs prompt for clarification and plan approval; scripted runs use
`--answers-file` / `--auto`. Cancelling anywhere writes no brief.

### Streamlit UI

```bash
pip install -e ".[ui]"
streamlit run streamlit_app.py
```

The UI keeps the runner in `st.session_state`, so an `interrupt()` pause survives reruns.
It offers clarification forms, plan approve/edit/reject, brief tabs, downloads, artifact
saving, transcript and run record. Requires no keys in fixture/heuristic mode.

---

## Project layout

```
src/talent_scout/
  graph.py                 compiled StateGraph, routing, interrupts, Send fan-out
  runner.py                checkpointer/thread-aware API used by CLI, UI, tests
  models.py                Pydantic schemas + JSON-safe LangGraph state
  tools.py                 @tool search_jobs + bounded tool-calling loops
  jobs.py                  Adzuna client: retries, cache, stale fallback, breaker
  cache.py                 small atomic disk cache
  analysis/                salary, skills, metrics (the numeric source of truth)
  providers/               heuristic + LLM backends, structured-output wrapper
  heuristics.py            deterministic intake, planning, clarification, drafts
  brief.py                 numeric grounding and final MarketBrief assembly
  render.py / output.py    Markdown rendering + six-file artifact bundles
  config.py                environment-driven Settings
  cli.py / request_text.py CLI and free-text request parsing
app/streamlit_app.py       browser UI (also reachable via root streamlit_app.py)
tests/                     139 offline tests
samples/                   two complete runs + reproduction commands
docs/                      write-up, architecture, demo script
```

---

## Quality checks

```bash
pytest
ruff check src app tests streamlit_app.py
ruff format --check src app tests streamlit_app.py
mypy src/talent_scout
```

The suite is fully offline: the heuristic backend and fixture jobs client replace the LLM
and Adzuna, while `httpx.MockTransport` and fake models exercise the real client/tool/
structured-output code paths. No test needs a key.

---

## Documentation

- [One-page write-up](docs/WRITEUP.md)
- [Architecture](docs/ARCHITECTURE.md)
- [2–3 minute demo walkthrough](docs/DEMO_SCRIPT.md)
- [Sample runs](samples/README.md)

## Limitations

Fixture numbers are synthetic; live results depend on Adzuna coverage and OCR-free salary
fields. Pay disclosure is often partial, skills extraction is lexicon-plus-LLM and may miss
unusual phrasing, and posting volume measures hiring activity — not candidate supply or
offer acceptance. Treat the brief as decision support, not a market census.

[MIT licensed](LICENSE).
