# Demo script — 2–3 minutes

A tight walkthrough you can run live, offline, with no keys. Total target: **2:30**.
Every command below is deterministic, so the numbers in the "expected" lines will match.

## Pre-flight (before the clock starts)

```bash
# from the repo root
python -m venv .venv                 # once
.venv\Scripts\activate               # Windows; macOS/Linux: . .venv/bin/activate
pip install -e ".[ui,dev]"           # once
pytest -q                            # optional: 139 offline tests
```

Open two terminals in the repo:

- **Terminal A** — for the CLI runs.
- **Terminal B** — `streamlit run streamlit_app.py` (have the browser tab ready, but do not
  start the run yet).

Have `samples/01-clear-data-analyst/brief.md` open in an editor as a fallback if the live
demo misbehaves. Nothing below needs network or a `.env`.

---

## 0:00 — 0:20 · The problem and the shape of the agent

> "A recruiter says *'I need an engineer in Texas'* and wants a market brief. The request is
> ambiguous, job data is noisy and rate-limited, pay is often hidden, and an LLM left alone
> will invent numbers. This is a LangGraph agent that asks before it spends, searches with a
> budget, and produces a brief where every number is computed by code."

Show the graph in `README.md` or `docs/ARCHITECTURE.md` (the Mermaid flowchart):

> "Intake → clarify → plan → fetch → broaden → fan-out analysis → merge → write. The two
> human pauses use `interrupt()` with a checkpointer, so the run resumes exactly where it
> stopped."

---

## 0:20 — 1:05 · Clear request: straight to a brief

Run in **Terminal A**:

```bash
talent-scout run --fixture --heuristic \
  --out runs/demo-clear \
  "Hiring a Data Analyst in Bengaluru, India"
```

Expected tail:

```
Thread: scout-… · status=completed
Artifacts written to …\runs\demo-clear
Brief ID: … · Hard to fill
```

Talk while it runs (it takes about a second):

> "No clarification needed, so it plans, calls the Adzuna-shaped tool, and fans the postings
> out into batches. Fixture mode is synthetic but runs the real graph, tool and analysis
> code."

Open `runs/demo-clear/brief.md` and point at:

- **Hiring outlook: Hard to fill** — one line, with a reason.
- **Summary** — 52 relevant postings, 32 employers, 58% pay disclosure.
- **Confidence tags + posting counts** on every insight, with **evidence links**.
- **Run notes** — attempts, queries, duplicates removed, tool calls, duration.

> "The LLM did not write these numbers. Python deduplicated 246 raw postings, filtered to 52
> relevant, annualised salaries, merged skill aliases and assigned confidence. The model only
> drafts prose that is checked against those facts."

---

## 1:05 — 2:05 · Ambiguous request: interrupt, answer, broaden

Run in **Terminal A**:

```bash
talent-scout run --fixture --heuristic \
  --answers-file samples/02-ambiguous-engineer-texas/answers.json \
  --out runs/demo-ambiguous \
  "I need an Engineer in Texas."
```

Expected key lines:

```
Thread: scout-… · status=awaiting_clarification
Answers: {'role_scope': 'Software engineer', 'location_scope': 'Austin metro', 'seniority_scope': 'Any level'}
status=completed
Brief ID: … · Competitive
```

> "The graph paused **before any tool call** and asked three questions: which kind of
> engineer, which metro, and what seniority. In the UI these are a form; here the answers are
> scripted. Resuming uses `Command(resume=...)` against the checkpoint."

Open `runs/demo-ambiguous/run.json` (or `questions.json`) and show:

- `questions.json` → the three asked questions and the human answers.
- `run.json` → `fetch_attempts: 2`; the first attempt searched **Austin, TX**, came back
  thin (3 relevant postings from 18, 7 unique), so the agent **broadened to Texas** and
  searched again (57 relevant from 246 raw).

> "Austin was intentionally thin. The route broadened the geography once, capped at two
> broaden retries, then produced the brief. The title keeps the requested area, Austin; the
> summary describes what was actually searched, Texas — and the brief says so."

Then show the final `brief.md` headline:

> "**Competitive**, from 57 relevant postings across 28 employers."

---

## 2:05 — 2:45 · Streamlit: the same graph, human in the loop

In **Terminal B** (already running `streamlit run streamlit_app.py`), in the browser:

1. Sidebar: reasoning engine **heuristic (offline)**, jobs data **fixture (synthetic)**.
2. Paste **"We need an Engineer in Texas"** and click **Start**.
3. The page shows the **clarification form** (role / location / seniority). Fill
   *Software engineer*, *Austin metro*, *Any level* and submit.
4. Show the **brief tabs**, confidence tags and evidence, then the **transcript** and **run
   record**. Use **Download** or **Save artifacts** if asked.

> "The runner lives in `st.session_state`, so the interrupt survives Streamlit reruns. The UI
> never re-runs intake or re-spends tool calls."

---

## 2:45 — 3:00 · Close

> "Same graph for live data: swap fixture for Adzuna and heuristic for OpenAI, Anthropic or
> Google. The client retries rate limits and serves stale cache; malformed structured output
> retries and can fall back to a second model; any failed node ends in a readable `failed`
> state instead of a stack trace. The brief JSON is the API contract; the run record makes it
> auditable. Tests: 139, fully offline."

---

## If something goes wrong

| Symptom | Recovery |
| --- | --- |
| `talent-scout` not found | Use `.venv\Scripts\python.exe -m talent_scout.cli run …` |
| PowerShell mangles inline JSON | Use `--answers-file` (as above), never inline `--answers` on Windows |
| Streamlit not installed | `pip install -e ".[ui]"` |
| Live run has no data | Keep `--fixture`; live needs `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` |
| LLM call fails during demo | Switch the provider to **heuristic (offline)**; every LLM step has a deterministic fallback |
| Need a guaranteed artifact | Open `samples/02-ambiguous-engineer-texas/brief.md` — identical flow, checked in |

## Optional 20-second bonus (if time allows)

Show the >200-posting path as a focused test:

```bash
pytest -q tests/test_graph_flows.py -k more_than_200
```

> "340 fixture postings across three retrieval rounds, fanned out with `Send` into six
> parallel batches, then merged. One bad batch becomes a warning; it cannot kill the run.
> The cap is exercised too: `--max-postings` trims the newest, strongest-relevance postings
> first and reports `analysis_capped`."
