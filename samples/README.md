# Sample runs

Two complete, reproducible runs are checked in here. Both were produced **offline** with
`--fixture --heuristic`: synthetic job postings from the bundled fixture provider and the
deterministic rule-based backend. No API keys, no network calls.

> **These are synthetic demo data.** The numbers are stable and useful for reviewing the
> agent's behaviour, but they are not a real labour-market reading. Every generated brief
> carries a prominent "Synthetic demo data" callout for the same reason.

## 01 — Clear request: Data Analyst in Bengaluru, India

- Input: `input.txt`
- No clarification was needed, so `questions.json` records zero clarification rounds.
- One fetch attempt; 78 unique postings retrieved, 52 relevant, 2 analysis batches.
- Hiring outlook: **Hard to fill** (senior-heavy, contested sample).

## 02 — Ambiguous request: Engineer in Texas

- Input: `input.txt`; scripted human answers in `answers.json`.
- The agent paused with three questions (role scope, location scope, seniority) before
  spending any tool calls. `questions.json` records the full question/answer transcript.
- Answers narrowed the search to **Software engineer** in the **Austin metro**.
- Austin was thin, so the agent broadened (max two retries) to **Texas** and re-fetched.
  `run.json` → `fetch_history` shows both attempts and the broaden action.
- The final brief's summary describes the *searched* area (Texas) while the title keeps
  the requested area (Austin, TX); `brief.request.searched_location` records the distinction.
- Hiring outlook: **Competitive**.

## Files in each run directory

| File | What it proves |
| --- | --- |
| `input.txt` | The free-text request as given. |
| `answers.json` (run 02) | The exact human answers used to resume the interrupted graph. |
| `request.json` | The structured `HiringRequest` that was executed. |
| `questions.json` | HITL record: asked answers, pending questions and clarification rounds. |
| `brief.json` | The typed, evidence-backed `MarketBrief` (API contract). |
| `brief.md` | The human-facing one-page brief rendered from that JSON. |
| `run.json` | Full observability: attempts, tool calls, batches, assumptions, timings, config. |
| `transcript.md` | A readable end-to-end trace of intake → HITL → plan → retrieval → output. |

## Reproduce

```bash
# 01
talent-scout run --fixture --heuristic --quiet \
  --out samples/01-clear-data-analyst \
  "Hiring a Data Analyst in Bengaluru, India"

# 02
talent-scout run --fixture --heuristic --quiet \
  --answers-file samples/02-ambiguous-engineer-texas/answers.json \
  --out samples/02-ambiguous-engineer-texas \
  "I need an Engineer in Texas."
```

Timestamps and brief IDs will differ on re-run; counts and prose are deterministic.

On Windows, prefer `--answers-file` over inline `--answers` JSON: PowerShell's native argument
quoting strips the quotes inside a JSON object.
