# One-page write-up

## Problem

A recruiter says "we need an engineer in Texas" and expects a market brief. That request is
ambiguous, the jobs API is noisy and rate-limited, pay is often undisclosed, and an LLM left
to summarise raw postings will invent numbers. The agent must ask the right questions, search
within a budget, and produce a brief whose every figure can be traced back to postings.

## Approach

I built a LangGraph `StateGraph` with a typed, JSON-safe state. The flow is
`intake → (clarify) → plan → (approve) → fetch → (broaden → fetch) → Send batch analysis →
merge → write_brief`. Two `interrupt()` pauses (clarification, optional plan approval) use a
checkpointer, so a run can be resumed with `Command(resume=...)` from the CLI or across
Streamlit reruns. Routing conditions decide whether to clarify, broaden a thin result,
approve a plan, or stop after three attempts / two broaden retries.

Adzuna is exposed as a LangChain `@tool` (`search_jobs`) bound to the model. The model sees
only compact result summaries; the collector keeps the full postings. A bounded tool loop
runs planned calls in parallel and tops up coverage deterministically if the model stops
early. The jobs client adds retry/backoff, a disk cache with stale-on-failure fallback and a
circuit breaker. Provider output is parsed with Pydantic via a wrapper that retries with the
validation error and optionally switches to a fallback model.

The central design decision: **deterministic code owns every number**. Python deduplicates,
filters for relevance, annualises salaries, merges skill aliases, computes employer
concentration, assigns confidence tags and derives the hiring outlook. The LLM drafts prose
only. During brief assembly, any draft sentence containing a number not derivable from the
facts is replaced with a template. Evidence URLs are attached by code. The outlook is stated
as a demand-side proxy; supply is explicitly not observed.

## Verification

A clear request and an ambiguous request are checked in as complete runs under `samples/`,
each with request, questions/answers, brief JSON/Markdown, run record and transcript. The
ambiguous run demonstrates the interrupt, scripted answers, a metro search that is too thin,
and a broaden retry to the state level. 139 offline tests cover parsing/geography, salary
normalisation/outliers, skill merging, dedupe/relevance, confidence/outlook, the Adzuna
client (mock transport, retries, cache, circuit breaker), the tool contract and both loops,
structured-output retry/fallback, all graph branches (batching >200 postings, cap, plan
approval/rejection, cancellation, memory, failure guard), grounding and the CLI/artifacts.
`ruff check` and `ruff format --check` are clean, and `mypy src/talent_scout` passes
without ignores beyond the single LangGraph `Send` node signature.

## Limitations and next steps

Fixture results are synthetic; live quality depends on Adzuna coverage and explicit salary
fields. Skill extraction can miss novel phrasing, salary disclosure is self-selected, and
postings measure activity rather than candidate supply. Next: a persistent checkpointer
(Postgres) for resumes across processes, an evaluation set with human-rated briefs, richer
location/salary normalisation per country, and a cost/latency dashboard.
