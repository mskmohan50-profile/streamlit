# Architecture

## Graph

```mermaid
flowchart TD
    START([START]) --> intake[intake]
    intake -->|required questions| clarify[clarify · interrupt]
    intake -->|clear| plan[plan]
    clarify -->|answers| plan
    clarify -->|cancel| END([END])
    plan -->|approval required| approve[approve_plan · interrupt]
    plan -->|no approval| fetch[fetch]
    approve -->|approve / edit| fetch
    approve -->|reject| END
    fetch -->|thin & can broaden| broaden[broaden]
    broaden --> fetch
    fetch -->|enough or retries left 0| dispatch[dispatch]
    dispatch -->|Send per batch| analyze[analyze_batch · N]
    analyze --> merge[merge_analysis]
    merge --> write[write_brief]
    write --> END
```

Key properties:

- **Interrupts.** `clarify` and `approve_plan` call `interrupt(payload)`. The graph is compiled
  with a checkpointer, so `runner.resume(thread_id, value)` continues exactly where it
  paused. The Streamlit app keeps the `ScoutRunner` in `st.session_state` so a rerun does not
  lose the pause.
- **Broaden cap.** `route_fetch` broadens only while `attempts < TALENT_SCOUT_MAX_FETCH_ATTEMPTS`
  (default 3) and `broaden_level < MAX_BROADEN_LEVEL` (2), so thin data cannot loop forever.
- **Batch fan-out.** `dispatch` selects relevant postings (newest first, strongest relevance)
  up to `TALENT_SCOUT_MAX_POSTINGS` and emits one `Send("analyze_batch", …)` per
  `TALENT_SCOUT_BATCH_SIZE` slice. `analysis_batches`, `warnings`, `assumptions` and
  `tool_calls` use reducers; `timings` and `counters` merge.
- **Failure guard.** Every node except `analyze_batch` is wrapped by `guard()`. Unexpected
  exceptions become a terminal `failed` state with a readable `error`; `GraphInterrupt` is
  re-raised so pauses still checkpoint. A single bad batch is caught inside `analyze_batch`
  and reported as a warning instead of killing the run.

## State

`ScoutState` is a `TypedDict`. Payloads stay JSON-safe dicts so checkpointers can serialise
them; each boundary parses into Pydantic models.

| Group | Fields |
| --- | --- |
| Context | `thread_id`, `user_id`, `raw_request`, `request`, `preferences` |
| Intake | `intake`, `questions`, `clarifications`, `clarification_rounds` |
| Planning | `search_plan`, `plan_approved`, `plan_approval_required` |
| Retrieval | `fetch_attempts`, `fetch_history`, `tool_calls`, `postings`, `dedupe`, `last_fetch_relevant` |
| Analysis | `analysis_batches`, `analysis_indices`, `analysis_capped`, `facts` |
| Output | `brief`, `brief_markdown`, `status`, `error` |
| Observability | `warnings`, `assumptions`, `timings`, `counters`, `started_at`, `completed_at` |

The `ScoutResult` envelope returned by `ScoutRunner` adds the parsed `MarketBrief`, Markdown,
asked/pending questions, the public state and `run_record` for the CLI/UI/samples.

## Human-in-the-loop sequence

```python
runner = ScoutRunner.create(settings)
result = runner.start(request)                 # status == "awaiting_clarification"

while result.status.startswith("awaiting"):
    if result.status == "awaiting_clarification":
        result = runner.answer_clarifications(result.thread_id, answers)
    elif result.status == "awaiting_plan_approval":
        result = runner.decide_plan(result.thread_id, approve=True)

print(result.markdown)
```

`interrupt()` raises `GraphInterrupt`; `runner` reads the payload from the checkpoint,
returns it as `intermediate_questions`, and resumes with `Command(resume=value)`. Answers can
be a `{question_id: answer}` map, a `{"answers": [...]}` payload, or free text for a single
required question. `"__cancel__"` (or `{"cancel": true}`) cancels without searching.

Long-term preferences (last role/location, default country, currency, work mode) are stored
in a LangGraph `Store` under `("profiles", user_id)`. Intake loads them; intake and
clarification save them. `ScoutRunner` supplies an `InMemoryStore` by default; swap in a
persistent store to keep memory across processes.

## Jobs API tool layer

- `search_jobs` is a LangChain `@tool`. A `ContextVar` carries the `ToolContext` (client,
  collector, settings, budget). It validates arguments/country, rejects duplicate calls,
  enforces the tool-call budget and returns a compact JSON summary (counts, a few titles,
  cache/warning info) — never 50 full descriptions.
- `run_llm_tool_loop` is a bounded ReAct loop: bind the tool, execute up to
  `TALENT_SCOUT_MAX_TOOL_STEPS`, run parallel calls through a `ThreadPoolExecutor` with
  `copy_context()`, then top up with planned calls if coverage is still short.
- `run_planned_tool_loop` is the offline executor. It calls the **same** `@tool`, so budget,
  caching, errors and telemetry are exercised identically in heuristic mode.
- `AdzunaClient` clamps page/size/freshness, retries 429/5xx/timeouts with backoff and
  `Retry-After`, caches successful payloads atomically, serves stale cache when the API is
  down, and opens a circuit breaker after three consecutive failures. 401/403 fail fast with
  an actionable message.

## Analysis and grounding

1. `dedupe_postings` removes same source id / canonical URL / near-identical descriptions and
   merges `found_by`.
2. `assess_relevance` scores titles/descriptions against include/exclude terms and records an
   exclusion reason for every dropped posting.
3. Batches extract skills (curated taxonomy for alias merging + LLM suggestions validated
   against the cited posting text) and notes.
4. `build_facts` computes volume, recency, employer concentration, work modes, seniority,
   salary statistics (IQR outlier trim, annualised FTE, predicted pay handled separately) and
   data-quality flags — the **only** numbers the brief may cite.
5. `assemble_brief` attaches confidence + rationale + posting count + evidence URLs. Any
   draft summary/insight containing an unsupported number is replaced by a deterministic
   template. Exactly one `HiringOutlook` is set, with a reason.

Confidence is rule-based: High ≥ 40 relevant postings (pay also needs ≥ 20 salary points,
≥ 30 % disclosure and IQR/median ≤ 0.80); Medium ≥ 12 (pay ≥ 6); otherwise Low.

## Providers

`build_backend(settings)` returns either `HeuristicBackend` (offline, deterministic) or
`LLMBackend` (OpenAI / Anthropic / Google). Every LLM method has a deterministic fallback.
`StructuredInvoker` retries malformed structured output with the validation error and then
tries an optional fallback model. `run_search` uses the tool loop; all other methods wrap
Pydantic schemas. Provider keys are validated early with actionable messages.

## Outputs

`write_artifacts` emits `request.json`, `questions.json`, `run.json`, `brief.json`,
`brief.md` and `transcript.md`. `run.json` captures keyword- and phase-level observability:
attempts, broaden actions, tool calls, batch sizes/indices, timings, counters, assumptions,
warnings and the effective config. Samples in `samples/` are exactly these bundles.

## Failure handling at a glance

| Failure | Behaviour |
| --- | --- |
| Vague request/answer | Clarifying questions; optional seniority question may be skipped; vague answers are recorded. |
| Thin data | Broaden date window and geography, max 2 retries; otherwise emit a thin-data brief with low confidence and limitations. |
| Huge dataset | Tool budget + `Send` batches + `MAX_POSTINGS` cap; `analysis_capped` is reported. |
| Missing/inconsistent salary | Annualise to FTE, trim IQR outliers, exclude other currencies, separate predicted pay, report disclosure rate; never invent a band. |
| Rate limit / timeout | Backoff + retry, stale cache, circuit breaker; tool returns a structured error the loop can work around. |
| Bad LLM JSON | Retry with validation error, optional fallback model, deterministic fallback. |
| Any unexpected node error | Terminal `failed` state with a readable error; no stack trace in UI. |
| Cancellation | Terminal `cancelled` state, no brief. |
