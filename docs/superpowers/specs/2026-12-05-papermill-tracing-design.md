# PaperMill tracing — design

Date: 2026-12-05 · Status: approved by operator 2026-12-05 ("review, advise and continue")

## Intent
Operator: "metadata only, latency per step and token counts — where an answer spends its time,
what each answer uses, or why an answer was wrong." One MLflow trace per PaperMill answer, as a
tree of steps, in experiment `papermill` on MLflow `.15:5000` (login `papermill-13`, env file
`%USERPROFILE%\.config\mlflow\client.env`, both exist).

## Goals / non-goals / anti-goals
- Goals: per answer a trace with spans retrieve → (tree/wiki sub-steps) → build prompt → generate;
  each span carries its latency plus the allowed fields below. Covers SPA chat (`/chat`, streaming),
  CLI chat, `draft_section`, `rewrite_section`.
- Non-goals: evaluation/scoring of answers; ingestion and embedding batch jobs (later, if wanted);
  dashboards; tracing Claude Code (done separately).
- Anti-goals: any text in a trace — question, passages, prompt, answer, system prompt, history,
  scanner matches; a slower or broken PaperMill when `.15` is off or tracing is misconfigured;
  changed versions of PaperMill's installed packages (CUDA torch env on `D:\Python`).

## Approaches
- A (picked by operator): MLflow Tracing with hand-written spans (no autolog, no `@mlflow.trace`
  on functions, since those capture arguments and return values).
- B rejected: one MLflow run per answer via REST — thousands of runs, no step tree.
- C rejected: OTel → Loki — 7-day retention, no per-answer drill-down.

## Allowed span fields (allow-list, nothing else)
- Every span: name, start/end (latency), status OK/ERROR, error class name (never message).
- Trace root (`answer`): `entry` (spa_chat | cli_chat | draft_section | rewrite_section),
  `mode` (vector | tree | wiki), `section_id` (draft/rewrite only), `prompt_template` (name),
  `prompt_hash` (sha256[:12] of the template text, not the filled prompt), `history_turns` (int),
  `input_warnings` (count only).
- `retrieve`: `top_k`, `n_chunks`, `chunks` = list of `{kind, source_pdf (file name, kept — operator 2026-12-05), page_start, chunk_index,
  distance}`; `kind` = vector | tree | wiki | image; a field the chunk lacks is null (builder's call:
  one shape for all modes); `source_filter_count`.
- `build_prompt`: `context_chars`, `context_truncated` (bool), `est_prompt_tokens`.
- `generate`: `provider`, `model`, `backend_url_host`, `prompt_tokens`, `completion_tokens`,
  `tokens_exact` (bool; when false the token fields are omitted, never estimated — builder's call), `ttft_ms`, `tokens_per_sec`, `max_tokens`, `billing` (local | api).
- tree/wiki sub-steps: their own LLM/selection calls as child spans with the same numeric fields.
- Strings in spans are only: names above, enum values, model id, provider, host, file name, error
  class. Enforced by one helper `set_meta(span, **kv)` that drops unknown keys and rejects strings
  outside the allow-list; a test fails if any span carries a non-allowed key or a string longer
  than 128 chars.

## Constraints
- Off by default. On only when `PAPERMILL_TRACING=1` and the env file loads; otherwise every
  helper is a no-op and `mlflow` is never imported.
- Fail-open: tracing errors never raise into PaperMill. With `.15` down the answer latency must
  not change measurably (test: added p95 < 50 ms per answer with the tracking URI pointing at a
  closed port). No spool, no retry beyond the SDK's single attempt; traces made while `.15` is
  off are lost (operator decision for harness, kept here).
- Install (operator 2026-12-05): `mlflow-tracing==3.17.2` (matches the server). Dry run on
  2026-12-05 adds 11 new packages and changes one installed package: `certifi` 2026.7.22 →
  2026.11.20 (CA bundle data only; accepted). Re-run `pip install --dry-run` before installing; if
  it would change any other installed package version, stop and ask, and leave tracing off.
  No `--no-deps`, no own exporter.
- Windows `.13` only, no WSL. Ollama/llama-server are consumed as endpoints only.
- Registry: repo `ai-registry` (`C:/Users/xndre/OneDrive/Claude/ai-registry`, Forgejo `origin`,
  signed commits): harness `papermill-app-13` in `registry.yaml` gets the existing harness field
  for its MLflow experiment, value `papermill` (extend `registry.schema.json` only if no such field
  exists); `python validate.py registry.yaml` must pass.
- Dependency: `mlflow-tracing` goes in a new optional `requirements-tracing.txt`, not the main
  requirements (builder's call: a fresh install without tracing stays unchanged).

## Design
- New module `PaperMill/core/tracing.py`: `enabled()`, `answer_trace(entry, **meta)` context
  manager (root span), `step(name, **meta)` context manager, `set_meta(span, **kv)`. Lazy import
  of `mlflow`; on any import/config error log one line and become a no-op for the process.
- Instrument: `interfaces/api/routers/chat.py::_build_chat_iter` (root + retrieve + build_prompt;
  generate span closes in `done()` so streaming time and TTFT are real), `interfaces/cli.py`
  chat path, `core/generation.py::chat/draft_section/rewrite_section/_generate`,
  `core/retrieval.py::search`, `core/tree_retrieval.py::tree_search`,
  `core/wiki_retrieval.py::wiki_search`.
- Trace export: SDK async export to `MLFLOW_TRACKING_URI` with basic auth from `client.env`,
  experiment `papermill`. Bounded queue; drop on overflow.
- "Why wrong" workflow: from the trace, take `source_pdf` + `chunk_index` of the passages and
  open them in PaperMill; compare `distance`, `mode`, `context_truncated`, `prompt_hash`.

## Left to the builder
- Exact SDK calls (`mlflow.start_span` vs client API) and async/queue settings for the installed
  version; whether `mlflow-tracing` talks to MLflow 3.17.2 through nginx basic auth. Live check:
  experiment `papermill` and login `papermill-13` already exist (ai-registry `client/README.md`
  smoke test); sending one test trace there is allowed.
- How `prompt_hash`, `history_turns` and `input_warnings` reach the root span (pass-through
  arguments are fine).
- How the streaming generator closes spans when the client disconnects mid-stream.
- Unit test doubles for the SDK.
