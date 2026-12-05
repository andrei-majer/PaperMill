# PaperMill Tracing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One metadata-only MLflow trace per PaperMill answer (SPA chat, CLI chat, draft, rewrite), with a latency per step and token counts.

**Architecture:** A new module `core/tracing.py` wraps `mlflow.start_span` behind an allow-list helper and is a no-op unless `PAPERMILL_TRACING=1`. Hand-written spans in retrieval, generation and the two chat entry points. There is no autolog and no `@mlflow.trace`.

**Tech Stack:** Python 3 on `D:\Python` (Windows `.13`), `mlflow-tracing==3.17.2` (optional), pytest, MLflow 3.17.2 server `.15:5000`.

**Spec:** `docs/superpowers/specs/2026-12-05-papermill-tracing-design.md`

## Global Constraints
- Allow-list only (spec "Allowed span fields"). Never put the question, passages, prompt, system prompt, history, answer or scanner matches in a span. The only strings allowed are field names, enum values, model id, provider, host, file name and error class name. A string is at most 128 chars.
- Off by default: enabled only when `PAPERMILL_TRACING=1` and the env file `%USERPROFILE%\.config\mlflow\client.env` loads. When off, `mlflow` is never imported.
- Fail-open: tracing never raises into PaperMill. Added p95 latency per answer is under 50 ms when `.15` cannot be reached. No spool and no retry.
- Experiment `papermill`, login `papermill-13`.
- Token fields are left out when `tokens_exact` is false. Fields a chunk lacks are null. `kind` is one of vector | tree | wiki | image.
- Install `mlflow-tracing==3.17.2` only if the dry run changes no installed version other than `certifi`. Otherwise stop and ask, and leave tracing off. Never use `--no-deps`.
- Windows only, no WSL. The repo has 2 remotes (`origin` and `forgejo`); push both. Commits are SSH-signed, with no Co-Authored-By line. `docs/` is git-ignored, so commit docs with `git add -f`.
- Test command: `pytest tests/` from `PaperMill/`.

## Review Focus
1. A streaming SPA answer the client abandons mid-stream: the root and generate spans still end (status ERROR, `GeneratorExit`) and no span leaks to the next request (Task 3, `test_stream_disconnect_closes_spans`).
2. Tracing enabled but `mlflow` not installed or the env file missing: PaperMill answers normally and logs one warning per process (Task 1, `test_enabled_without_sdk_is_noop`).
3. A provider that returns no usage data: the generate span has `tokens_exact=False` and no token keys (Task 2, `test_generate_span_omits_tokens_when_inexact`).
4. Prompt truncation by `_generate`'s context guard is recorded: `context_truncated=True` (Task 2, `test_truncation_flag`).
5. Concurrent SPA answers in the threadpool do not mix spans between traces (Task 3, `test_two_concurrent_answers_separate_traces`).

---

### Task 1: `core/tracing.py`

**Files:**
- Create: `core/tracing.py`, `requirements-tracing.txt` (one line: `mlflow-tracing==3.17.2`)
- Test: `tests/test_tracing.py` (inject a fake SDK object; never import the real one in tests)

**Interfaces (produces):**
- `enabled() -> bool`
- `answer_trace(entry: str, **meta)`: a context manager that yields a span handle (or a no-op handle). `entry` is one of spa_chat | cli_chat | draft_section | rewrite_section.
- `step(name: str, **meta)`: a context manager for a child span. It yields a handle with `.set(**kv)`.
- `set_meta(span, **kv) -> None`: drops keys not in `ALLOWED[span_name]` and rejects strings that are not allowed. It never raises.
- `chunk_meta(chunks: list[dict], kind: str) -> list[dict]`: builds `{kind, source_pdf, page_start, chunk_index, distance}`, using null for any field the chunk lacks.
- `prompt_hash(template_name: str) -> str`: sha256[:12] of the template text from `core.prompts`.
- `_set_sdk(obj)`: a test hook.

- [ ] **Step 1: Write failing tests:**
  - `test_disabled_is_noop_and_no_import`: `"mlflow" not in sys.modules` after use.
  - `test_enabled_without_sdk_is_noop`: one warning only.
  - `test_set_meta_drops_unknown_keys`.
  - `test_set_meta_rejects_long_or_free_strings`: a value of 129 chars is dropped, and so is any string field that is not on the allow-list.
  - `test_chunk_meta_nulls_missing_fields`: a wiki chunk without `_distance` gives `distance: None`.
  - `test_errors_never_raise`: the fake SDK raises on `start_span`, and the body still runs.
  - `test_error_status_class_only`: an exception message does not appear in the span.
- [ ] **Step 2:** `pytest tests/test_tracing.py -q` → FAIL.
- [ ] **Step 3:** Implement. On the first `enabled()`, load the env file into `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (without overwriting values that are already set), and set experiment `papermill`. Set the SDK to async export with a small bounded queue and short HTTP timeouts. Pick the setting names from the installed version and put them in one constant block.
- [ ] **Step 4:** The tests pass, and the full `pytest tests/` has no new failures.
- [ ] **Step 5:** Commit `tracing: metadata-only span helpers (off by default)`.

### Task 2: Instrument retrieval, generation and the CLI

**Files:** Modify `core/retrieval.py::search`, `core/tree_retrieval.py::tree_search`, `core/wiki_retrieval.py::wiki_search`, `core/generation.py` (`_generate`, `chat`, `draft_section`, `rewrite_section`) and `interfaces/cli.py::handle_chat`. Test: `tests/test_tracing_instrumentation.py`, which uses a recording fake SDK from Task 1.

**Interfaces (consumes):** Task 1's API. `GenerationStats` (`provider`, `model`, `prompt_tokens`, `completion_tokens`, `elapsed_sec`, `tokens_per_sec`).

- [ ] **Step 1: Write failing tests:**
  - `test_cli_chat_trace_tree`: the root is `answer(entry=cli_chat)` with children `retrieve`, `build_prompt` and `generate`.
  - `test_retrieve_span_chunk_meta`: vector mode, `n_chunks` matches.
  - `test_tree_and_wiki_substeps`: their LLM calls are child spans with numeric fields.
  - `test_generate_span_fields`: `provider`, `model`, `prompt_tokens`, `completion_tokens`, `billing` (from `config.LLM_PROVIDER`: `ollama`, `lmstudio` → `local`; `claude`, `openai`, `openrouter` → `api`; unknown → `unknown`).
  - `test_generate_span_omits_tokens_when_inexact`.
  - `test_truncation_flag`.
  - `test_draft_section_root_has_section_id`.
  - `test_no_text_in_any_span`: run each entry point with a canary string in the question, chunks and answer, then assert the canary is in no span attribute.
- [ ] **Step 2:** FAIL. **Step 3:** Implement with `step(...)` blocks. `_generate` records `context_truncated` and `est_prompt_tokens`. Pass `prompt_hash`, `history_turns` and the `input_warnings` count to the root through arguments. **Step 4:** PASS, plus the full suite. **Step 5:** Commit `tracing: spans for retrieval, generation, CLI chat`.

### Task 3: Instrument SPA streaming chat

**Files:** Modify `interfaces/api/routers/chat.py` (`_build_chat_iter`, `chat`) and `core/generation.py::_generate_stream` if needed. Test: `tests/test_tracing_api_chat.py` (reuse the patterns in `tests/test_api_streaming.py`).

- [ ] **Step 1: Write failing tests:**
  - `test_spa_chat_trace_tree`: the root is `answer(entry=spa_chat, mode=...)` with `retrieve`, `build_prompt` and `generate`. The generate span ends in `done()` and has `ttft_ms` and `tokens_per_sec`.
  - `test_stream_disconnect_closes_spans`.
  - `test_two_concurrent_answers_separate_traces`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. The spans are opened in the threadpool and closed in another thread, so keep explicit span handles (parent passed by reference), not the context-var parent. Close the spans in `finally` of the generator. **Step 4:** PASS, plus the full suite. **Step 5:** Commit `tracing: SPA streaming chat spans`.

### Task 4: Install, live check, registry, docs

**Files:** Modify `PaperMill/CLAUDE.md` (one "Tracing" paragraph: how to turn it on, what is recorded, how to install) and ai-registry `registry.yaml` (harness `papermill-app-13`: the MLflow experiment field, value `papermill`). Use the existing field if one exists; otherwise extend `registry.schema.json` and `validate.py`, and add a test in `tests/test_validate.py`.

- [ ] **Step 1:** `D:\Python\python.exe -m pip install --dry-run "mlflow-tracing==3.17.2"`. If any installed package other than `certifi` changes version, STOP and ask the operator, and leave tracing off.
- [ ] **Step 2 (operator OK; this changes the shared Python):** `D:\Python\python.exe -m pip install "mlflow-tracing==3.17.2"`. Then `python -c "import torch; print(torch.cuda.is_available())"` must print `True`, and `pytest tests/` must have no new failures.
- [ ] **Step 3: Fail-open check.** Point `MLFLOW_TRACKING_URI` at `http://127.0.0.1:9` with `PAPERMILL_TRACING=1`, and run 20 CLI-path answers against a stub LLM. The added p95 must be under 50 ms compared with tracing off. Record the numbers in the commit message.
- [ ] **Step 4: Live check** (one test trace is allowed). Run one CLI chat with `PAPERMILL_TRACING=1`. In MLflow experiment `papermill` the trace must show the span tree, with no question or answer text (search the trace JSON for the question's canary word).
- [ ] **Step 5:** In ai-registry, edit the registry entry and run `python validate.py registry.yaml && python -m pytest -q`. Commit signed, then push `origin`.
- [ ] **Step 6:** In PaperMill, add the CLAUDE.md paragraph and commit signed. Push `origin` and `forgejo`, then check with `git ls-remote forgejo`. Update memory `papermill/` (a new tracing file plus the MEMORY.md index line) and `projects/ai-registry.md`.
