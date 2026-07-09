# CodeNavi Workflow for PaperMill

When the CodeNavi MCP server is connected (`user-codenavi` / `codenavi`), use it as the **primary** way to explore this codebase.

## Tool isolation

CodeNavi search and intelligence tools must be isolated from other tools.

- **Never** call a CodeNavi search/intelligence tool in the same assistant turn as Bash, shell commands, Grep, Read, file edits, or any other tool. Same-turn batches are all-or-nothing — if one call fails, the whole batch can be cancelled.
- CodeNavi `read_file` is safe alongside other tools (lock-free disk read), but keep the workflow simple and deliberate.

## Sequential use

CodeNavi is single-threaded. Run **one** search/intelligence call at a time.

Do not parallelize CodeNavi calls. Read the result, decide the next step, then make the next call.

## Search strategy

Use CodeNavi before local grep when discovering code by meaning or behavior.

1. **`semantic_search`** — conceptual questions (auth, scheduling, billing, parsing, validation).
2. **`read_file`** — inspect the best hits.
3. **`grep_search`** or local `rg` — only after you know exact symbols, strings, routes, config keys, or error messages.
4. **`file_search`** — known filename or path.
5. **`codebase_overview`** — first orientation in an unfamiliar area.

### PaperMill subsystem keywords

| Area | Example `semantic_search` query |
|------|----------------------------------|
| Ingestion & processing | `PDF parser, pdfplumber, Florence-2 image OCR captioning` |
| Dual retrieval | `vector search, LanceDB embedding, hierarchical page tree index` |
| Content safety | `prompt injection scanner, data exfiltration regex classifier` |
| Bibliography & citations | `CrossRef API, DOI metadata parser, citation audit` |
| Document export | `python-docx academic paper formatting export` |

### Symbol and structure tools

- **`symbol_search`** — known class/function names (`load_rules`, `Retriever`, `safety_scan`).
- **`find_callers`** — call hierarchy instead of generic `grep_search`.
- **`impact_analysis`** / **`diff_impact`** — blast radius before refactors or merges.

## Limits

- Default **`limit=5`** for discovery searches.
- Use **`limit=8`–`10`** only for broad exploration when necessary.
- Avoid larger limits — they slow reranking and can cause timeouts.

## Exact-match searches

| Prefer CodeNavi `grep_search` when | Prefer local `rg` when |
|------------------------------------|-------------------------|
| Remote/indexed codebase local shell cannot see | Repository is available locally |
| Secret redaction matters | Search is a known literal |
| Path scoping through the index is useful | Speed matters |
| Encoding-normalized search is useful | |

## After edits

After significant code edits, call **`reindex_incremental`** so CodeNavi search stays current.

## Codebase name

This project's indexed codebase is **`papermill`**. Pass `codebase=papermill` when results look wrong or the server is unscoped.
