<div align="center">

# 📝 PaperMill

### AI Co-Authoring for Academic Research Papers

**Built-in content safety scanning against prompt injection and data exfiltration**

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/UI-FastAPI%20%2B%20Alpine.js-009688.svg)](https://fastapi.tiangolo.com/)

</div>

---

## 🔍 The Problem

Writing academic papers requires synthesizing dozens of reference sources into structured, citation-grounded prose. Manual literature reviews are slow. Existing AI tools either hallucinate freely or can't ground their output in your actual sources.

## 💡 The Solution

PaperMill ingests your reference PDFs and images, stores them as vector embeddings in a local database, and uses **retrieval-augmented generation (RAG)** to draft, rewrite, and answer questions about paper sections — all grounded in your actual source material.

Every claim is **source-locked** to ingested references. Conflicting sources are flagged for critical evaluation. Gaps are stated explicitly rather than filled with fabrication. The output follows scholarly conventions — APA citations, formal academic register, thematic synthesis, and a configurable paper outline from Abstract through Conclusion.

> **PaperMill does not conduct original research or generate findings.** It is a writing tool: the researcher provides the sources, the research questions, and validates the output.

---

## 🌲 Three Retrieval Modes: Vector, Tree & Wiki

They search three different things — raw chunks by similarity (**Vector**), one document's structure (**Tree**), or a cross-document concept index you build ahead of time (**Wiki**).

PaperMill offers three retrieval modes, toggled in the Chat UI or CLI:

| | Vector Search (default) | Tree Search | Wiki Search |
|---|---|---|---|
| **Searches over** | Every ingested document, chunked | One document's structure (needs a tree index) | Concept/entity pages compiled across **all** documents |
| **How** | Embedding similarity via LanceDB | LLM reasons over a hierarchical document structure, then reads whole sections | LLM picks relevant wiki pages, then pulls the source snippets each page cites |
| **Setup** | None — works right after ingest | Build a tree index per document (one-time) | Compile the wiki first (reads every document) |
| **Speed** | Fast (local, no LLM calls) | Slower (LLM calls at index + query time) | Slower (LLM call at query time; wiki compile is the upfront cost) |
| **Cost** | Free with local embeddings | API tokens per query | API tokens per query, plus the one-time compile |
| **Best for** | Quick fact lookup, broad search | Structural/whole-document questions on a single paper | Cross-document synthesis — "what do all my sources say about X" |
| **Weak at** | "Summarize the whole document" — top-k chunks can't cover a long paper | Facts scattered across many places, not one section | Anything not already extracted into a wiki page |
| **Offline** | ✅ Works with Ollama | ⚠️ Quality depends on model strength | ⚠️ Quality depends on model strength |

**Vector Search** chunks your PDFs into ~800-token overlapping blocks and embeds them. At query time, your question is embedded and LanceDB finds the most similar chunks via cosine distance.

**Tree Search** builds a hierarchical table of contents per document — sections, subsections, page ranges, and summaries. At query time, the LLM reasons over this structure to select the most relevant sections, then fetches their full page text directly. Adapted from [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) (MIT License).

> **Whole-document summaries.** A tree-indexed source can have a summary built once (Sources → **Summarize**) via map-reduce: every leaf section is read and summarized exactly once, then combined — avoiding both the "8 scattered chunks" problem of Vector Search and the context-window limits of feeding a whole long document to one LLM call. Chat (Tree mode) uses the cached summary automatically for questions that read as whole-document requests (e.g. "summarize the whole document").

**Wiki Search** answers from the **compiled wiki** — a set of concept/entity pages built by reading every ingested document and merging what they say about each topic (Sources → compile, or `/wiki compile`). At query time, the LLM picks up to 4 relevant pages, then Chat answers from the original source snippets those pages cite (never the wiki page's own prose). This is the only mode that reasons across multiple documents at once — Vector and Tree each work within a single chunk or a single document's structure.

This is a different thing from just *browsing* the Wiki (sidebar) — that reads the compiled pages directly, like flipping through a mini-encyclopedia built from your sources. Wiki *mode in Chat* is for asking a specific question and getting a written answer grounded in that same compiled knowledge, instead of reading the page yourself.

<details>
<summary><b>Concrete analogy, and how to pick</b></summary>

- **Vector** = searching a book with Ctrl+F on meaning instead of exact words — fast, but only shows you the best-matching snippets, not the whole picture.
- **Tree** = handing someone the table of contents and asking them to go read the right chapter — much better for "what does this document say overall," because it can read entire sections, not just scattered lines.
- **Wiki** = a set of pre-written Wikipedia-style pages your documents built together — great when you want "what do all my sources agree/disagree on about X," useless for anything not already on a page.

A typical literature-review workflow: **Vector** for quick lookups while drafting a paragraph, **Tree** for "summarize/explain this specific source," **Wiki** once you've ingested several sources on the same topic and want to see where they agree or contradict each other — e.g. comparing how two different standards each define the same term.

| | Vector / Tree | Wiki mode |
|---|---|---|
| **Scope** | One chunk, or one document, at a time | Already merged across every document that mentions the concept |
| **Cross-document questions** | Can't do this well — each chunk/tree belongs to one PDF, nothing links a term across several sources | This is the whole point — the compile step already grouped everything about that concept into one page |
| **Setup cost paid** | None (Vector) / per-document (Tree) | Once, upfront (compile reads every document) — paid back on every cross-document question afterward |

**Worked example:** ingest two standards that both define, say, a "support period" requirement, and ask *"how do my sources define the support period?"* —
- **Vector** grabs the top-k chunks that merely *sound* similar to the question — could be all from one document, missing the other entirely.
- **Tree** can't even attempt this — it only reasons over one document's structure at a time.
- **Wiki** already has a page for that concept (once compiled) reconciling what *both* documents say — Chat just reads that page's cited sources and answers from it.

</details>

All three modes return results in the same format — the generation pipeline works identically regardless of which mode found the chunks.

---

## ⚡ Core Features

- **📄 PDF & Image Ingestion** — Heading-aware chunking (pdfplumber), Florence-2 caption + OCR, configurable embedding providers (Jina v3 local, Ollama, OpenAI), auto DOI extraction
- **🌲 Three Retrieval Modes** — Vector, Tree, or Wiki search, toggle in UI or CLI; tree-indexed sources can also get a one-time whole-document summary that Chat uses automatically
- **💬 RAG Chat** — Ask questions with source citations and persistent chat history
- **✍️ Section Drafting & Rewriting** — Draft from scratch with RAG context, polish with a separate model, overwrite confirmation and one-step undo
- **📚 Bibliography** — Auto-fetch metadata from CrossRef by DOI, APA formatting
- **📊 Citation Audit** — Flag unresolved placeholders and missing bibliography entries per section
- **📎 Export** — .docx with configurable academic formatting, page breaks, auto-generated References chapter with APA hanging indent
- **🛡️ Content Safety Scanner** — Defense-in-depth against prompt injection and exfiltration (regex + heuristic + LLM classifier)
- **🔄 5 LLM Providers** — Ollama, LM Studio, Claude, OpenAI, OpenRouter — switch at runtime. Any OpenAI-compatible API (e.g. DeepSeek V4) works via the `openai` provider by setting `OPENAI_BASE_URL`
- **🖥️ Dual Interface** — CLI REPL and a FastAPI + Alpine.js web UI

---

## 🏗️ Architecture

```
  Reference PDFs / Images
       │
       ▼
  [Content Safety Scanner] ──→ regex + heuristic + LLM classifier
       │  (block or pass)
       ▼
  [pdfplumber / Florence-2] ──→ heading-aware chunking / caption+OCR
       │
       ▼
  [Embeddings (Jina v3 / Ollama / OpenAI)] ──→ configurable vectors
       │
       ▼
  [LanceDB] ──→ local vector database (no server needed)
       │
       ├── Vector Search ──→ top-k similar chunks (cosine distance)
       │        OR
       ├── Tree Search ───→ LLM reasons over document structure index
       │        (cached whole-document summary used automatically when relevant)
       │        OR
       └── Wiki Search ───→ LLM picks compiled concept/entity pages, resolves to source snippets
                │
                ▼
  [Ollama / LM Studio / Claude / OpenAI / OpenRouter] ──→ source-locked generation
       │
       ▼
  [python-docx] ──→ formatted .docx with References chapter
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/andrei-majer/PaperMill.git
cd PaperMill
pip install -r requirements.txt
```

### 2. Pull an Ollama model

```bash
ollama pull llama3.1
ollama pull gemma4:e4b
```

### 3. Run

**Windows:**
```bash
python run_api.py          # Web UI → http://localhost:8000
python run_cli.py          # CLI mode
```

**Linux (using the automated wrapper script):**
```bash
./run_papermill.sh web-ui  # Web UI → http://localhost:8000 (binds to data/settings.json host)
./run_papermill.sh cli     # CLI mode
./run_papermill.sh test    # Run pytest suite
```

> [!TIP]
> **Remote Workstation Access:** To browse the Web UI from another workstation on your local network (e.g., `http://192.168.1.15:8000/`), edit `data/settings.json` and add `"api_host": "0.0.0.0"`. This binds the server to all network interfaces.

<details>
<summary><b>Prerequisites</b></summary>

- Python 3.11+
- **Windows only:** the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) (`winget install --id Microsoft.VCRedist.2015+.x64 -e`) — PyTorch's native libraries require it, or `import torch` fails with `WinError 126`
- A GPU is **strongly recommended** for local embeddings and Florence-2 image ingestion (CUDA on Windows/Linux, Metal/MPS on Apple Silicon, Intel Arc via the XPU build — see `requirements.txt`)
- [Ollama](https://ollama.com/) running locally (default LLM provider) — or use a cloud provider (Anthropic, OpenAI, OpenRouter)

</details>

<details>
<summary><b>Recommended hardware</b></summary>

**Best: Windows/Linux x64 with an NVIDIA GPU (≥ 11 GB VRAM).** Dedicated VRAM doesn't compete with system RAM, and CUDA is the most mature accelerator path for both Florence-2 and Jina v3. The LLM can run on CUDA-accelerated Ollama, or you can offload to a cloud provider.

**Recommended for Mac: Apple Silicon M4 Pro with 24 GB unified memory.** Florence-2 (image captioning + OCR) and Jina v3 embeddings run on the integrated GPU via Metal/MPS, and a local LLM (`llama3.1:8b` or `gemma4:e4b`) fits comfortably alongside without swapping.

**Workable but tight: 16 GB unified memory (M-series base).** The full local stack — Florence-2 + Jina embedder + an 8B Ollama model — totals ~20 GB resident, so the OS will swap during image ingestion or generation. Either accept the slowdown or offload generation to a cloud provider (Claude / OpenAI / OpenRouter), which removes the LLM's ~5–10 GB footprint.

**Not recommended: AMD/Intel x64 CPU-only.** Without a GPU, Florence-2 image ingestion runs into the minutes per image and local embeddings drag PDF ingestion to a crawl. The app will still run, but the experience is poor enough that you're better off either adding a GPU or running the whole pipeline on a cloud LLM/embedding provider.

| Component | RAM estimate |
|---|---|
| OS + FastAPI + LanceDB | ~2–3 GB |
| Jina v3 embeddings (local) | ~600 MB |
| Florence-2-large (image ingest) | ~2.5 GB |
| Ollama llama3.1:8b Q4 | ~4.7 GB |
| Ollama gemma4:e4b Q4 | ~7–8 GB |

</details>

<details>
<summary><b>Intel Arc GPU & NPU (Core Ultra / Lunar Lake)</b></summary>

Intel Core Ultra laptops expose two extra accelerators beyond the CPU:

- **Arc iGPU (recommended).** Install the PyTorch XPU build (`pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu`) and PaperMill runs Jina v3 embeddings and Florence-2 on the GPU automatically — `embedder.py` and `image_ingestion.py` select `xpu` when `torch.xpu.is_available()`. The Intel oneAPI / SYCL / MKL runtime ships as bundled pip wheels, so no separate toolkit is needed — just the Intel GPU driver.

- **NPU ("AI Boost").** Reachable only through [OpenVINO](https://docs.openvino.ai/) — PyTorch has no NPU backend. It can run **standard embedding encoders** (BGE / MiniLM / E5) via `optimum-intel` with *static* input shapes, but **not the default Jina v3**: its custom `trust_remote_code` architecture won't export to OpenVINO IR. In testing the **Arc iGPU was ~2.4× faster than the NPU** for embeddings (~1.2 ms vs ~2.8 ms/embed), so the XPU build is the better default; the NPU mainly helps for low-power or offloaded inference. It is **not wired in by default** — using it means switching to a standard embedding model and re-ingesting your sources.

</details>

---

## 📖 Usage

### CLI Commands

```
/ingest [path]           Ingest a PDF (default: all in data/pdfs/)
/ingest-images [path]    Ingest images (default: all in data/images/)
/sources                 List ingested sources (shows [tree] tag)
/delete-source <name>    Delete a source from the vector DB
/mode [vector|tree]      Show or set retrieval mode
/tree-build <name>       Build tree index for a source (on-demand)
/tree-delete <name>      Delete tree index for a source
/tree-sources            List sources with tree indexes
/outline                 Show paper outline with draft status
/draft <id>              Draft a section (e.g. /draft ch1)
/rewrite <id>            Rewrite a section with the polish model
/show <id>               Show a section draft
/export [id]             Export full paper or a section to .docx
/version [label]         Save a versioned snapshot
/versions                List all versions
/diff <v1> <v2>          Compare two versions
/ref-add <DOI>           Add a reference by DOI (auto-fetches metadata)
/refs                    List all bibliography entries
/ref-remove <key>        Remove a reference
/scan-rules              List active scanner rules
/allowlist-add <path>    Add file to scanner allowlist
/allowlist-remove <hash> Remove hash from allowlist
/quarantine-release      List/release quarantined files
/clear-history           Clear persistent chat history
```

Free text input triggers RAG-powered chat using the current retrieval mode.

### Draft vs Rewrite

| Action | What it does | Model | Input | Output |
|---|---|---|---|---|
| **Draft** | Generate from scratch using RAG context | Draft (Sonnet, GPT-4o, Ollama) | Section title + top 12 chunks | `draft` |
| **Rewrite** | Improve clarity, flow, and academic rigour | Polish (Opus, GPT-4o, Ollama) | Current text + top 8 chunks | `review` |

Both include **overwrite confirmation** and **one-step undo**.

### Web UI

Buildless Alpine.js SPA served by the FastAPI backend, with sidebar navigation across dashboard, sources, writing, chat, wiki, bibliography, scanner, export, and settings views:

- **Sources:** Upload/manage PDFs and images, tree index controls, whole-document summary build, per-paper source scoping
- **Chat:** Research chat with retrieval mode toggle (Vector/Tree/Wiki), source citations, persistent history
- **Writing:** Draft/rewrite sections, word count progress, citation audit, outline editor, single section export
- **Wiki:** Auto-generated concept/entity graph derived from ingested sources — browse pages directly, or query them via Chat's Wiki mode

---

## 🛡️ Content Safety Scanner

Defense-in-depth against prompt injection and data exfiltration in ingested documents.

| Gate | When | Method |
|---|---|---|
| **Ingestion (PDF)** | Before embedding | Structure + metadata + per-chunk content scan |
| **Ingestion (Image)** | Before embedding | OCR/caption divergence check + content scan |
| **Retrieval** | Before LLM context | Regex-only scan on retrieved chunks |
| **Chat input** | Before query | Regex-only scan (warnings, not hard block) |

**Three backends:** RegexBackend (15 evasion-resistant patterns), HeuristicBackend (imperative/pronoun density scoring), OllamaClassifierBackend (LLM escalation, fail-closed). Pluggable via `ScannerBackend` base class.

<details>
<summary><b>Scanner rules example</b></summary>

Rules stored in `data/scanner_rules.json` — inspectable and editable:

```json
{
  "id": "role_hijack_01",
  "category": "role_hijack",
  "severity": "high",
  "scope": "all",
  "pattern": "ignore (all |any )?(previous|prior|above) (instructions|prompts|rules|context)",
  "description": "Attempts to override system instructions"
}
```

</details>

<details>
<summary><b>Tuning scanner speed</b></summary>

Image and PDF ingestion can stall on the LLM escalation step (the OllamaClassifierBackend issues a blocking 30 s call to `OLLAMA_DRAFT_MODEL` whenever the heuristic suspicion score crosses the threshold). For trusted local content the LLM gate is usually unnecessary — Florence-2's varied prose captions in particular trip the default 0.6 threshold easily. Options, fastest first:

| Fix | Effect | Trade-off |
|---|---|---|
| `SCANNER_LLM_ESCALATION = False` in `config.py` | Skips the LLM call entirely. Regex still runs. | Less malicious-prompt detection — fine for personal screenshots and trusted PDFs |
| Raise `SCANNER_SUSPICION_THRESHOLD` from 0.6 → 0.9 | Only highly suspicious text gets LLM-checked | Quieter, still some coverage |
| Switch scanner model to a smaller LLM (e.g. `llama3.2:3b`) | LLM call 3–5× faster (~5–10 s vs ~30 s) | Need `ollama pull llama3.2:3b` first; less accurate classifier |
| Tighten the 30 s timeout in `OllamaClassifierBackend.scan` | Caps the worst-case stall | Slow real classifications get cut off and skipped (fail-open) |

These are particularly worth doing on a 16 GB Apple Silicon box, where the scanner LLM (`llama3.1:8b`, ~5 GB) competes with Florence-2 (~2.5 GB) and the Jina embedder for unified memory.

</details>

---

## 🗂️ Stack

| Component | Technology |
|---|---|
| Embeddings | [Jina v3](https://huggingface.co/jinaai/jina-embeddings-v3) (local GPU), Ollama, or OpenAI |
| Image Captioning | [Florence-2-large](https://huggingface.co/microsoft/Florence-2-large) (local GPU) |
| Vector DB | [LanceDB](https://lancedb.com/) (local, serverless) |
| PDF Parsing | [pdfplumber](https://github.com/jsvine/pdfplumber) + [pypdf](https://github.com/py-pdf/pypdf) |
| LLM | [Ollama](https://ollama.com/), [LM Studio](https://lmstudio.ai/), Claude, OpenAI, OpenRouter |
| Doc Export | python-docx |
| Web UI | [FastAPI](https://fastapi.tiangolo.com/) + [Alpine.js](https://alpinejs.dev/) (buildless SPA) |
| Safety Scanner | Regex + heuristic + LLM classifier |

---

## 📁 Project Structure

```
PaperMill/
├── config.py                  # All configuration constants
├── run_cli.py                 # CLI entry point
├── run_api.py                 # Web UI entry point (FastAPI)
├── core/
│   ├── scanner.py             # Content safety scanner
│   ├── ingestion.py           # PDF ingestion pipeline
│   ├── image_ingestion.py     # Image ingestion (Florence-2)
│   ├── retrieval.py           # Vector search with safety gate
│   ├── tree_index.py          # Tree-based document indexing (PageIndex)
│   ├── tree_retrieval.py      # Tree-based retrieval with LLM reasoning
│   ├── generation.py          # LLM generation (chat, draft, rewrite)
│   ├── embedder.py            # Embedding (Jina v3 / Ollama / OpenAI)
│   ├── db.py                  # LanceDB schema and helpers
│   ├── bibliography.py        # DOI lookup, APA formatting
│   ├── prompts.py             # System prompt and templates
│   ├── paper_structure.py     # Paper outline management
│   ├── docexport.py           # .docx export
│   └── versioning.py          # Snapshot versioning
├── interfaces/
│   ├── cli.py                 # CLI REPL
│   ├── api/                   # FastAPI backend (routers, auth, jobs, SSE streaming)
│   └── spa/                   # Alpine.js SPA frontend (buildless, vendored deps)
├── data/
│   ├── pdfs/                  # Reference PDFs
│   ├── images/                # Images for ingestion
│   ├── references.json        # Bibliography entries
│   ├── scanner_rules.json     # Scanner regex patterns
│   ├── scanner_allowlist.json # Allowlisted file hashes
│   └── tree_indexes/          # Per-PDF tree structure indexes
├── reports/                   # Safety scan reports
├── quarantine/                # Blocked files
├── paper_sections/            # Section drafts (JSON)
├── versions/                  # Versioned .docx snapshots
└── tests/                     # Test suite
```

---

## ⚙️ Configuration

<details>
<summary><b>Key settings in config.py</b></summary>

| Setting | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `lmstudio`, `claude`, `openai`, or `openrouter`. All provider settings below are also editable at runtime in **Settings → Language Models (LLM)** — the page shows only the fields for whichever provider is selected — and env vars are just the fallback when a setting hasn't been saved yet |
| `OLLAMA_DRAFT_MODEL` | `llama3.1:latest` | Ollama model for drafting and chat |
| `OLLAMA_POLISH_MODEL` | `gemma4:e4b` | Ollama model for rewriting |
| `OLLAMA_CONTEXT_TOKENS` | `32768` | Context size sent to Ollama (`num_ctx`) and used to fit prompts. Larger values use more VRAM. `0` lets the Ollama server decide |
| `OLLAMA_THINKING` | `1` | `0` stops thinking models on Ollama from reasoning before they answer |
| `LMSTUDIO_URL` | `http://localhost:1234/v1` | Any OpenAI-compatible local server — LM Studio, llama-server, etc. |
| `LMSTUDIO_CONTEXT_TOKENS` | `0` (unset) | The server's real context size (e.g. llama-server's `-c`). Unset falls back to `MAX_CONTEXT_TOKENS`, which is sized for cloud models and can silently overflow a smaller local context |
| `OPENAI_BASE_URL` | *(empty)* | Override OpenAI base URL — point at any OpenAI-compatible API (e.g. `https://api.deepseek.com/v1` for DeepSeek V4; same key/model vars, no code changes) |
| `OPENAI_DRAFT_MODEL` | `gpt-5.4-mini` | OpenAI model for drafting (e.g. `deepseek-v4-flash`) |
| `OPENROUTER_DRAFT_MODEL` | `google/gemini-2.5-flash-preview` | OpenRouter model for drafting |
| `EMBEDDING_PROVIDER` | `local` | `local`, `ollama`, or `openai` |
| `SCANNER_LLM_ESCALATION` | `True` | Enable LLM classifier escalation |
| `SCANNER_SUSPICION_THRESHOLD` | `0.6` | Heuristic score to trigger LLM |
| `SCANNER_DRY_RUN` | `False` | Log threats without blocking |
| `MAX_CONTEXT_TOKENS` | `180000` | Max tokens before prompt truncation |
| `PAPER_TITLE` | *(your paper title)* | Title used in prompts and .docx export |

</details>

---

## 🧪 Testing

```bash
python -m pytest tests/ -v
```

---

## 🔒 Security

- SQL injection protection on all LanceDB WHERE clauses
- Chunk text escaped in prompt templates (fenced code blocks)
- Token count estimation with automatic truncation
- DOI format validation before CrossRef API calls
- Fail-closed LLM classifier — blocks on parse/connection failures
- Upload size limit — 200 MB per uploaded file

---

## 🤖 AI Acknowledgment

This project was co-developed with **Claude (Anthropic)** for code generation and review. At runtime, the tool uses **Ollama / Claude** for RAG-powered drafting and content safety classification. All code was reviewed, tested, and validated by the author.

**Suggested paper disclosure:**

> Portions of this manuscript were drafted using PaperMill, a RAG tool that synthesizes content from ingested references using [Ollama/Claude]. All AI-assisted drafts were verified against primary sources and revised by the author. The AI did not generate original findings or conclusions. Source code: https://github.com/andrei-majer/PaperMill.

---

## ⭐ Support

Leave a star 🌟 if you find PaperMill useful for your research!

### Citation

If you use PaperMill in your work, please cite:

```
Andrei Majer, "PaperMill: AI Co-Authoring for Academic Research Papers", 2026.
https://github.com/andrei-majer/PaperMill
```

```bibtex
@software{PaperMill,
  author = {Andrei Majer},
  title = {PaperMill: AI Co-Authoring for Academic Research Papers},
  year = {2026},
  url = {https://github.com/andrei-majer/PaperMill},
  license = {CC-BY-NC-4.0}
}
```

---

## 📄 License

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — Free for academic and personal use with attribution. Commercial use requires permission.

---

<div align="center">

© 2026 Andrei Majer

[![GitHub](https://img.shields.io/badge/GitHub-andrei--majer-181717?logo=github)](https://github.com/andrei-majer/PaperMill) [![LinkedIn](https://img.shields.io/badge/LinkedIn-Andrei%20Majer-0A66C2?logo=linkedin)](https://www.linkedin.com/in/andrei-majer/)

</div>
