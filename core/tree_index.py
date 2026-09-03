"""Tree-based document indexing — builds hierarchical structure from PDFs via LLM.

Adapted from VectifyAI/PageIndex (MIT License).
Uses the existing PaperMill LLM dispatch instead of litellm.
"""

import json
import logging
from pathlib import Path

import pdfplumber

import config
from core.generation import _generate, _get_model

logger = logging.getLogger(__name__)

# Maximum pages to check for a TOC
_TOC_SCAN_PAGES = 10
# Sections larger than this get subdivided
_SUBDIVISION_THRESHOLD = 15


def _tree_index_path(pdf_name: str) -> Path:
    """Return the path to the tree index JSON for a given PDF filename."""
    return config.TREE_INDEX_DIR / f"{pdf_name}_structure.json"


def has_tree_index(pdf_name: str) -> bool:
    """Check if a tree index exists for the given PDF."""
    return _tree_index_path(pdf_name).exists()


def load_tree_index(pdf_name: str) -> dict | None:
    """Load a tree index from disk. Returns None if not found."""
    path = _tree_index_path(pdf_name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load tree index for %s: %s", pdf_name, e)
        return None


def delete_tree_index(pdf_name: str) -> None:
    """Delete the tree index for a given PDF."""
    path = _tree_index_path(pdf_name)
    if path.exists():
        path.unlink()
        logger.info("Deleted tree index for %s", pdf_name)


def estimate_llm_calls(pdf_path: Path) -> int:
    """Estimate the number of LLM calls needed to build a tree index.

    Returns approximate count: 1 for TOC detection + 1 for structure generation
    + 1 per large section that needs subdivision.
    """
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            total_pages = len(pdf.pages)
    except Exception:
        return 3  # safe default

    # Base: TOC check + structure generation
    calls = 2
    # Estimate subdivisions: roughly 1 per 15 pages beyond the first 15
    if total_pages > _SUBDIVISION_THRESHOLD:
        calls += (total_pages - _SUBDIVISION_THRESHOLD) // _SUBDIVISION_THRESHOLD + 1
    return calls


def _extract_page_texts(pdf_path: Path) -> list[dict]:
    """Extract text from each page of a PDF.

    Returns list of {page_num: int, text: str}.
    """
    pages = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            pages.append({"page_num": i, "text": text})
    return pages


def page_block(page: dict, max_chars: int | None = None) -> str:
    """One page as the LLM sees it: a `--- Page N ---` marker, then the text.

    Every prompt that asks the model for page numbers back (tree structure, wiki
    extraction) relies on this exact marker, so it lives in one place.
    """
    text = page["text"] if max_chars is None else page["text"][:max_chars]
    return f"--- Page {page['page_num']} ---\n{text}"


def _call_llm(prompt: str, disable_thinking: bool = True) -> str:
    """Send a prompt to the configured LLM and return the response text.

    disable_thinking defaults True: most structural JSON extraction (TOC detection,
    top-level structure generation) is mechanical and doesn't need reasoning, and
    thinking makes these calls dramatically slower (verified: ~14x on a trivial
    prompt) and risks the empty-response failure mode a thinking model's <think>
    trace can cause when it eats the whole token budget before an answer emerges.

    _subdivide_section passes False: with thinking off, subdivision was observed
    to occasionally hallucinate — producing children that are a whole separate
    breakdown of the document instead of subsections of the given page range
    (e.g. a short "Donations" leaf got 4 children that were actually a second,
    unrelated table of contents). The judgment call of "what belongs under THIS
    narrow section" needs the reasoning pass; TOC detection and initial structure
    generation did not show this failure mode.
    """
    system = "You are a document analysis assistant. Follow instructions precisely and return only valid JSON."
    messages = [{"role": "user", "content": prompt}]
    text, _stats = _generate(_get_model("draft"), system, messages, max_tokens=4096, disable_thinking=disable_thinking)
    return text.strip()


def _call_llm_prose(prompt: str, max_tokens: int, disable_thinking: bool = True) -> str:
    """Like _call_llm but for free-form prose (not JSON) — used by summarize_document.

    disable_thinking defaults True (per-section map summaries are extraction, not
    synthesis) but the reduce step passes False to keep reasoning for combining
    section summaries into one coherent whole.
    """
    system = "You are a precise technical summarizer. Write plain prose only — no JSON, no markdown fences, no headings."
    messages = [{"role": "user", "content": prompt}]
    text, _stats = _generate(_get_model("draft"), system, messages, max_tokens=max_tokens, disable_thinking=disable_thinking)
    return text.strip()


def _parse_json_response(text: str) -> dict:
    """Parse a JSON response from the LLM, handling common formatting issues."""
    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (fences)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    return json.loads(text)


def _detect_toc(pages: list[dict]) -> dict | None:
    """Check the first pages for a table of contents via LLM.

    Returns parsed TOC structure or None if no TOC found.
    """
    from core.prompts import TREE_TOC_DETECTION_PROMPT

    scan_pages = pages[:_TOC_SCAN_PAGES]
    pages_text = "\n\n".join(page_block(p, 2000) for p in scan_pages)

    prompt = TREE_TOC_DETECTION_PROMPT.format(pages_text=pages_text)
    response = _call_llm(prompt)

    try:
        result = _parse_json_response(response)
        if result.get("has_toc") and result.get("sections"):
            return result
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Failed to parse TOC detection response: %s", e)

    return None


def _generate_structure(pages: list[dict]) -> list[dict]:
    """Generate a hierarchical structure for the document via LLM."""
    from core.prompts import TREE_STRUCTURE_GENERATION_PROMPT

    # Summarize pages for the LLM (truncate long pages to keep within context)
    pages_text = "\n\n".join(page_block(p, 1000) for p in pages)

    prompt = TREE_STRUCTURE_GENERATION_PROMPT.format(
        total_pages=len(pages),
        pages_text=pages_text,
    )
    response = _call_llm(prompt)

    try:
        result = _parse_json_response(response)
        return result.get("sections", [])
    except (json.JSONDecodeError, KeyError) as e:
        logger.error("Failed to parse structure generation response: %s", e)
        # Fallback: single-node tree covering the whole document
        return [{
            "title": "Full Document",
            "summary": "Unable to determine document structure.",
            "start_page": 1,
            "end_page": len(pages),
            "children": [],
        }]


def _subdivide_section(section: dict, pages: list[dict]) -> list[dict]:
    """Subdivide a large section into children via LLM."""
    from core.prompts import TREE_SECTION_SUBDIVISION_PROMPT

    start = section["start_page"]
    end = section["end_page"]
    page_count = end - start + 1

    # Get page texts for this section
    section_pages = [p for p in pages if start <= p["page_num"] <= end]
    pages_text = "\n\n".join(page_block(p, 1000) for p in section_pages)

    prompt = TREE_SECTION_SUBDIVISION_PROMPT.format(
        section_title=section["title"],
        start_page=start,
        end_page=end,
        page_count=page_count,
        pages_text=pages_text,
    )
    response = _call_llm(prompt, disable_thinking=False)  # see _call_llm docstring — subdivision needs the reasoning pass

    try:
        result = _parse_json_response(response)
        return result.get("subsections", [])
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Failed to subdivide section '%s': %s", section["title"], e)
        return []


def _recursively_subdivide(sections: list[dict], pages: list[dict]) -> list[dict]:
    """Walk the tree and subdivide any section exceeding the page threshold."""
    result = []
    for section in sections:
        page_span = section.get("end_page", 0) - section.get("start_page", 0) + 1

        # Recursively process existing children first
        if section.get("children"):
            section["children"] = _recursively_subdivide(section["children"], pages)
        elif page_span > _SUBDIVISION_THRESHOLD:
            # No children but too large — subdivide
            children = _subdivide_section(section, pages)
            if children:
                section["children"] = children

        result.append(section)
    return result


def build_tree_index(pdf_path: Path, progress_callback=None) -> dict:
    """Build a hierarchical tree index for a PDF document.

    Args:
        pdf_path: Path to the PDF file.
        progress_callback: Optional callable(step: str) for progress updates.

    Returns:
        The tree structure dict with keys: filename, total_pages, sections.

    Raises:
        FileNotFoundError: If the PDF doesn't exist.
        RuntimeError: If tree building fails completely.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if progress_callback:
        progress_callback("Extracting page text...")

    pages = _extract_page_texts(pdf_path)
    if not pages:
        raise RuntimeError(f"No pages found in {pdf_path.name}")

    total_pages = len(pages)
    sections = None

    # Step 1: Check for TOC
    if progress_callback:
        progress_callback("Checking for table of contents...")

    toc_result = _detect_toc(pages)
    if toc_result and toc_result.get("sections"):
        sections = toc_result["sections"]
        logger.info("Found TOC in %s with %d sections", pdf_path.name, len(sections))
    else:
        # Step 2: Generate structure from scratch
        if progress_callback:
            progress_callback("Generating document structure...")

        sections = _generate_structure(pages)

    # Sanitize page ranges regardless of source: TOC entries often only carry
    # start_page, and LLM-generated ranges can be out of order, decreasing
    # (end < start), or out of bounds. An unfixed bad range (e.g. a section
    # spanning 0 to total_pages) inflates its page_span past the subdivision
    # threshold and cascades into garbage subsections below — sanitize first.
    sections = _sanitize_page_ranges(sections, total_pages)

    # Step 3: Subdivide large sections
    if progress_callback:
        progress_callback("Refining large sections...")

    sections = _recursively_subdivide(sections, pages)

    # Build the final tree
    tree = {
        "filename": pdf_path.name,
        "total_pages": total_pages,
        "sections": sections,
    }

    # Save to disk
    out_path = _tree_index_path(pdf_path.name)
    out_path.write_text(json.dumps(tree, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved tree index for %s (%d sections)", pdf_path.name, len(sections))

    return tree


def _sanitize_page_ranges(sections: list[dict], total_pages: int, parent_end: int | None = None) -> list[dict]:
    """Validate and repair start_page/end_page on a list of sibling sections.

    Handles both TOC entries (often start_page only) and LLM-generated ranges
    (which can be missing, out of order, decreasing, or out of bounds):
    - start_page is clamped to [1, parent_end]
    - a missing/invalid end_page is inferred from the next sibling whose
      start_page is actually later (skipping ties/duplicates/garbage values)
      instead of blindly trusting list order
    - end_page is then clamped to [start_page, parent_end], so end < start
      (e.g. a "12-11" range) can no longer happen
    - children are sanitized recursively against their own section's end_page
    """
    bound = parent_end if parent_end is not None else total_pages
    n = len(sections)
    for i, section in enumerate(sections):
        start = section.get("start_page")
        if not isinstance(start, int) or start < 1:
            start = 1
        start = min(start, bound)
        section["start_page"] = start

        end = section.get("end_page")
        if not isinstance(end, int) or end < start:
            end = bound
            for later in sections[i + 1:]:
                nxt_start = later.get("start_page")
                if isinstance(nxt_start, int) and nxt_start > start:
                    end = nxt_start - 1
                    break
        end = max(start, min(end, bound))
        section["end_page"] = end

        if section.get("children"):
            section["children"] = _sanitize_page_ranges(section["children"], total_pages, end)

    return sections


def _collect_leaves(sections: list[dict], parent_path: str = "") -> list[dict]:
    """Flatten a tree into its leaf sections, each with a breadcrumb path."""
    leaves = []
    for section in sections:
        title = section.get("title", "Untitled")
        path = f"{parent_path} > {title}" if parent_path else title
        children = section.get("children") or []
        if children:
            leaves.extend(_collect_leaves(children, path))
        else:
            leaves.append({
                "path": path,
                "start_page": section.get("start_page", 1),
                "end_page": section.get("end_page", section.get("start_page", 1)),
            })
    return leaves


def has_document_summary(pdf_name: str) -> bool:
    """Check if a cached whole-document summary exists for the given PDF."""
    tree = load_tree_index(pdf_name)
    return bool(tree and tree.get("document_summary", {}).get("text"))


def get_document_summary(pdf_name: str) -> dict | None:
    """Return the cached whole-document summary dict, or None if not built."""
    tree = load_tree_index(pdf_name)
    if not tree:
        return None
    summary = tree.get("document_summary")
    return summary if summary and summary.get("text") else None


def summarize_document(pdf_path: Path, progress_callback=None) -> dict:
    """Map-reduce summary of a whole document, using its tree index's leaf sections.

    Pass 1 summarizes each leaf section on its own (bounded prompt — a leaf is at
    most _SUBDIVISION_THRESHOLD pages by construction). Pass 2 combines those
    summaries into one. Every page is read exactly once either way, so this stays
    well under context limits that a single "read the whole PDF" call would blow
    past on a local model. Requires an existing tree index (build_tree_index first).

    Returns the full tree dict with a "document_summary" key added, and persists it
    to the same tree index file so it survives restarts and is dropped when the
    tree is (delete_tree_index / re-ingest).
    """
    from core.prompts import TREE_SECTION_SUMMARY_PROMPT, TREE_DOCUMENT_SUMMARY_REDUCE_PROMPT

    pdf_path = Path(pdf_path)
    pdf_name = pdf_path.name
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    tree = load_tree_index(pdf_name)
    if not tree:
        raise RuntimeError(f"No tree index for {pdf_name} — build one first")

    leaves = _collect_leaves(tree.get("sections", []))
    if not leaves:
        raise RuntimeError(f"Tree index for {pdf_name} has no sections to summarize")

    pages_by_num = {p["page_num"]: p["text"] for p in _extract_page_texts(pdf_path)}

    total = len(leaves)
    section_summaries = []
    for i, leaf in enumerate(leaves):
        if progress_callback:
            progress_callback(i, total, f"Summarizing: {leaf['path']}")

        text = "\n\n".join(
            pages_by_num.get(p, "") for p in range(leaf["start_page"], leaf["end_page"] + 1)
        ).strip()
        if not text:
            continue

        prompt = TREE_SECTION_SUMMARY_PROMPT.format(
            section_title=leaf["path"],
            start_page=leaf["start_page"],
            end_page=leaf["end_page"],
            section_text=text,
        )
        # 4096, not a tighter budget sized for a 3-6 sentence answer: a thinking
        # model (e.g. ThinkingCap-Qwen) spends output tokens on its <think> trace
        # before the answer, and a small max_tokens can exhaust the budget on
        # reasoning alone, leaving content empty. Matches the budget the tree
        # structure/subdivision calls already use successfully for this reason.
        summary_text = _call_llm_prose(prompt, max_tokens=4096)
        if summary_text:
            section_summaries.append({"path": leaf["path"], "summary": summary_text})
        else:
            logger.warning("Empty summary for %s section %r — skipped", pdf_name, leaf["path"])

    if not section_summaries:
        raise RuntimeError(f"No section text could be extracted for {pdf_name}")

    if progress_callback:
        progress_callback(total, total, "Combining section summaries...")

    combined = "\n\n".join(f"### {s['path']}\n{s['summary']}" for s in section_summaries)
    reduce_prompt = TREE_DOCUMENT_SUMMARY_REDUCE_PROMPT.format(
        pdf_name=pdf_name,
        total_pages=tree.get("total_pages", len(pages_by_num)),
        section_summaries=combined,
    )
    # 8192, not 4096: combining ~10+ dense section summaries into flowing prose can
    # itself run past 4096 output tokens on a large document — verified truncation
    # mid-sentence on an 84-page/10-section doc at 4096 (cut off before covering
    # the last 2-3 sections at all). The map calls above stay at 4096 since each
    # is a short 3-6 sentence summary and was never observed to hit that ceiling.
    final_text = _call_llm_prose(reduce_prompt, max_tokens=8192, disable_thinking=False)
    if final_text and not final_text.rstrip().endswith((".", "!", "?", '"')):
        # Cheap truncation smell test — doesn't end on sentence punctuation, likely
        # cut off mid-sentence by hitting max_tokens (observed at 4096 before this
        # was raised to 8192; kept as a tripwire in case a large enough document
        # hits 8192 too, so the failure is visible instead of silently accepted).
        logger.warning(
            "Document summary for %s does not end in sentence-ending punctuation "
            "— likely truncated by max_tokens, not a complete summary",
            pdf_name,
        )

    tree["document_summary"] = {
        "text": final_text,
        "model": _get_model("draft"),
        "section_count": len(section_summaries),
    }
    _tree_index_path(pdf_name).write_text(
        json.dumps(tree, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return tree


def list_tree_indexed_sources() -> list[str]:
    """Return list of PDF filenames that have tree indexes."""
    if not config.TREE_INDEX_DIR.exists():
        return []
    return [
        p.name.removesuffix("_structure.json")
        for p in config.TREE_INDEX_DIR.glob("*_structure.json")
    ]
