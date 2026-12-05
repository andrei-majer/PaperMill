"""Wiki Search — selects compiled wiki pages and expands them into source-resolved chunks.

Citations always resolve to the underlying source PDF (never the wiki page itself).
Returns chunks in the same shape as core/retrieval.py and core/tree_retrieval.py.
"""

import json
import logging
import re

import config
from core import tracing
from core.generation import _generate, _get_model
from core import wiki_manifest as wm
from core.tree_retrieval import _safety_scan

logger = logging.getLogger(__name__)

_SOURCE_RE = re.compile(r"-\s*\[\[doc:(?P<pdf>[^\]]+)\]\]\s*(?:pp\.\s*(?P<a>\d+)-(?P<b>\d+))?")
_SNIPPET_RE = re.compile(r"^\s*>\s?(.*)$")
_WORD_RE = re.compile(r"[a-z0-9]+")

# Above this many pages, sending every title to the LLM selector on every query gets
# expensive and eventually won't fit the prompt. Below it, behavior is unchanged from
# before this existed (the full listing, same as always).
_CANDIDATE_LIMIT = 40
_SEED_COUNT = 10


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall((text or "").lower()))


def _build_edges(manifest: dict) -> dict[str, set[str]]:
    """Pages that share a source document are linked. Reuses the doc -> slug
    contributions already recorded by wiki_manifest.set_doc_contributions for
    canonicalization — no extra extraction or storage needed.
    """
    edges: dict[str, set[str]] = {}
    pages = manifest.get("pages", {})
    for contrib in manifest.get("docs", {}).values():
        keys = [k for k in
                [f"concepts/{s}" for s in contrib.get("concepts", [])] +
                [f"entities/{s}" for s in contrib.get("entities", [])]
                if k in pages]
        for a in keys:
            for b in keys:
                if a != b:
                    edges.setdefault(a, set()).add(b)
    return edges


def _select_candidates(query: str, manifest: dict) -> dict:
    """Narrow the page listing sent to the LLM selector once the wiki grows past
    _CANDIDATE_LIMIT pages: a cheap keyword match seeds the search, then one hop
    over the source-overlap graph pulls in related pages the keywords missed —
    the same graph-expansion idea llm_wiki uses for retrieval, built from data
    PaperMill already computes (see _build_edges).
    """
    pages = manifest.get("pages", {})
    if len(pages) <= _CANDIDATE_LIMIT:
        return pages

    q_tokens = _tokenize(query)
    ranked = sorted(pages, key=lambda k: len(q_tokens & _tokenize(pages[k].get("title", ""))), reverse=True)
    seeds = [k for k in ranked[:_SEED_COUNT] if q_tokens & _tokenize(pages[k].get("title", ""))] or ranked[:_SEED_COUNT]

    edges = _build_edges(manifest)
    candidates = set(seeds)
    for k in seeds:
        candidates |= edges.get(k, set())
    if len(candidates) > _CANDIDATE_LIMIT:
        rank = {k: i for i, k in enumerate(ranked)}
        candidates = set(sorted(candidates, key=lambda k: rank[k])[:_CANDIDATE_LIMIT])
    return {k: pages[k] for k in candidates}


def _page_path(page_key: str):
    kind, slug = page_key.split("/", 1)
    base = config.WIKI_CONCEPTS_DIR if kind == "concepts" else config.WIKI_ENTITIES_DIR
    return base / f"{slug}.md"


def _page_provenance(page_key: str) -> list[dict]:
    path = _page_path(page_key)
    if not path.exists():
        return []
    items = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = _SOURCE_RE.match(line.strip())
        if not m:
            continue
        snippet = ""
        if i + 1 < len(lines):
            sm = _SNIPPET_RE.match(lines[i + 1])
            if sm:
                snippet = sm.group(1)
        a = int(m.group("a")) if m.group("a") else 1
        b = int(m.group("b")) if m.group("b") else a
        items.append({"source_pdf": m.group("pdf"), "page_start": a, "page_end": b, "snippet": snippet})
    return items


def wiki_search(query: str, source_filter: str | None = None) -> list[dict]:
    """Wiki retrieval; see _wiki_search_impl. Adds a metadata-only `retrieve` span."""
    if tracing.current() is None:
        return _wiki_search_impl(query, source_filter)
    with tracing.step("retrieve", source_filter_count=1 if source_filter else 0) as sp:
        out = _wiki_search_impl(query, source_filter)
        sp.set(n_chunks=len(out), chunks=tracing.chunk_meta(out, "wiki"))
        return out


def _wiki_search_impl(query: str, source_filter: str | None = None) -> list[dict]:
    manifest = wm.load_manifest()
    pages = manifest.get("pages", {})
    if not pages:
        return []
    candidates = _select_candidates(query, manifest)

    listing = "\n".join(f"- {key}: {meta.get('title', '')}" for key, meta in candidates.items())
    prompt = (f"Query: {query}\n\nWiki pages:\n{listing}\n\n"
              'Return ONLY JSON {"slugs": ["kind/slug", ...]} listing the most relevant pages (max 4).')
    # Pick-from-a-list classification, 256-token budget: with thinking on, a reasoning
    # model (deepseek-v4-flash) spent the whole budget reasoning and returned "" —
    # wiki mode then answered "no reference material" for pages that existed.
    text, _ = _generate(_get_model("draft"),
                        "You select relevant wiki pages. Return only valid JSON.",
                        [{"role": "user", "content": prompt}], max_tokens=256,
                        disable_thinking=True)
    try:
        t = text.strip()
        if t.startswith("```"):
            t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("```"))
        selected = json.loads(t).get("slugs", [])
    except json.JSONDecodeError:
        logger.warning("Wiki selection parse failure")
        return []

    chunks = []
    idx = 0
    for key in selected:
        if key not in pages:
            continue
        for prov in _page_provenance(key):
            if source_filter and prov["source_pdf"] != source_filter:
                continue
            if not prov["snippet"].strip():
                continue
            chunks.append({
                "text": prov["snippet"],
                "source_pdf": prov["source_pdf"],
                "page_start": prov["page_start"],
                "page_end": prov["page_end"],
                "section_hint": f"wiki:{key}",
                "chunk_index": idx,
            })
            idx += 1

    return _safety_scan(chunks, query)
