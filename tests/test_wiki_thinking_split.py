import json

import config
from core import wiki_compile


def test_canonicalize_disables_thinking(monkeypatch):
    # Seen live on deepseek-v4-pro: with thinking on, the 128-token budget was spent
    # entirely on reasoning, the reply was "", and every near-duplicate registered as NEW.
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append((max_tokens, disable_thinking))
        return json.dumps({"match": "cra"}), None

    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    manifest = {"concepts": {"cra": {"canonical_name": "Cyber Resilience Act", "aliases": []}},
                "entities": {}, "pages": {}, "docs": {}}

    slug = wiki_compile._canonicalize_one(manifest, "concepts", "CRA regulation", "cra-regulation")

    assert slug == "cra"  # the LLM match was honoured, not registered as a new slug
    assert calls == [(128, True)]


def test_contradiction_detection_disables_thinking(tmp_path, monkeypatch):
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append(disable_thinking)
        return json.dumps({"conflicts": []}), None

    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(config, "WIKI_CONTRADICTIONS_PATH", tmp_path / "contradictions.md")
    items = {"support-period": [
        {"_pdf": "a.pdf", "stance": "five years"},
        {"_pdf": "b.pdf", "stance": "ten years"},
    ]}

    wiki_compile._build_contradictions(items, {})

    assert calls == [True]


def test_wiki_page_selection_disables_thinking(monkeypatch):
    # Seen live: 256-token selection call returned "" on deepseek-v4-flash, so wiki-mode
    # chat said "no reference material" although the page existed.
    from core import wiki_retrieval
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append((max_tokens, disable_thinking))
        return json.dumps({"slugs": []}), None

    monkeypatch.setattr(wiki_retrieval, "_generate", fake_generate)
    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval.wm, "load_manifest",
                        lambda: {"pages": {"concepts/x": {"title": "X"}}})

    assert wiki_retrieval.wiki_search("anything") == []
    assert calls == [(256, True)]


def test_page_writing_keeps_thinking_on_with_a_trace_sized_budget(tmp_path, monkeypatch):
    # Page bodies are synthesis, so thinking stays ON; the budget must leave room for the
    # trace — 2048 produced empty pages on deepseek-v4-pro. Captured at the call site.
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path / "_ex")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    monkeypatch.setattr(config, "WIKI_ENTITIES_DIR", tmp_path / "entities")
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "WIKI_CONTRADICTIONS_PATH", tmp_path / "contradictions.md")
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_MIN_SOURCES", 2)
    for d in ("_ex", "concepts", "entities", "docs"):
        (tmp_path / d).mkdir()
    for pdf in ("a.pdf", "b.pdf"):
        ex = {"pdf_name": pdf, "rules_version": "1", "entities": [], "summary": "", "contradiction_candidates": [],
              "concepts": [{"name": "X", "raw_slug": "x", "claim": "c", "snippet": "s", "pages": [1]}]}
        (tmp_path / "_ex" / f"{pdf}_extract.json").write_text(json.dumps(ex), encoding="utf-8")
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "x")
    monkeypatch.setattr(wiki_compile, "_context_limit_tokens", lambda: 65536)
    monkeypatch.setattr(wiki_compile, "output_budget",
                        lambda preferred, minimum=2048: max(minimum, min(preferred, 65536 // 4)))
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append((max_tokens, disable_thinking))
        return "body", None
    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)

    wiki_compile.build_wiki()

    assert (8192, False) in calls  # the page-writing call
