import json
import config
from core import wiki_compile


_VALID = json.dumps({
    "concepts": [{"name": "Transformers", "raw_slug": "transformers",
                  "claim": "uses attention", "snippet": "self-attention", "pages": [3]}],
    "entities": [{"name": "BERT", "type": "model", "raw_slug": "bert",
                  "mention": "baseline", "snippet": "BERT baseline", "pages": [4]}],
    "summary": "A paper about attention.",
    "contradiction_candidates": [],
})


def test_extract_doc_caches_and_carries_snippets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 5, "page text")])
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: (_VALID, None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    result = wiki_compile.extract_doc("a.pdf")

    assert result["pdf_name"] == "a.pdf"
    assert result["concepts"][0]["snippet"] == "self-attention"
    assert result["concepts"][0]["pages"] == [3]
    assert result["summary"] == "A paper about attention."  # single chunk: no page-range label
    assert (tmp_path / "a.pdf_extract.json").exists()


def test_extract_doc_passes_disable_thinking(tmp_path, monkeypatch):
    # Verbatim-snippet extraction, not synthesis — same category as TOC detection.
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 1, "page text")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    captured = {}

    def fake_generate(*a, **k):
        captured.update(k)
        return _VALID, None
    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)

    wiki_compile.extract_doc("a.pdf")

    assert captured.get("disable_thinking") is True


def test_extract_doc_merges_multiple_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks",
                         lambda n: [(1, 10, "chunk one"), (11, 20, "chunk two")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    responses = {
        "chunk one": json.dumps({
            "concepts": [{"name": "A", "raw_slug": "a", "claim": "x", "snippet": "s1", "pages": [3]}],
            "entities": [], "summary": "First part.", "contradiction_candidates": [],
        }),
        "chunk two": json.dumps({
            "concepts": [{"name": "B", "raw_slug": "b", "claim": "y", "snippet": "s2", "pages": [15]}],
            "entities": [], "summary": "Second part.", "contradiction_candidates": [],
        }),
    }

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        text = messages[0]["content"]
        for marker, resp in responses.items():
            if marker in text:
                return resp, None
        raise AssertionError("unexpected prompt")
    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)

    result = wiki_compile.extract_doc("a.pdf")

    assert [c["raw_slug"] for c in result["concepts"]] == ["a", "b"]  # both chunks' concepts present
    # Range label on its own line: a summary starting "## ..." must stay at column 0.
    assert "(pp. 1-10)\n\nFirst part." in result["summary"]
    assert "(pp. 11-20)\n\nSecond part." in result["summary"]


def test_extract_doc_skips_unparsable_chunk_but_keeps_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks",
                         lambda n: [(1, 10, "good"), (11, 20, "bad")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        return (_VALID, None) if "good" in messages[0]["content"] else ("not json", None)
    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)

    result = wiki_compile.extract_doc("a.pdf")

    assert result is not None
    assert result["concepts"][0]["snippet"] == "self-attention"


def test_extract_doc_tolerates_null_fields_in_valid_json(tmp_path, monkeypatch):
    # "summary": null (common on tables-only page ranges) used to raise AttributeError
    # and abort the whole compile; the chunk's other fields must still be kept.
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 5, "page text")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    resp = json.dumps({
        "concepts": [{"name": "A", "raw_slug": "a", "claim": "x", "snippet": "s1", "pages": [3]}],
        "entities": None, "summary": None, "contradiction_candidates": None,
    })
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: (resp, None))

    result = wiki_compile.extract_doc("a.pdf")

    assert result["concepts"][0]["raw_slug"] == "a"
    assert result["entities"] == [] and result["summary"] == ""


def test_extract_doc_rejects_non_object_json(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 1, "page text")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ('["a list"]', None))

    assert wiki_compile.extract_doc("a.pdf") is None


def test_extract_doc_marks_partial_result_for_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks",
                        lambda n: [(1, 20, "good"), (21, 40, "bad")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        return (_VALID, None) if "good" in messages[0]["content"] else ("not json", None)
    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)

    result = wiki_compile.extract_doc("a.pdf")

    assert result["incomplete_ranges"] == [[21, 40]]
    cached = json.loads((tmp_path / "a.pdf_extract.json").read_text(encoding="utf-8"))
    assert cached["incomplete_ranges"] == [[21, 40]]  # persisted, so _needs_extraction sees it


def test_extract_doc_caches_a_valid_but_empty_extraction(tmp_path, monkeypatch):
    # Cover sheet / references-only PDF: the model legitimately finds nothing. Caching it
    # stops compile_all from re-spending the call on every run forever.
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 2, "refs")])
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    empty = json.dumps({"concepts": [], "entities": [], "summary": "", "contradiction_candidates": []})
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: (empty, None))

    result = wiki_compile.extract_doc("a.pdf")

    assert result is not None and result["concepts"] == []
    assert (tmp_path / "a.pdf_extract.json").exists()
    monkeypatch.setattr(wiki_compile, "load_rules_version", lambda: result["rules_version"])
    assert wiki_compile._needs_extraction("a.pdf") is False


def test_extract_doc_retry_resends_only_the_incomplete_ranges(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "load_rules_version", lambda: "1.0")
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks",
                        lambda n: [(1, 20, "good"), (21, 40, "flaky")])
    prior = {"pdf_name": "a.pdf", "rules_version": "1.0",
             "concepts": [{"name": "A", "raw_slug": "a", "snippet": "s1", "pages": [3]}],
             "entities": [], "summary": "(pp. 1-20)\n\nFirst part.", "contradiction_candidates": [],
             "incomplete_ranges": [[21, 40]], "incomplete_attempts": 1}
    (tmp_path / "a.pdf_extract.json").write_text(json.dumps(prior), encoding="utf-8")

    sent = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        sent.append(messages[0]["content"])
        return json.dumps({"concepts": [{"name": "B", "raw_slug": "b", "snippet": "s2", "pages": [30]}],
                           "entities": [], "summary": "Second part.", "contradiction_candidates": []}), None
    monkeypatch.setattr(wiki_compile, "_generate", fake_generate)

    result = wiki_compile.extract_doc("a.pdf")

    assert len(sent) == 1 and "flaky" in sent[0] and "good" not in sent[0]  # pages 1-20 NOT re-sent
    assert [c["raw_slug"] for c in result["concepts"]] == ["a", "b"]  # cached + new, merged
    assert "First part." in result["summary"] and "(pp. 21-40)\n\nSecond part." in result["summary"]
    assert "incomplete_ranges" not in result  # complete now


def test_extract_doc_gives_up_on_a_chunk_after_max_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "load_rules_version", lambda: "1.0")
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks",
                        lambda n: [(1, 20, "good"), (21, 40, "bad")])
    prior = {"pdf_name": "a.pdf", "rules_version": "1.0", "concepts": [], "entities": [],
             "summary": "", "contradiction_candidates": [],
             "incomplete_ranges": [[21, 40]], "incomplete_attempts": wiki_compile._WIKI_EXTRACT_MAX_ATTEMPTS - 1}
    (tmp_path / "a.pdf_extract.json").write_text(json.dumps(prior), encoding="utf-8")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("still not json", None))

    result = wiki_compile.extract_doc("a.pdf")

    assert result is not None
    assert "incomplete_ranges" not in result  # cached without the range; no more retries
    assert wiki_compile._needs_extraction("a.pdf") is False


def test_extract_doc_complete_result_has_no_incomplete_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 5, "page text")])
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: (_VALID, None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    assert "incomplete_ranges" not in wiki_compile.extract_doc("a.pdf")


def test_extract_doc_handles_malformed_json(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text_chunks", lambda n: [(1, 1, "page text")])
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("not json", None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    assert wiki_compile.extract_doc("a.pdf") is None


def test_parse_json_strips_fences():
    assert wiki_compile._parse_json('```json\n{"a": 1}\n```') == {"a": 1}
