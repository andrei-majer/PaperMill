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
    monkeypatch.setattr(wiki_compile, "_load_doc_text", lambda n: "page text")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: (_VALID, None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    result = wiki_compile.extract_doc("a.pdf")

    assert result["pdf_name"] == "a.pdf"
    assert result["concepts"][0]["snippet"] == "self-attention"
    assert result["concepts"][0]["pages"] == [3]
    assert (tmp_path / "a.pdf_extract.json").exists()


def test_extract_doc_handles_malformed_json(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text", lambda n: "page text")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("not json", None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    assert wiki_compile.extract_doc("a.pdf") is None


def test_parse_json_strips_fences():
    assert wiki_compile._parse_json('```json\n{"a": 1}\n```') == {"a": 1}
