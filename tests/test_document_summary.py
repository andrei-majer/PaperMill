import json

import pytest

import config
from core import tree_index


def _make_pdf(path, pages_text):
    """Minimal real PDF with one page per string in pages_text, via reportlab."""
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path))
    for text in pages_text:
        c.drawString(72, 700, text)
        c.showPage()
    c.save()


@pytest.fixture
def two_section_doc(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    monkeypatch.setattr(config, "TREE_INDEX_DIR", tmp_path)
    pdf_path = tmp_path / "doc.pdf"
    _make_pdf(pdf_path, ["Intro page text.", "Methods page text."])
    tree = {
        "filename": "doc.pdf",
        "total_pages": 2,
        "sections": [
            {"title": "Intro", "start_page": 1, "end_page": 1, "children": []},
            {"title": "Methods", "start_page": 2, "end_page": 2, "children": []},
        ],
    }
    (tmp_path / "doc.pdf_structure.json").write_text(json.dumps(tree), encoding="utf-8")
    return pdf_path


def test_collect_leaves_flattens_nested_tree_with_breadcrumbs():
    sections = [
        {"title": "A", "start_page": 1, "end_page": 5, "children": [
            {"title": "A.1", "start_page": 1, "end_page": 2, "children": []},
            {"title": "A.2", "start_page": 3, "end_page": 5, "children": []},
        ]},
        {"title": "B", "start_page": 6, "end_page": 6, "children": []},
    ]
    leaves = tree_index._collect_leaves(sections)
    assert [l["path"] for l in leaves] == ["A > A.1", "A > A.2", "B"]
    # The parent "A" itself must not appear — only leaves are summarized.
    assert all(l["path"] != "A" for l in leaves)


def test_summarize_document_calls_llm_once_per_leaf_plus_one_reduce(two_section_doc, monkeypatch):
    calls = []

    def fake_prose(prompt, max_tokens, disable_thinking=True):
        calls.append((prompt, disable_thinking))
        if "Intro page text" in prompt:
            return "Intro summary."
        if "Methods page text" in prompt:
            return "Methods summary."
        return "Combined summary."

    monkeypatch.setattr(tree_index, "_call_llm_prose", fake_prose)
    result = tree_index.summarize_document(two_section_doc)

    assert len(calls) == 3  # 2 leaves (map) + 1 reduce
    assert result["document_summary"]["text"] == "Combined summary."
    assert result["document_summary"]["section_count"] == 2
    # Map calls (pure extraction) skip thinking; the reduce call (synthesis) keeps it.
    assert [dt for _, dt in calls] == [True, True, False]


def test_summarize_document_persists_to_the_tree_index_file(two_section_doc, monkeypatch):
    monkeypatch.setattr(tree_index, "_call_llm_prose", lambda p, max_tokens, disable_thinking=True: "x")
    tree_index.summarize_document(two_section_doc)

    reloaded = tree_index.load_tree_index("doc.pdf")
    assert reloaded["document_summary"]["text"] == "x"
    assert tree_index.has_document_summary("doc.pdf") is True
    assert tree_index.get_document_summary("doc.pdf")["text"] == "x"


def test_summarize_document_requires_a_tree_index(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    monkeypatch.setattr(config, "TREE_INDEX_DIR", tmp_path)
    pdf_path = tmp_path / "no_tree.pdf"
    _make_pdf(pdf_path, ["Some text."])
    with pytest.raises(RuntimeError, match="build one first"):
        tree_index.summarize_document(pdf_path)


def test_summarize_document_warns_when_reduce_output_looks_truncated(two_section_doc, monkeypatch, caplog):
    # Reproduces the observed bug: reduce output cut off mid-sentence (no trailing
    # punctuation) because max_tokens was too small for a large document.
    monkeypatch.setattr(tree_index, "_call_llm_prose",
                         lambda p, max_tokens, disable_thinking=True: "This trails off mid")
    with caplog.at_level("WARNING"):
        tree_index.summarize_document(two_section_doc)
    assert any("likely truncated" in r.message for r in caplog.records)


def test_summarize_document_no_warning_for_complete_summary(two_section_doc, monkeypatch, caplog):
    monkeypatch.setattr(tree_index, "_call_llm_prose",
                         lambda p, max_tokens, disable_thinking=True: "This is complete.")
    with caplog.at_level("WARNING"):
        tree_index.summarize_document(two_section_doc)
    assert not any("likely truncated" in r.message for r in caplog.records)


def test_has_and_get_document_summary_when_none_built(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TREE_INDEX_DIR", tmp_path)
    tree = {"filename": "d.pdf", "total_pages": 1, "sections": [{"title": "A", "start_page": 1, "end_page": 1}]}
    (tmp_path / "d.pdf_structure.json").write_text(json.dumps(tree), encoding="utf-8")
    assert tree_index.has_document_summary("d.pdf") is False
    assert tree_index.get_document_summary("d.pdf") is None
