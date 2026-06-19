"""Integration test: _write_page ↔ _page_provenance round-trip (no mocking of the seam)."""

import config
from core import wiki_compile
from core import wiki_retrieval


def test_write_parse_roundtrip_multiline_snippet(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path)

    provenance = [
        {
            "source_pdf": "paper.pdf",
            "pages": [3, 5],
            "snippet": "This snippet\nspans multiple\nlines and has  extra  spaces",
        }
    ]

    page_path = tmp_path / "x.md"
    wiki_compile._write_page(page_path, "X", "Body text.", provenance)

    items = wiki_retrieval._page_provenance("concepts/x")

    assert len(items) == 1
    item = items[0]
    assert item["source_pdf"] == "paper.pdf"
    assert item["page_start"] == 3
    assert item["page_end"] == 5
    # Newlines and extra whitespace collapsed to single-line
    assert item["snippet"] == "This snippet spans multiple lines and has extra spaces"
