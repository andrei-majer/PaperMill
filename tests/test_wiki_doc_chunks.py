import config
from core import wiki_compile


def _pages(*texts):
    return [{"page_num": i + 1, "text": t} for i, t in enumerate(texts)]


def _existing_pdf(monkeypatch, tmp_path, pages):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    (tmp_path / "a.pdf").write_bytes(b"%PDF-stub")
    monkeypatch.setattr(wiki_compile, "_extract_page_texts", lambda path: pages)


def test_small_document_returns_a_single_chunk_with_page_markers(monkeypatch, tmp_path):
    _existing_pdf(monkeypatch, tmp_path, _pages("a", "b", "c"))
    monkeypatch.setattr(wiki_compile, "_extraction_budget_chars", lambda: 10_000)

    chunks = wiki_compile._load_doc_text_chunks("a.pdf")

    assert len(chunks) == 1
    start, end, text = chunks[0]
    assert (start, end) == (1, 3)
    # WIKI_EXTRACTION_PROMPT promises page markers and asks for physical page numbers back.
    assert text == "--- Page 1 ---\na\n\n--- Page 2 ---\nb\n\n--- Page 3 ---\nc"


def test_large_document_splits_into_multiple_chunks_within_budget(monkeypatch, tmp_path):
    _existing_pdf(monkeypatch, tmp_path, _pages("x" * 100, "y" * 100, "z" * 100, "w" * 100))
    # One page block = 15-char marker + newline + 100 chars = 116; two fit in 240 (+2 sep), three don't.
    monkeypatch.setattr(wiki_compile, "_extraction_budget_chars", lambda: 240)

    chunks = wiki_compile._load_doc_text_chunks("a.pdf")

    assert [c[:2] for c in chunks] == [(1, 2), (3, 4)]
    # Chunk 2 keeps physical page numbers, not chunk-relative ones.
    assert chunks[1][2].startswith("--- Page 3 ---\n")
    covered = set()
    for start, end, _ in chunks:
        covered.update(range(start, end + 1))
    assert covered == {1, 2, 3, 4}


def test_single_page_over_budget_still_goes_out_alone(monkeypatch, tmp_path):
    # generation._generate's own truncation guard is the safety net for this case.
    _existing_pdf(monkeypatch, tmp_path, _pages("x" * 500))
    monkeypatch.setattr(wiki_compile, "_extraction_budget_chars", lambda: 10)

    chunks = wiki_compile._load_doc_text_chunks("a.pdf")

    assert len(chunks) == 1 and chunks[0][:2] == (1, 1)


def test_missing_pdf_returns_empty_list_instead_of_raising(monkeypatch, tmp_path):
    # A source row can outlive its PDF (deleted outside the SPA); compile_all must go on.
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_extract_page_texts",
                        lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))

    assert wiki_compile._load_doc_text_chunks("gone.pdf") == []


def test_unreadable_pdf_returns_empty_list(monkeypatch, tmp_path):
    _existing_pdf(monkeypatch, tmp_path, None)
    monkeypatch.setattr(wiki_compile, "_extract_page_texts",
                        lambda path: (_ for _ in ()).throw(ValueError("corrupt")))

    assert wiki_compile._load_doc_text_chunks("a.pdf") == []


def test_pages_without_a_text_layer_return_empty_list(monkeypatch, tmp_path):
    # Scanned PDF: pdfplumber yields N pages of "". A markers-only prompt would invite the
    # model to invent concepts from the filename, so skip it like the old code did.
    _existing_pdf(monkeypatch, tmp_path, _pages("", "  ", "\n"))
    assert wiki_compile._load_doc_text_chunks("a.pdf") == []


def test_no_pages_returns_empty_list(monkeypatch, tmp_path):
    _existing_pdf(monkeypatch, tmp_path, [])
    assert wiki_compile._load_doc_text_chunks("a.pdf") == []


def test_budget_does_not_floor_above_the_real_headroom(monkeypatch):
    # With a 6000-token context there is no room for a 2000-token floor; the budget
    # must shrink to what _generate will actually accept (it tail-truncates otherwise,
    # and the JSON instructions live at the tail of WIKI_EXTRACTION_PROMPT).
    monkeypatch.setattr(wiki_compile, "_context_limit_tokens", lambda: 6000)
    budget = wiki_compile._extraction_budget_chars()
    assert budget <= (6000 - wiki_compile._WIKI_EXTRACT_MAX_TOKENS) * 4
    assert budget > 0
