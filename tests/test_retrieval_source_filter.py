from core.retrieval import _source_clause


def test_source_clause_none():
    assert _source_clause(None) is None
    assert _source_clause([]) is None
    assert _source_clause("") is None


def test_source_clause_string():
    assert _source_clause("a.pdf") == "source_pdf = 'a.pdf'"


def test_source_clause_list():
    assert _source_clause(["a.pdf", "b.pdf"]) == "source_pdf IN ('a.pdf', 'b.pdf')"


def test_source_clause_escapes_quotes():
    assert _source_clause("O'Brien.pdf") == "source_pdf = 'O''Brien.pdf'"


def test_source_clause_escapes_quotes_in_list():
    assert _source_clause(["O'Brien.pdf", "b.pdf"]) == "source_pdf IN ('O''Brien.pdf', 'b.pdf')"
