import config
from core import prompts


def test_get_prompt_substitutes_live_paper_title(monkeypatch):
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    monkeypatch.setattr(config, "PAPER_TITLE", "First Title")
    assert '"First Title"' in prompts.get_prompt("chat_system_prompt")
    assert '"First Title"' in prompts.get_prompt("system_prompt")

    # Changing the title later must show up without a restart (the old f-string froze it).
    monkeypatch.setattr(config, "PAPER_TITLE", "Second Title")
    assert '"Second Title"' in prompts.get_prompt("chat_system_prompt")
    assert "{paper_title}" not in prompts.get_prompt("chat_system_prompt")


def test_get_prompt_substitutes_title_in_user_override_too(monkeypatch):
    monkeypatch.setattr(config, "_load_settings",
                        lambda: {"prompts": {"chat_system_prompt": "Paper: {paper_title}. Be brief."}})
    monkeypatch.setattr(config, "PAPER_TITLE", "Custom")
    assert prompts.get_prompt("chat_system_prompt") == "Paper: Custom. Be brief."


def test_get_prompt_leaves_other_placeholders_for_the_caller(monkeypatch):
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    monkeypatch.setattr(config, "PAPER_TITLE", "T")
    t = prompts.get_prompt("chat_context_template")
    assert "{context}" in t and "{question}" in t
    t.format(context="c", question="q")  # must still be formattable by the caller


def test_default_prompt_keeps_placeholder_for_the_settings_editor():
    assert "{paper_title}" in prompts.get_default_prompt("chat_system_prompt")


def _chunk(source, text, heading=""):
    return {"source_pdf": source, "text": text, "section_hint": heading,
            "page_start": 1, "page_end": 2}


def test_chat_context_labels_documents_by_letter_without_filenames():
    out = prompts.format_chunks_as_context([
        _chunk("Guidance_CRA.pdf", "one", "9.3.2 Validity"),
        _chunk("TR-03183-1.pdf", "two"),
        _chunk("Guidance_CRA.pdf", "three", "2.1 Scope"),
    ], for_chat=True)

    assert 'Excerpt 1 — Document A, section "9.3.2 Validity"' in out
    assert "Excerpt 2 — Document B\n" in out
    assert 'Excerpt 3 — Document A, section "2.1 Scope"' in out  # same doc → same letter
    assert "Guidance_CRA.pdf" not in out and "TR-03183-1.pdf" not in out
    assert "pp." not in out


def test_chat_context_still_strips_inline_source_refs():
    out = prompts.format_chunks_as_context(
        [_chunk("a.pdf", "claim [Source: a.pdf, p. 3] more")], for_chat=True)
    assert "[Source:" not in out
    assert "claim  more" in out


def test_fields_and_title_are_filled_in_one_pass_so_braces_in_the_title_are_safe(monkeypatch):
    # A "{v2}" in the title used to be re-parsed by the caller's .format() → KeyError on
    # every /api/chat. get_prompt(name, **fields) formats once; values are never re-parsed.
    monkeypatch.setattr(config, "_load_settings",
                        lambda: {"prompts": {"chat_context_template": "Paper: {paper_title}\n{context}\n{question}"}})
    monkeypatch.setattr(config, "PAPER_TITLE", "CRA toolkit {v2}")

    filled = prompts.get_prompt("chat_context_template", context="c {x}", question="q")

    assert filled == "Paper: CRA toolkit {v2}\nc {x}\nq"


def test_title_braces_are_left_alone_in_system_prompts(monkeypatch):
    # System prompts are used verbatim (no fields), so the title goes in untouched.
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    monkeypatch.setattr(config, "PAPER_TITLE", "CRA toolkit {v2}")
    assert '"CRA toolkit {v2}"' in prompts.get_prompt("chat_system_prompt")


def test_default_templates_fill_with_their_documented_fields(monkeypatch):
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    monkeypatch.setattr(config, "PAPER_TITLE", "T")
    out = prompts.get_prompt("chat_context_template", context="CTX", question="Q?")
    assert "CTX" in out and "Q?" in out and "{" not in out.replace("{{", "")


def test_non_string_title_does_not_crash_prompt_building(monkeypatch):
    # PUT /api/settings takes an untyped dict; a null title must not 500 every endpoint.
    monkeypatch.setattr(config, "_load_settings", lambda: {})
    monkeypatch.setattr(config, "PAPER_TITLE", None)
    assert 'titled ""' in prompts.get_prompt("chat_system_prompt")
    prompts.get_prompt("chat_context_template", context="c", question="q")


def test_chat_context_strips_tree_mode_page_suffix_from_section():
    # tree_search sets section_hint = 'Title (pp. N-M)'; pages are withheld in chat mode.
    out = prompts.format_chunks_as_context([_chunk("a.pdf", "t", "Methods (pp. 12-18)")], for_chat=True)
    assert 'section "Methods"' in out
    assert "pp." not in out


def test_doc_labels_continue_past_z():
    assert [prompts._doc_label(i) for i in (0, 25, 26, 27, 51, 52)] == ["A", "Z", "AA", "AB", "AZ", "BA"]


def test_chat_context_labels_27th_document_readably():
    chunks = [_chunk(f"doc{i}.pdf", "t") for i in range(27)]
    out = prompts.format_chunks_as_context(chunks, for_chat=True)
    assert "Excerpt 27 — Document AA" in out
    assert "Document [" not in out


def test_chat_context_hides_internal_section_hints():
    # wiki-mode chunks carry "wiki:<key>" and image chunks "image:<stem>" as section_hint;
    # neither is a heading and the model would echo them as pseudo-citations.
    out = prompts.format_chunks_as_context([
        _chunk("a.pdf", "one", "wiki:concepts/cyber-resilience-act"),
        _chunk("b.pdf", "two", "image:figure-3"),
        _chunk("c.pdf", "three", "3.2 Scope of the CRA"),
    ], for_chat=True)

    assert "wiki:" not in out and "image:" not in out
    assert "Excerpt 1 — Document A\n" in out
    assert 'Excerpt 3 — Document C, section "3.2 Scope of the CRA"' in out


def test_non_chat_context_unchanged_keeps_filenames_and_pages():
    out = prompts.format_chunks_as_context([_chunk("a.pdf", "x", "H")])
    assert "[Ref 1 | a.pdf, pp. 1-2] (H)" in out
