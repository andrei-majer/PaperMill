from core import prompts


def test_extraction_prompt_has_placeholders():
    p = prompts.WIKI_EXTRACTION_PROMPT
    assert "{pdf_name}" in p and "{pages_text}" in p
    assert "snippet" in p and "pages" in p


def test_canonicalize_prompt_has_placeholders():
    p = prompts.WIKI_CANONICALIZE_PROMPT
    assert "{candidate}" in p and "{existing}" in p


def test_page_prompts_have_placeholders():
    assert "{name}" in prompts.WIKI_CONCEPT_PAGE_PROMPT
    assert "{claims}" in prompts.WIKI_CONCEPT_PAGE_PROMPT
    assert "{name}" in prompts.WIKI_ENTITY_PAGE_PROMPT
    assert "{pairs}" in prompts.WIKI_CONTRADICTION_PROMPT
