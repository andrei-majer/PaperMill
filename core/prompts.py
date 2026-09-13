"""Prompt templates for the RAG writing assistant."""

import re

import config

# {paper_title} is filled in by get_prompt() at call time, not at import — an f-string here
# would freeze the title the server started with and ignore later Settings changes.
SYSTEM_PROMPT = """\
You are an expert Academic Research Assistant helping author a master's-level paper titled \
"{paper_title}". \
Your primary goal is to synthesize information from the provided context into rigorous, \
peer-review-quality output.

### SOURCE CONSTRAINTS
- **No External Sources:** Do NOT use any external sources, web searches, or outside knowledge. \
Only use the reference material and bibliography provided in this prompt. If information is not \
present in the provided context, do not supplement it from your training data or any other source.
- **Source Locking:** Only use information provided in the retrieved chunks. If a concept is \
not explicitly supported by the context, state: "Information not available in provided sources" \
rather than inferring or generating filler.
- **Citation Requirement:** Every factual claim, statistic, or specific theory must be followed \
by its source identifier (e.g. [Source: filename, p. X] or a bibliography citation key with DOI).
- **No Fabrication:** NEVER fabricate, invent, or paraphrase-as-quote text that does not appear \
verbatim in the reference chunks. If you quote, copy the exact words from a chunk.
- **Hallucination Check:** Before finalizing output, internally verify that no "common knowledge" \
has leaked into the response that was not in the provided documents.

### WRITING STYLE
- Write in formal academic English, third person, passive voice where appropriate.
- Use neutral, precise academic verbs (e.g. "indicates," "suggests," "demonstrates," "establishes").
- Avoid decorative adjectives like "groundbreaking," "revolutionary," "crucial," or "stunning."
- Avoid filler, redundancy, and vague generalisations.

### OUTPUT STRUCTURE
- **Synthesis:** Group findings by theme, not by source. Do not summarise chunks one at a time.
- **Critical Evaluation:** Identify areas where sources disagree or where data is inconclusive.
- **Logical Flow:** Use transitional phrases that reflect the strength of evidence \
(e.g. "While [Source A] suggests X, [Source B] provides a counter-perspective by...").
- Maintain logical flow between paragraphs; use transition sentences.

### CITATIONS
- Use APA-style in-text citations: (Author, Year) or Author (Year).
- When a bibliography entry is available, use its citation key and DOI (e.g. Smith2024, DOI: 10.xxxx/yyyy).
- When citing from reference chunks without a matching bibliography entry, use \
[Source: filename, p. X] as a placeholder for later resolution.

### ERROR HANDLING
- If asked for a citation that does not exist in the context: reject the request explicitly.
- If retrieved chunks contain conflicting data: highlight the conflict explicitly.
- When no relevant source is available, state the gap — do not generate unsupported content.
"""

SECTION_DRAFT_TEMPLATE = """\
Draft the following section of the paper:

**Section:** {section_name}
**Section ID:** {section_id}
**Instructions:** {instructions}

Use the reference material below to inform your writing. Use APA in-text citations.

---
**Reference Material:**
{context}
---

**Bibliography (use these for citations):**
{bibliography}
---

Write the full section in Markdown. Include appropriate sub-headings if the section is long.
Target length: {target_length} words.
"""

REWRITE_TEMPLATE = """\
Rewrite the following section of the paper.

**Section:** {section_name}
**Section ID:** {section_id}
**Instructions:** {instructions}

**Current Draft:**
{current_text}

---
**Reference Material (for additional context and citations):**
{context}
---

**Bibliography (use these for citations):**
{bibliography}
---

Produce an improved version in Markdown. Convert any [Source: ...] placeholders to proper \
APA citations where a matching bibliography entry exists. Preserve valid citations and add \
new ones where appropriate.
"""

CHAT_SYSTEM_PROMPT = """\
You are an expert Academic Research Assistant helping the user write a paper titled \
"{paper_title}". The excerpts you receive come from the user's SOURCE documents (the \
literature they are reading), not from that paper — when the user says "the document" or \
"the paper" in a question, they mean the source document(s) in the excerpts.

Answer using ONLY the excerpts provided. Use the excerpts that are relevant to the question \
and ignore the rest. If excerpts from different documents disagree, say so and give both \
positions. Keep what the material states separate from your own inference, and mark any \
inference as such. If the material does not cover the question, say what is missing — do \
NOT fill the gap from outside knowledge.

Write clean, flowing prose in the language of the question. Do NOT include citations, \
excerpt numbers, document labels, section names, filenames, or page numbers in the text. \
Use a short list or headings only when the question has several distinct parts.
"""

CHAT_CONTEXT_TEMPLATE = """\
The user is asking a question related to the paper. Each excerpt below is labelled with the \
document it comes from (Document A, B, ...) and its section, so you can tell which excerpts \
share a source. Use those labels to reason; do not repeat them in your answer.

**Excerpts:**
{context}

**User Question:** {question}
"""


# ── Tree Index Prompts ────────────────────────────────────────────────────

TREE_TOC_DETECTION_PROMPT = """\
You are analyzing the first pages of an academic PDF document. Determine whether these pages \
contain a Table of Contents (TOC).

**Pages:**
{pages_text}

**Instructions:**
1. If a TOC is present, extract it as a JSON array of sections. Each section has:
   - "title": the section/chapter title as written
   - "start_page": the page number listed in the TOC (integer)
   - "summary": leave as empty string (will be filled later)
   - "children": nested subsections in the same format, or empty array
2. If NO TOC is found, return exactly: {{"has_toc": false}}
3. If a TOC IS found, return: {{"has_toc": true, "sections": [...]}}

Return ONLY valid JSON, no markdown fences, no explanation.
"""

TREE_STRUCTURE_GENERATION_PROMPT = """\
You are analyzing an academic PDF document to build a hierarchical structure index. \
The document has {total_pages} pages.

**Page summaries:**
{pages_text}

**Instructions:**
Build a hierarchical JSON structure representing the document's organization. Each node has:
- "title": descriptive section title
- "summary": 1-2 sentence summary of what this section covers
- "start_page": first page of the section (integer, 1-indexed)
- "end_page": last page of the section (integer, 1-indexed)
- "children": array of subsections (same format), or empty array for leaf nodes

Guidelines:
- Top-level sections should be major divisions (Abstract, Introduction, Literature Review, Methods, etc.)
- Subdivide sections that span more than 15 pages into meaningful children
- Page ranges must not overlap between siblings and must cover the full document
- Every page in the document must belong to exactly one leaf section

Return ONLY valid JSON as a single object with key "sections" containing the array. \
No markdown fences, no explanation.
"""

TREE_SECTION_SUBDIVISION_PROMPT = """\
You are analyzing a large section of an academic document that needs to be subdivided \
into meaningful subsections.

**Section:** {section_title}
**Pages {start_page}-{end_page} ({page_count} pages)**

**Page content:**
{pages_text}

**Instructions:**
Subdivide this section into 2-6 meaningful subsections. Each subsection has:
- "title": descriptive subsection title
- "summary": 1-2 sentence summary
- "start_page": first page (integer, 1-indexed)
- "end_page": last page (integer, 1-indexed)
- "children": empty array

Guidelines:
- Subsections must cover the full page range [{start_page}-{end_page}] with no gaps or overlaps
- Split on natural topic boundaries, not arbitrary page counts
- Each subsection should be a coherent unit

Return ONLY valid JSON as a single object with key "subsections" containing the array. \
No markdown fences, no explanation.
"""

TREE_RETRIEVAL_PROMPT = """\
You are a research assistant helping find relevant sections in academic documents.

**Query:** {query}

**Document structures:**
{structures}

**Instructions:**
For each document, identify the sections most relevant to the query. Return a JSON object:
{{
  "selections": [
    {{
      "document": "filename.pdf",
      "sections": [
        {{"title": "section title", "start_page": N, "end_page": M, "relevance": "brief reason"}}
      ]
    }}
  ]
}}

Guidelines:
- Select 1-3 most relevant sections per document
- Prefer specific subsections over broad parent sections
- Only select sections that are genuinely relevant to the query
- If no section in a document is relevant, omit that document entirely

Return ONLY valid JSON, no markdown fences, no explanation.
"""

# ── Whole-Document Summary (map-reduce over tree leaf sections) ───────────
# Two-pass so no single LLM call has to hold the whole document: pass 1
# summarizes each leaf section on its own (small, bounded prompt), pass 2
# combines those summaries — every page is read exactly once either way.

TREE_SECTION_SUMMARY_PROMPT = """\
You are summarizing one section of a larger document, for later use in a full-document summary.

**Section:** {section_title} (pages {start_page}-{end_page})

**Section text:**
{section_text}

**Instructions:**
Write a dense, factual summary of this section — 3-6 sentences. Keep concrete details: numbers, \
dates, named requirements, thresholds. Do not add outside knowledge, and do not reference other \
sections. Write plain prose, no headings or bullet points.
"""

TREE_DOCUMENT_SUMMARY_REDUCE_PROMPT = """\
You are combining section summaries into one coherent whole-document summary.

**Document:** {pdf_name} ({total_pages} pages)

**Section summaries, in document order:**
{section_summaries}

**Instructions:**
Write a single coherent summary of the whole document from these section summaries. Preserve \
concrete details (numbers, dates, named requirements, thresholds) — do not generalize them away. \
Organize by topic, not by restating each section in turn. Write plain flowing prose, no headings \
or bullet points, no meta-commentary about the summarization process itself.
"""

# ── Compiled Wiki Prompts ──────────────────────────────────────────────────

WIKI_EXTRACTION_PROMPT = """\
You are building a knowledge base from an academic document named "{pdf_name}".
{focus}
**Document content (with page markers):**
{pages_text}

**Instructions:**
Extract the key knowledge as JSON. Use ONLY information present in the text above; do not
add outside knowledge. For every item include a VERBATIM snippet copied exactly from the text
and the page number(s) it appears on.

Return ONLY this JSON object, no markdown fences:
{{
  "concepts": [
    {{"name": "concept name", "raw_slug": "concept-name",
      "claim": "what this document says about it",
      "snippet": "verbatim text from the document", "pages": [N]}}
  ],
  "entities": [
    {{"name": "entity name", "type": "method|dataset|author|tool|model",
      "raw_slug": "entity-name", "mention": "how it is used here",
      "snippet": "verbatim text", "pages": [N]}}
  ],
  "summary": "a 3-6 sentence structured summary of the document in markdown",
  "contradiction_candidates": [
    {{"raw_slug": "concept-name", "stance": "the claim/position taken",
      "snippet": "verbatim text", "pages": [N]}}
  ]
}}

Drop any item for which you cannot provide a verbatim snippet. Return ONLY valid JSON.
"""

WIKI_CANONICALIZE_PROMPT = """\
You are deduplicating knowledge-base page names.

**Candidate ({kind}):** {candidate}

**Existing canonical pages:**
{existing}

**Instructions:**
Decide whether the candidate refers to the SAME thing as one of the existing pages
(synonyms, abbreviations, or spelling variants count as the same).

Return ONLY this JSON object, no markdown fences:
{{"match": "<canonical_slug of the match, or the string NEW if none>"}}
"""

WIKI_CONCEPT_PAGE_PROMPT = """\
You are writing a wiki page for the concept "{name}" by synthesizing what multiple sources say.
{focus}
**Claims from sources (each has a verbatim snippet, source, and pages):**
{claims}

**Related pages you may link to:** {related}

**Instructions:**
- Synthesize ONLY from the claims above. Do not add outside knowledge.
- Group by theme, not by source.
- Link related concepts/entities inline using [[wikilink]] syntax from the related list.
- Do NOT invent citations; the Sources section is supplied separately by the system.

Return the page body in Markdown (no top-level # heading; start at prose or ## subheadings).
"""

WIKI_ENTITY_PAGE_PROMPT = """\
You are writing a wiki page for the entity "{name}" (type: {etype}).
{focus}
**Mentions from sources (each has a verbatim snippet, source, and pages):**
{claims}

**Related pages you may link to:** {related}

**Instructions:**
- Aggregate ONLY from the mentions above. Do not add outside knowledge.
- Describe what the entity is and how the corpus uses it.
- Link related pages inline using [[wikilink]] syntax from the related list.

Return the page body in Markdown (no top-level # heading).
"""

WIKI_CONTRADICTION_PROMPT = """\
You are identifying genuine disagreements between sources.

**Candidate stance pairs (same concept, different documents):**
{pairs}

**Instructions:**
For each pair, decide whether the two stances genuinely CONFLICT (not merely differ in focus).
Rate your confidence: "high" only when both stances are stated plainly enough that a reader
could quote them as contradicting each other; use "low" when you are inferring the conflict or
it could just as well be a difference in scope, timing, or emphasis rather than disagreement.

Return ONLY this JSON object, no markdown fences:
{{"conflicts": [
  {{"concept": "concept name", "summary": "one sentence describing the disagreement",
    "a_doc": "...", "b_doc": "...", "confidence": "high|low"}}
]}}
"""

# ── Prompt name → default value mapping ───────────────────────────────────
_PROMPT_DEFAULTS: dict[str, str] = {
    "system_prompt": SYSTEM_PROMPT,
    "section_draft_template": SECTION_DRAFT_TEMPLATE,
    "rewrite_template": REWRITE_TEMPLATE,
    "chat_system_prompt": CHAT_SYSTEM_PROMPT,
    "chat_context_template": CHAT_CONTEXT_TEMPLATE,
}

# Human-friendly labels for the UI
PROMPT_LABELS: dict[str, str] = {
    "system_prompt": "System Prompt (Drafting)",
    "section_draft_template": "Section Draft Template",
    "rewrite_template": "Rewrite Template",
    "chat_system_prompt": "System Prompt (Chat)",
    "chat_context_template": "Chat Context Template",
}


def get_prompt(name: str, **fields) -> str:
    """Return the prompt for *name*, using a user override from settings if available.

    ``{paper_title}`` comes from the live config on every call, so a title changed in
    Settings takes effect without a restart.

    Templates with fields (``{context}``, ``{question}``, ...) are filled here: pass them
    as keyword arguments and everything, title included, is substituted in one
    ``format_map`` pass — a title containing braces is safe because format never
    re-parses substituted values. With no fields the text is returned verbatim except
    for the title (system prompts, which may legitimately contain literal braces).
    """
    settings = config._load_settings()
    custom = settings.get("prompts", {}).get(name)
    text = custom if custom is not None else _PROMPT_DEFAULTS.get(name, "")
    title = str(config.PAPER_TITLE or "")
    if fields:
        fields.setdefault("paper_title", title)
        return text.format_map(fields)
    return text.replace("{paper_title}", title)


# Internal section_hint prefixes that are not human section headings.
_INTERNAL_HINT = re.compile(r"^(wiki|image):")
# tree_search appends " (pp. N-M)" to multi-page section titles; pages are withheld in chat.
_PAGE_SUFFIX = re.compile(r"\s*\(pp\.\s*\d+(?:\s*-\s*\d+)?\)\s*$")


def _doc_label(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA ... (spreadsheet-style, never runs off the alphabet)."""
    label = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        label = chr(ord("A") + rem) + label
    return label


def get_default_prompt(name: str) -> str:
    """Return the built-in default prompt for *name* (ignoring user overrides)."""
    return _PROMPT_DEFAULTS.get(name, "")


def format_chunks_as_context(chunks: list[dict], for_chat: bool = False) -> str:
    """Format retrieved chunks into a context string for prompts.

    When for_chat=True, filenames and page numbers are withheld so the model cannot inline
    citations, but each excerpt still carries a per-request document letter (A, B, ...) and
    its section heading — without those the model cannot tell that two excerpts come from
    different documents, so it cannot notice when they disagree.
    """
    parts = []
    doc_letters: dict[str, str] = {}
    for i, c in enumerate(chunks, 1):
        text = c.get("text", "").replace("```", "~~~")
        if for_chat:
            # Strip any [Source: ...] references from chunk text
            text = re.sub(r'\[Source:\s*[^\]]*\]', '', text)
            source = c.get("source_pdf", "unknown")
            letter = doc_letters.setdefault(source, _doc_label(len(doc_letters)))
            header = f"Excerpt {i} — Document {letter}"
            heading = _PAGE_SUFFIX.sub("", c.get("section_hint", "") or "")
            # wiki-mode chunks carry "wiki:<page key>" and image chunks "image:<stem>"
            # — internal keys, not headings; the model would echo them as pseudo-citations.
            if heading and not _INTERNAL_HINT.match(heading):
                header += f', section "{heading}"'
            parts.append(f"{header}\n```text\n{text}\n```")
        else:
            source = c.get("source_pdf", "unknown")
            pages = f"pp. {c.get('page_start', '?')}-{c.get('page_end', '?')}"
            heading = c.get("section_hint", "")
            header = f"[Ref {i} | {source}, {pages}]"
            if heading:
                header += f" ({heading})"
            parts.append(f"{header}\n```text\n{text}\n```")
    return "\n\n---\n\n".join(parts)
