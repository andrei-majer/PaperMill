# interfaces/api/routers/writing.py
import re as _re
from fastapi import APIRouter, Depends, Request, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api.streaming import stream_tokens, ActivityChannel, empty_output_error
from core.generation import output_budget

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])

# Output budget for Draft/Rewrite. Thinking stays on for prose, and the trace counts
# against this: a Chapter-1 draft on deepseek-v4-flash used 7,383 tokens (5,746 of
# them reasoning) of the old 8192 — the run before it tipped over and saved "".
# Clamped to the live context by output_budget().
WRITING_MAX_TOKENS = 16384


class OutlineRow(BaseModel):
    id: str = ""
    title: str
    words: int = 1000


class OutlineIn(BaseModel):
    outline: list[OutlineRow]


def _slugify(title: str) -> str:
    s = _re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "section"


class SectionIn(BaseModel):
    text: str


class DraftIn(BaseModel):
    section_id: str
    instructions: str = ""


@router.get("/sections")
async def sections():
    from core.paper_structure import list_sections_status
    return await run_in_threadpool(list_sections_status)


@router.get("/sections/{section_id}")
async def get_section(section_id: str):
    from core.paper_structure import load_section
    sec = await run_in_threadpool(load_section, section_id)
    if sec is None:
        raise HTTPException(status_code=404, detail="No such section draft")
    return sec


@router.put("/sections/{section_id}")
async def put_section(section_id: str, body: SectionIn):
    from core.paper_structure import save_section, get_section_title
    title = await run_in_threadpool(get_section_title, section_id)
    await run_in_threadpool(save_section, section_id, title, body.text, "draft")
    return {"saved": section_id}


@router.get("/outline")
async def outline():
    from core.paper_structure import _load_outline
    return [{"id": sid, "title": t, "words": w} for sid, t, w in await run_in_threadpool(_load_outline)]


@router.put("/outline")
async def put_outline(body: OutlineIn):
    from core.paper_structure import save_outline, _validate_section_id
    rows, seen = [], set()
    for i, row in enumerate(body.outline):
        sid = row.id.strip() or _slugify(row.title)
        try:
            sid = _validate_section_id(sid)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if sid in seen:
            raise HTTPException(status_code=400, detail=f"Duplicate section id: {sid}")
        seen.add(sid)
        rows.append((sid, row.title, int(row.words)))
    await run_in_threadpool(save_outline, rows)
    return [{"id": s, "title": t, "words": w} for s, t, w in rows]


def _retrieve_for(section_or_query: str):
    from core.retrieval import search
    import config
    return search(section_or_query, source_filter=config.PAPER_SOURCES or None)


def _section_root(entry: str, section_id: str, template_const: str, template_name: str):
    """Trace root for a streamed draft/rewrite; None when tracing is off."""
    from core import tracing
    return tracing.open_span("answer", entry=entry, section_id=section_id, prompt_template=template_name,
                             prompt_hash=tracing.prompt_hash(template_const))


def _prompt_meta(root, bp, context: str, prompt: str, max_tokens: int):
    if root is not None:
        from core.generation import _set_build_prompt, get_prompt
        _set_build_prompt(bp, context, get_prompt("system_prompt"), [{"role": "user", "content": prompt}], max_tokens)


def _traced(root, it, role: str, max_tokens: int, stats: dict):
    if root is None:
        return it
    from core.generation import _get_model, traced_stream
    return traced_stream(root, it, _get_model(role), max_tokens, stats)


def _build_draft_iter(section_id: str, instructions: str):
    """Return (token_iter, on_done) for streaming a section draft.

    Mirrors generation.draft_section but streams, then saves on done.
    """
    from core import tracing
    from core.generation import _get_model, _generate_stream, get_prompt, format_chunks_as_context
    from core.paper_structure import get_section_title, get_section_target_words, save_section
    from core.bibliography import format_refs_for_prompt
    root = _section_root("draft_section", section_id, "SECTION_DRAFT_TEMPLATE", "section_draft_template")
    try:
        with tracing.activate(root):
            title = get_section_title(section_id)
            chunks = _retrieve_for(title)
            max_tokens = output_budget(WRITING_MAX_TOKENS)
            with tracing.step("build_prompt") as bp:
                context = format_chunks_as_context(chunks) if chunks else "No reference material available."
                prompt = get_prompt(
                    "section_draft_template",
                    section_name=title, section_id=section_id,
                    instructions=instructions or "Write a comprehensive, well-structured section.",
                    context=context,
                    bibliography=format_refs_for_prompt() or "No bibliography entries yet.",
                    target_length=get_section_target_words(section_id),
                )
                _prompt_meta(root, bp, context, prompt, max_tokens)
    except BaseException as e:
        tracing.close_span(root, e)
        raise
    acc, stats, activity = [], {}, ActivityChannel()

    def gen():
        for piece in _generate_stream(_get_model("draft"), get_prompt("system_prompt"),
                                      [{"role": "user", "content": prompt}], max_tokens=max_tokens,
                                      stats=stats, on_activity=activity.emit):
            acc.append(piece)
            yield piece

    def on_done():
        text = "".join(acc)
        if not text.strip():
            # Never save an empty draft as "done" — surface why instead.
            raise empty_output_error(stats, max_tokens)
        save_section(section_id, title, text, status="draft")
        return {"text": text, "section_id": section_id}

    return _traced(root, gen(), "draft", max_tokens, stats), on_done, activity


@router.post("/draft")
async def draft(body: DraftIn, request: Request):
    token_iter, on_done, activity = await run_in_threadpool(_build_draft_iter, body.section_id, body.instructions)
    return stream_tokens(token_iter, on_done, request, activity=activity)


def _build_rewrite_iter(section_id: str, instructions: str):
    """Return (token_iter, on_done) for streaming a section rewrite.

    Loads section text, builds the rewrite prompt, streams, then saves with status "review".
    """
    from core import tracing
    from core.generation import _get_model, _generate_stream, get_prompt
    from core.paper_structure import get_section_title, load_section, save_section
    from core.bibliography import format_refs_for_prompt
    root = _section_root("rewrite_section", section_id, "REWRITE_TEMPLATE", "rewrite_template")
    try:
        with tracing.activate(root):
            sec = load_section(section_id)
            title = get_section_title(section_id)
            max_tokens = output_budget(WRITING_MAX_TOKENS)
            with tracing.step("build_prompt") as bp:
                context = "No additional reference material."
                prompt = get_prompt(
                    "rewrite_template",
                    section_name=title, section_id=section_id,
                    instructions=instructions or "Improve clarity, flow, and academic rigour.",
                    current_text=sec["text"],
                    context=context,
                    bibliography=format_refs_for_prompt() or "No bibliography entries yet.",
                )
                _prompt_meta(root, bp, context, prompt, max_tokens)
    except BaseException as e:
        tracing.close_span(root, e)
        raise
    acc, stats, activity = [], {}, ActivityChannel()

    def gen():
        for piece in _generate_stream(_get_model("polish"), get_prompt("system_prompt"),
                                      [{"role": "user", "content": prompt}], max_tokens=max_tokens,
                                      stats=stats, on_activity=activity.emit):
            acc.append(piece)
            yield piece

    def on_done():
        text = "".join(acc)
        if not text.strip():
            raise empty_output_error(stats, max_tokens)
        save_section(section_id, title, text, status="review")
        return {"text": text, "section_id": section_id}

    return _traced(root, gen(), "polish", max_tokens, stats), on_done, activity


@router.post("/rewrite")
async def rewrite(body: DraftIn, request: Request):
    from core.paper_structure import load_section
    sec = await run_in_threadpool(load_section, body.section_id)
    if not sec:
        raise HTTPException(status_code=404, detail="No draft to rewrite")
    token_iter, on_done, activity = await run_in_threadpool(_build_rewrite_iter, body.section_id, body.instructions)
    return stream_tokens(token_iter, on_done, request, activity=activity)


class VersionIn(BaseModel):
    label: str = ""


@router.get("/versions")
async def versions():
    from core.versioning import list_versions
    return await run_in_threadpool(list_versions)


@router.post("/versions")
async def make_version(body: VersionIn):
    from core.versioning import save_version
    return await run_in_threadpool(save_version, body.label)


@router.get("/versions/diff")
async def version_diff(a: int, b: int):
    from core.versioning import compare_versions
    return {"diff": await run_in_threadpool(compare_versions, a, b)}


@router.get("/versions/{version}/download")
async def version_download(version: int):
    from fastapi.responses import FileResponse
    from core.versioning import list_versions
    import config
    _DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    entry = next((e for e in list_versions() if e["version"] == version), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Version {version} not found")
    path = config.VERSIONS_DIR / entry["filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Version file missing on disk")
    return FileResponse(str(path), media_type=_DOCX_MIME, filename=entry["filename"])


@router.delete("/versions/{version}")
async def version_delete(version: int):
    from core.versioning import delete_version
    try:
        await run_in_threadpool(delete_version, version)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"deleted": version}
