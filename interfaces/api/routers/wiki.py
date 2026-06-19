import re
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api import jobs

router = APIRouter(prefix="/api/wiki", dependencies=[Depends(require_token)])
_WIKILINK = re.compile(r"\[\[([a-z0-9-]+)\]\]")


class CompileIn(BaseModel):
    scope: Literal["full", "doc"] = "full"
    name: str | None = None


@router.post("/compile")
async def compile_wiki(body: CompileIn):
    from core import wiki_compile
    if body.scope == "doc":
        if not body.name:
            raise HTTPException(status_code=400, detail="scope=doc requires name")
        def work(progress_callback=None):
            return wiki_compile.incremental_update(body.name)
    else:
        def work(progress_callback=None):
            return wiki_compile.compile_all()
    return {"job_id": jobs.submit(work)}


@router.get("/pages")
async def pages():
    from core.wiki_manifest import load_manifest
    return (await run_in_threadpool(load_manifest)).get("pages", {})


@router.get("/estimate")
async def estimate():
    from core.wiki_compile import estimate_wiki_calls
    return {"estimate": await run_in_threadpool(estimate_wiki_calls, None)}


@router.get("/pages/{kind}/{slug}")
async def page(kind: str, slug: str):
    import config
    from interfaces.api.safety import safe_page_path
    p = safe_page_path(kind, slug,
                       concepts_dir=config.WIKI_CONCEPTS_DIR,
                       entities_dir=config.WIKI_ENTITIES_DIR)
    if not p.exists():
        raise HTTPException(status_code=404, detail="No such wiki page")
    return {"markdown": await run_in_threadpool(p.read_text, encoding="utf-8")}


def _page_wikilinks(key: str) -> list[str]:
    from core.wiki_retrieval import _page_path
    p = _page_path(key)
    if not p.exists():
        return []
    return _WIKILINK.findall(p.read_text(encoding="utf-8"))


def _build_graph(manifest: dict) -> dict:
    nodes, ids = [], set()
    for kind in ("concepts", "entities"):
        for slug, e in manifest.get(kind, {}).items():
            nodes.append({"id": slug, "label": e["canonical_name"], "kind": kind}); ids.add(slug)
    edges = []
    for key in manifest.get("pages", {}):
        src = key.split("/", 1)[1]
        for tgt in _page_wikilinks(key):
            if src in ids and tgt in ids:          # drop dangling edges
                edges.append({"source": src, "target": tgt})
    return {"nodes": nodes, "edges": edges}


@router.get("/graph")
async def graph():
    from core.wiki_manifest import load_manifest
    manifest = await run_in_threadpool(load_manifest)
    return await run_in_threadpool(_build_graph, manifest)
