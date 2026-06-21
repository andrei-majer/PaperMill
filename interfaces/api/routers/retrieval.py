from typing import Literal
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
import config

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])


class RetrieveIn(BaseModel):
    query: str
    mode: Literal["vector", "tree", "wiki"] = "vector"
    source_filter: str | None = None


@router.post("/retrieve")
async def retrieve(body: RetrieveIn):
    if body.mode == "tree":
        from core.tree_retrieval import tree_search
        return await run_in_threadpool(tree_search, body.query, body.source_filter)
    if body.mode == "wiki":
        from core.wiki_retrieval import wiki_search
        return await run_in_threadpool(wiki_search, body.query, body.source_filter)
    from core.retrieval import search
    return await run_in_threadpool(lambda: search(body.query, source_filter=(body.source_filter or config.PAPER_SOURCES or None)))
