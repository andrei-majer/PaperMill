# interfaces/api/routers/chat.py
from typing import Literal
from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api.streaming import stream_tokens

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])


class ChatIn(BaseModel):
    question: str
    mode: Literal["vector", "tree", "wiki"] = "vector"


def _retrieve(query: str, mode: str):
    if mode == "tree":
        from core.tree_retrieval import tree_search; return tree_search(query)
    if mode == "wiki":
        from core.wiki_retrieval import wiki_search; return wiki_search(query)
    from core.retrieval import search
    import config
    return search(query, source_filter=config.PAPER_SOURCES or None)


def _build_chat_iter(question: str, mode: str):
    from core.generation import _get_model, _generate_stream, get_prompt, format_chunks_as_context
    chunks = _retrieve(question, mode)
    user = get_prompt("chat_context_template").format(
        context=format_chunks_as_context(chunks, for_chat=True) if chunks else "No reference material available.",
        question=question,
    )
    acc = []

    def gen():
        for piece in _generate_stream(_get_model("draft"), get_prompt("chat_system_prompt"),
                                      [{"role": "user", "content": user}], max_tokens=4096):
            acc.append(piece); yield piece

    return gen(), (lambda: {"text": "".join(acc)})


@router.post("/chat")
async def chat(body: ChatIn, request: Request):
    token_iter, on_done = await run_in_threadpool(_build_chat_iter, body.question, body.mode)
    return stream_tokens(token_iter, on_done, request)
