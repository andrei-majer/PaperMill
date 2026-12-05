# interfaces/api/routers/chat.py
from typing import Literal
from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api.streaming import stream_tokens, ActivityChannel, empty_output_error

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])

_CHAT_MAX_TOKENS = 4096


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
    import time
    import config
    from core import tracing
    from core.generation import (_get_model, _generate_stream, get_prompt, format_chunks_as_context,
                                 _set_build_prompt, traced_stream)
    # Root lives here (threadpool) so retrieval nests; traced_stream ends it later.
    root = tracing.open_span("answer", entry="spa_chat", mode=mode)
    try:
        with tracing.activate(root):
            chunks = _retrieve(question, mode)
            with tracing.step("build_prompt") as bp:
                context = format_chunks_as_context(chunks, for_chat=True) if chunks else "No reference material available."
                user = get_prompt("chat_context_template", context=context, question=question)
                system = get_prompt("chat_system_prompt")
                if root is not None:
                    _set_build_prompt(bp, context, system, [{"role": "user", "content": user}], _CHAT_MAX_TOKENS)
        if root is not None:
            root.set(prompt_template="chat_context_template",
                     prompt_hash=tracing.prompt_hash("CHAT_CONTEXT_TEMPLATE"))
        model = _get_model("draft")
    except BaseException as e:
        tracing.close_span(root, e)
        raise
    provider = config.LLM_PROVIDER
    acc, stats, timing = [], {}, {}
    activity = ActivityChannel()

    def gen():
        for piece in _generate_stream(model, system,
                                      [{"role": "user", "content": user}], max_tokens=_CHAT_MAX_TOKENS,
                                      stats=stats, on_activity=activity.emit):
            if "t0" not in timing:
                timing["t0"] = time.monotonic()
            acc.append(piece); yield piece
        timing["t1"] = time.monotonic()

    def done():
        text = "".join(acc)
        if not text.strip():
            raise empty_output_error(stats, _CHAT_MAX_TOKENS)
        tokens = stats.get("tokens")
        exact = tokens is not None
        if not exact:                                   # provider gave no count — rough estimate
            tokens = max(1, round(len(text) / 4))
        eval_ns = stats.get("eval_ns")
        elapsed = (timing["t1"] - timing["t0"]) if "t0" in timing and "t1" in timing else 0
        if eval_ns:                                     # Ollama: exact generation duration
            secs = eval_ns / 1e9
            tps = round(tokens / secs) if secs else None
        elif elapsed > 0:                               # fallback: wall-clock tok/s
            tps = round(tokens / elapsed)
        else:
            tps = None
        return {"text": text, "model": f"{provider}/{model}", "tokens": tokens, "tps": tps, "exact": exact,
                # Which retrieval mode produced this answer and on how many excerpts —
                # shown in the message footer so the answer type is visible afterwards.
                "mode": mode, "chunks": len(chunks)}

    it = gen()
    if root is not None:
        it = traced_stream(root, it, model, _CHAT_MAX_TOKENS, stats)
    return it, done, activity


@router.post("/chat")
async def chat(body: ChatIn, request: Request):
    token_iter, on_done, activity = await run_in_threadpool(_build_chat_iter, body.question, body.mode)
    return stream_tokens(token_iter, on_done, request, activity=activity)
