import json
import asyncio
import threading
from collections.abc import Iterator, Callable
from fastapi import Request
from fastapi.responses import StreamingResponse

SSE_MEDIA = "text/event-stream"


def sse_event(event: str, data) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def stream_tokens(token_iter: Iterator[str], on_done: Callable[[], dict], request: Request | None = None) -> StreamingResponse:
    """Bridge a blocking delta iterator to an SSE response.

    Runs the blocking iterator in a worker thread, forwarding deltas through a
    queue to the async generator. Emits token/done/error frames. If the client
    disconnects, stops consuming the iterator.
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    SENTINEL = object()

    def worker():
        try:
            for piece in token_iter:
                loop.call_soon_threadsafe(queue.put_nowait, ("token", piece))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
        except Exception as e:  # noqa: BLE001 — surfaced as an SSE error frame
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))
        loop.call_soon_threadsafe(queue.put_nowait, (SENTINEL, None))

    async def gen():
        threading.Thread(target=worker, daemon=True).start()
        while True:
            if request is not None and await request.is_disconnected():
                break
            kind, payload = await queue.get()
            if kind is SENTINEL:
                break
            if kind == "token":
                yield sse_event("token", {"t": payload})
            elif kind == "done":
                try:
                    payload = on_done()
                except Exception as e:  # noqa: BLE001 — surfaced as an SSE error frame
                    yield sse_event("error", {"message": str(e)})
                    break
                yield sse_event("done", payload)
            elif kind == "error":
                yield sse_event("error", {"message": payload})

    return StreamingResponse(gen(), media_type=SSE_MEDIA)
