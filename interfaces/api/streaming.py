import json
import asyncio
import threading
from collections.abc import Iterator, Callable
from fastapi import Request
from fastapi.responses import StreamingResponse

SSE_MEDIA = "text/event-stream"


def sse_event(event: str, data) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


class ActivityChannel:
    """Side channel for progress that is not answer text (a thinking model's
    reasoning phase). A router creates one, hands ``channel.emit`` to
    ``_generate_stream(on_activity=...)`` and the channel itself to
    ``stream_tokens``, which wires it to the SSE queue as ``activity`` frames.
    ``emit`` is safe to call before the wiring exists (payload is dropped)."""

    def __init__(self):
        self._sink: Callable[[dict], None] | None = None

    def emit(self, payload: dict) -> None:
        if self._sink is not None:
            self._sink(payload)


def stream_tokens(token_iter: Iterator[str], on_done: Callable[[], dict], request: Request | None = None,
                  activity: ActivityChannel | None = None) -> StreamingResponse:
    """Bridge a blocking delta iterator to an SSE response.

    Runs the blocking iterator in a worker thread, forwarding deltas through a
    queue to the async generator. Emits token/activity/done/error frames. If the
    client disconnects, stops consuming the iterator.
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    SENTINEL = object()

    if activity is not None:
        activity._sink = lambda payload: loop.call_soon_threadsafe(queue.put_nowait, ("activity", payload))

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
            elif kind == "activity":
                yield sse_event("activity", payload)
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


def empty_output_error(stats: dict, max_tokens: int) -> RuntimeError:
    """The error raised when a stream finished with no answer text.

    A thinking model can spend its whole output budget on the reasoning trace and
    return nothing; without this the UI said "Done" and an empty section was saved."""
    reasoning = stats.get("reasoning_chars") or 0
    if reasoning:
        return RuntimeError(
            f"The model produced no text — it used the whole {max_tokens}-token output budget on "
            f"reasoning (~{reasoning:,} characters). Try again, add instructions to narrow the task, "
            f"or switch to a model that does not think before writing."
        )
    return RuntimeError("The model produced no text. Try again or check the server log.")
