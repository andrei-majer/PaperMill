import uuid
import time
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, Depends, HTTPException
from interfaces.api.deps import require_token
from interfaces.api.streaming import sse_event, SSE_MEDIA
from fastapi.responses import StreamingResponse

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOBS: dict[str, dict] = {}
# One queue PER SUBSCRIBER, not per job: a single shared queue made subscribers
# compete for messages, so whichever stream read the terminal event consumed it
# and every other stream waited forever. Reloading the page mid-job was enough
# to hit this — the first stream had already taken the "done".
_SUBSCRIBERS: dict[str, list["asyncio.Queue"]] = {}
_PUSHES: dict[str, bool] = {}
_LOCK = threading.Lock()
_TTL_SEC = 3600
_MAX_JOBS = 200
_TERMINAL = ("done", "error", "cancelled")
_POLL_SEC = 0.25


def _evict():
    now = time.time()
    finished = [(jid, j) for jid, j in _JOBS.items() if j["status"] in _TERMINAL]
    for jid, j in finished:
        if now - j.get("finished_at", now) > _TTL_SEC:
            _JOBS.pop(jid, None); _SUBSCRIBERS.pop(jid, None); _PUSHES.pop(jid, None)
    if len(_JOBS) > _MAX_JOBS:
        for jid, _ in sorted(finished, key=lambda kv: kv[1].get("finished_at", 0))[: len(_JOBS) - _MAX_JOBS]:
            _JOBS.pop(jid, None); _SUBSCRIBERS.pop(jid, None); _PUSHES.pop(jid, None)


def _publish(job_id: str, event: tuple) -> None:
    """Fan an event out to every current subscriber. Runs on the event loop."""
    for q in list(_SUBSCRIBERS.get(job_id, ())):
        q.put_nowait(event)


def _terminal_event(job: dict) -> tuple | None:
    """The event a subscriber joining *after* the job finished should receive."""
    if job["status"] == "done":
        return ("done", job["result"])
    if job["status"] == "error":
        return ("error", job["error"])
    if job["status"] == "cancelled":
        return ("error", "cancelled")
    return None


def submit(fn, *args, **kwargs) -> str:
    jid = uuid.uuid4().hex
    # Robust loop acquisition: works both inside FastAPI (running loop) and in sync tests (no loop).
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    with _LOCK:
        _evict()
        _JOBS[jid] = {"id": jid, "status": "queued", "progress": {"current": 0, "total": 0, "message": ""},
                      "result": None, "error": None, "created_at": time.time()}
        _SUBSCRIBERS[jid] = []
        # A job submitted with no running loop (sync callers) can never push
        # events; /events falls back to polling its snapshot rather than hanging.
        _PUSHES[jid] = loop is not None

    def emit(event):
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(_publish, jid, event)
        except RuntimeError:
            pass  # loop already closed (server shutting down); snapshot still holds the state

    def progress_callback(current, total, message=""):
        _JOBS[jid]["progress"] = {"current": current, "total": total, "message": message}
        emit(("progress", _JOBS[jid]["progress"]))

    def runner():
        if _JOBS[jid]["status"] == "cancelled":
            return
        _JOBS[jid]["status"] = "running"
        try:
            result = fn(*args, progress_callback=progress_callback, **kwargs)
            _JOBS[jid].update(status="done", result=result, finished_at=time.time())
            ev = ("done", result)
        except Exception as e:  # noqa: BLE001 — captured into job + SSE error
            _JOBS[jid].update(status="error", error=str(e), finished_at=time.time())
            ev = ("error", str(e))
        emit(ev)

    _EXECUTOR.submit(runner)
    return jid


def get(job_id: str) -> dict | None:
    return _JOBS.get(job_id)


def cancel(job_id: str) -> str:
    """Return the resulting status string. Raises 404 for unknown jobs.
    Returns 'cancelled' if queued, 'running' if already running (caller decides 409),
    or the terminal status if already finished.
    """
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="No such job")
    if job["status"] == "queued":
        job.update(status="cancelled", finished_at=time.time())
        # cancel() runs on the event loop (called directly from the async route,
        # no worker thread involved), so _publish can be called straight — unlike
        # runner()'s emit(), no call_soon_threadsafe is needed here. Without this,
        # a subscriber already blocked in gen()'s `await q.get()` never wakes up:
        # the status flip alone is invisible to it until the stream is re-opened.
        _publish(job_id, ("error", "cancelled"))
        return "cancelled"
    return job["status"]


router = APIRouter(prefix="/api/jobs", dependencies=[Depends(require_token)])


@router.get("/{job_id}")
async def job_snapshot(job_id: str):
    job = get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="No such job")
    return job


@router.delete("/{job_id}")
async def job_cancel(job_id: str):
    status = cancel(job_id)
    if status == "running":
        raise HTTPException(status_code=409, detail="Job is running and cannot be cancelled")
    return {"status": status}


@router.get("/{job_id}/events")
async def job_events(job_id: str):
    if not get(job_id):
        raise HTTPException(status_code=404, detail="No such job")

    async def gen():
        job = _JOBS[job_id]
        # Register before reading the terminal state: both happen in one
        # synchronous block on the event loop, so no event can slip through the
        # gap between "already finished?" and "listening".
        q: asyncio.Queue = asyncio.Queue()
        _SUBSCRIBERS.setdefault(job_id, []).append(q)
        try:
            # Replay current snapshot first so late subscribers see state.
            yield sse_event("progress", job["progress"])
            done = _terminal_event(job)
            last = job["progress"]
            while done is None:
                if _PUSHES.get(job_id, True):
                    kind, payload = await q.get()
                    if kind == "progress":
                        yield sse_event("progress", payload)
                    else:
                        done = (kind, payload)
                else:
                    await asyncio.sleep(_POLL_SEC)
                    if job["progress"] != last:
                        last = job["progress"]
                        yield sse_event("progress", last)
                    done = _terminal_event(job)
            kind, payload = done
            yield sse_event(kind, payload if kind == "error" else {"result": payload})
        finally:
            subs = _SUBSCRIBERS.get(job_id)
            if subs is not None and q in subs:
                subs.remove(q)

    return StreamingResponse(gen(), media_type=SSE_MEDIA)
