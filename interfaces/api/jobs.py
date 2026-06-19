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
_QUEUES: dict[str, "asyncio.Queue"] = {}
_LOCK = threading.Lock()
_TTL_SEC = 3600
_MAX_JOBS = 200


def _evict():
    now = time.time()
    finished = [(jid, j) for jid, j in _JOBS.items() if j["status"] in ("done", "error", "cancelled")]
    for jid, j in finished:
        if now - j.get("finished_at", now) > _TTL_SEC:
            _JOBS.pop(jid, None); _QUEUES.pop(jid, None)
    if len(_JOBS) > _MAX_JOBS:
        for jid, _ in sorted(finished, key=lambda kv: kv[1].get("finished_at", 0))[: len(_JOBS) - _MAX_JOBS]:
            _JOBS.pop(jid, None); _QUEUES.pop(jid, None)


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
        _QUEUES[jid] = asyncio.Queue() if loop is not None else None

    def progress_callback(current, total, message=""):
        _JOBS[jid]["progress"] = {"current": current, "total": total, "message": message}
        q = _QUEUES.get(jid)
        if q is not None and loop is not None:
            loop.call_soon_threadsafe(q.put_nowait, ("progress", _JOBS[jid]["progress"]))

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
        q = _QUEUES.get(jid)
        if q is not None and loop is not None:
            loop.call_soon_threadsafe(q.put_nowait, ev)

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
        q = _QUEUES.get(job_id)
        # Replay current snapshot first so late subscribers see state.
        yield sse_event("progress", _JOBS[job_id]["progress"])
        if q is None:
            yield sse_event("done", _JOBS[job_id].get("result"))
            return
        while True:
            kind, payload = await q.get()
            if kind == "progress":
                yield sse_event("progress", payload)
            else:
                yield sse_event(kind, payload if kind == "error" else {"result": payload})
                break

    return StreamingResponse(gen(), media_type=SSE_MEDIA)
