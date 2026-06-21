from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
import config

router = APIRouter(prefix="/api/scanner", dependencies=[Depends(require_token)])


class AllowIn(BaseModel):
    file_hash: str
    filename: str
    reason: str = ""


class ReleaseIn(BaseModel):
    filename: str


@router.get("/rules")
async def rules():
    from core.scanner import load_rules
    return await run_in_threadpool(load_rules)


@router.get("/allowlist")
async def allowlist():
    from core.scanner import load_allowlist
    return sorted(await run_in_threadpool(load_allowlist))


@router.post("/allowlist")
async def allow_add(body: AllowIn):
    from core.scanner import add_to_allowlist
    await run_in_threadpool(add_to_allowlist, body.file_hash, body.filename, body.reason)
    return {"added": body.file_hash}


@router.delete("/allowlist")
async def allow_remove(file_hash: str = Query(...)):
    from core.scanner import remove_from_allowlist
    return {"removed": await run_in_threadpool(remove_from_allowlist, file_hash)}


@router.get("/quarantine")
async def quarantine():
    return await run_in_threadpool(lambda: [p.name for p in config.QUARANTINE_DIR.glob("*") if p.is_file()])


@router.post("/quarantine/release")
async def quarantine_release(body: ReleaseIn):
    from core.scanner import release_quarantined_by_name
    dest = await run_in_threadpool(release_quarantined_by_name, body.filename)
    return {"released_to": str(dest)}
