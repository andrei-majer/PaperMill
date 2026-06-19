from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token

router = APIRouter(prefix="/api/refs", dependencies=[Depends(require_token)])


class RefIn(BaseModel):
    doi: str


@router.get("")
async def list_refs():
    from core.bibliography import list_references
    return await run_in_threadpool(list_references)


@router.post("")
async def add_ref(body: RefIn):
    from core.bibliography import add_reference
    return await run_in_threadpool(add_reference, body.doi)


@router.delete("")
async def remove_ref(key: str = Query(...)):
    from core.bibliography import remove_reference
    return {"removed": await run_in_threadpool(remove_reference, key)}
