import os
import tempfile
from pathlib import Path
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask
from interfaces.api.deps import require_token

router = APIRouter(prefix="/api/export", dependencies=[Depends(require_token)])
_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class ExportIn(BaseModel):
    section_ids: list[str] | None = None


@router.post("/docx")
async def export_docx(body: ExportIn | None = None):
    from core.docexport import export_full_paper
    # One temp file per request: a fixed name let concurrent exports overwrite
    # each other, so a response could carry another request's document.
    fd, tmp = tempfile.mkstemp(prefix="papermill_export_", suffix=".docx")
    os.close(fd)
    out = Path(tmp)
    section_ids = body.section_ids if body else None
    try:
        await run_in_threadpool(export_full_paper, out, section_ids)
    except BaseException:
        # The BackgroundTask below only runs once a response is sent, so a
        # failed export would orphan its temp file in %TEMP% — one per attempt.
        out.unlink(missing_ok=True)
        raise
    return FileResponse(str(out), media_type=_DOCX_MIME, filename="paper.docx",
                        background=BackgroundTask(out.unlink, missing_ok=True))
