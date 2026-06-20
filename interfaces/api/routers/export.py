import tempfile
from pathlib import Path
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel
from interfaces.api.deps import require_token

router = APIRouter(prefix="/api/export", dependencies=[Depends(require_token)])
_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class ExportIn(BaseModel):
    section_ids: list[str] | None = None


@router.post("/docx")
async def export_docx(body: ExportIn | None = None):
    from core.docexport import export_full_paper
    out = Path(tempfile.gettempdir()) / "papermill_export.docx"
    section_ids = body.section_ids if body else None
    await run_in_threadpool(export_full_paper, out, section_ids)
    return FileResponse(str(out), media_type=_DOCX_MIME, filename="paper.docx")
