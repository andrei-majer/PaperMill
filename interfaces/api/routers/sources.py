import os
from pathlib import Path
from fastapi import APIRouter, Depends, UploadFile, File, Query, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api.safety import safe_name
from interfaces.api import jobs
import config
from core import db, tree_index

router = APIRouter(prefix="/api/sources", dependencies=[Depends(require_token)])

_MAX_BYTES = 200 * 1024 * 1024


def _delete_source_chunks(name: str) -> None:
    """Remove a source's chunks from LanceDB."""
    db.delete_source(name)


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}


@router.get("")
async def list_sources():
    from datetime import datetime, timezone
    names = db.list_sources()
    out = []
    for n in names:
        kind = "image" if Path(n).suffix.lower() in _IMAGE_EXTS else "pdf"
        added = None  # file mtime — PDFs live in PDF_DIR, images in data/images
        for base in (config.PDF_DIR, config.IMAGE_DIR):
            fp = base / n
            if fp.exists():
                added = datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).isoformat()
                break
        out.append({
            "name": n,
            "tree_indexed": tree_index.has_tree_index(n),
            "summary_cached": tree_index.has_document_summary(n),
            "type": kind,
            "added": added,
        })
    return out


def _save_uploads(files: list[UploadFile], dest_dir: Path) -> list[Path]:
    """Save uploads into ``dest_dir``.

    PDFs and images live in separate directories (PDF_DIR / IMAGE_DIR) because
    reingest_all() rebuilds the vector store by walking both — dropping an image
    into PDF_DIR made it invisible to the *.pdf glob, so a re-ingest silently
    lost its chunks.
    """
    saved = []
    dest_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        name = safe_name(f.filename, dest_dir)
        # Rewind first: if the upload stream's position isn't at 0, read() returns
        # empty bytes — a 0-byte file whose hash is the empty-string SHA-256 and
        # which then fails the scanner fail-closed. Seek defends against that.
        try:
            f.file.seek(0)
        except (OSError, ValueError):
            pass
        data = f.file.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"{name} is empty or could not be read")
        if len(data) > _MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"{name} exceeds size limit")
        dest = dest_dir / name
        # flush + fsync so the bytes are durably on disk before ingest re-reads the
        # file to hash it. The workspace lives in OneDrive, where a plain close can
        # race the sync layer and expose a partial/empty file to the hasher.
        with open(dest, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        saved.append(dest)
    return saved


@router.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    paths = _save_uploads(files, config.PDF_DIR)
    from core.ingestion import ingest_pdf

    def work(progress_callback=None):
        results = {}
        for i, p in enumerate(paths, 1):
            progress_callback(i, len(paths), p.name)
            try:
                results[p.name] = ingest_pdf(p, force=True)
            except Exception as e:  # noqa: BLE001 — per-file failure recorded, not fatal
                results[p.name] = f"error: {e}"
        return results

    return {"job_id": jobs.submit(work)}


@router.post("/ingest-images")
async def ingest_images(files: list[UploadFile] = File(...)):
    paths = _save_uploads(files, config.IMAGE_DIR)
    from core.image_ingestion import ingest_image

    def work(progress_callback=None):
        out = {}
        for i, p in enumerate(paths, 1):
            progress_callback(i, len(paths), p.name)
            try:
                out[p.name] = ingest_image(p, force=True)
            except Exception as e:  # noqa: BLE001
                out[p.name] = f"error: {e}"
        return out

    return {"job_id": jobs.submit(work)}


@router.delete("")
async def delete_source(name: str = Query(...)):
    name = safe_name(name, config.PDF_DIR)
    _delete_source_chunks(name)
    tree_index.delete_tree_index(name)
    try:
        from core import wiki_compile
        wiki_compile.purge_doc(name)
    except Exception:  # noqa: BLE001 — wiki purge is best-effort
        pass
    return {"deleted": name}


@router.post("/reingest")
async def reingest():
    from core.ingestion import reingest_all

    def work(progress_callback=None):
        return reingest_all(progress_callback=progress_callback)

    return {"job_id": jobs.submit(work)}


@router.post("/tree")
async def build_tree(name: str = Query(...)):
    # build_tree_index takes a Path, not a bare name
    name = safe_name(name, config.PDF_DIR)
    pdf_path = config.PDF_DIR / name

    def work(progress_callback=None):
        # tree_index emits qualitative string steps; the job callback expects
        # (current, total, message). Map steps to an indeterminate-progress message.
        def step_cb(step):
            if progress_callback:
                progress_callback(0, 0, step)

        return tree_index.build_tree_index(pdf_path, progress_callback=step_cb)

    return {"job_id": jobs.submit(work)}


@router.delete("/tree")
async def delete_tree(name: str = Query(...)):
    name = safe_name(name, config.PDF_DIR)
    tree_index.delete_tree_index(name)
    return {"deleted_tree": name}


@router.post("/summarize")
async def summarize_document(name: str = Query(...)):
    """Build (or rebuild) a whole-document summary. Requires a tree index — see /tree."""
    name = safe_name(name, config.PDF_DIR)
    if not tree_index.has_tree_index(name):
        raise HTTPException(status_code=409, detail="No tree index — build one first (POST /tree)")
    pdf_path = config.PDF_DIR / name

    def work(progress_callback=None):
        return tree_index.summarize_document(pdf_path, progress_callback=progress_callback)

    return {"job_id": jobs.submit(work)}


@router.get("/summary")
async def get_document_summary(name: str = Query(...)):
    name = safe_name(name, config.PDF_DIR)
    summary = tree_index.get_document_summary(name)
    if not summary:
        raise HTTPException(status_code=404, detail="No document summary cached — build one first (POST /summarize)")
    return summary


class PaperSourcesIn(BaseModel):
    sources: list[str]


ps_router = APIRouter(prefix="/api/paper-sources", dependencies=[Depends(require_token)])


@ps_router.get("")
async def get_paper_sources():
    return {"sources": config.PAPER_SOURCES}


@ps_router.put("")
async def put_paper_sources(body: PaperSourcesIn):
    known = set(await run_in_threadpool(db.list_sources))
    cleaned = [s for s in body.sources if s in known]
    config.save_settings({"paper_sources": cleaned})
    return {"sources": config.PAPER_SOURCES}
