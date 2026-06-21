import logging
from pathlib import Path
from fastapi import FastAPI, Depends, APIRouter, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import config
from interfaces.api.deps import require_token
from core.scanner import ContentBlockedError

logger = logging.getLogger(__name__)
_SPA_DIR = Path(__file__).resolve().parent.parent / "spa"


class NoCacheStaticFiles(StaticFiles):
    """Serve SPA assets with `Cache-Control: no-cache` so browsers revalidate via
    ETag on every load. Prevents stale index.html/JS/CSS after an update (the file
    is still 304'd when unchanged, so there's no bandwidth cost)."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


class TokenIn(BaseModel):
    token: str


def create_app() -> FastAPI:
    app = FastAPI(title="PaperMill API")

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/auth/check")
    async def auth_check(body: TokenIn):
        import secrets as _s
        ok = bool(config.API_TOKEN) and _s.compare_digest(body.token, config.API_TOKEN)
        return {"ok": ok}

    @app.exception_handler(ContentBlockedError)
    async def _blocked(request: Request, exc: ContentBlockedError):
        return JSONResponse(status_code=422, content={"detail": str(exc), "report": str(getattr(exc, "report_path", ""))})

    @app.exception_handler(ValueError)
    async def _badvalue(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RuntimeError)
    async def _provider(request: Request, exc: RuntimeError):
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    # Routers (added in later tasks) are included here, each with dependencies=[Depends(require_token)].
    _include_routers(app)

    # SPA static files mounted LAST so /api/* takes precedence.
    if _SPA_DIR.exists():
        app.mount("/", NoCacheStaticFiles(directory=str(_SPA_DIR), html=True), name="spa")
    return app


def _include_routers(app: FastAPI) -> None:
    # Populated in later tasks. Kept as a separate function so tests can import create_app early.
    from interfaces.api.routers.settings import router as settings_router
    app.include_router(settings_router)

    from interfaces.api.jobs import router as jobs_router
    app.include_router(jobs_router)

    from interfaces.api.routers.sources import router as sources_router
    app.include_router(sources_router)

    from interfaces.api.routers.sources import ps_router as paper_sources_router
    app.include_router(paper_sources_router)

    from interfaces.api.routers.retrieval import router as retrieval_router
    app.include_router(retrieval_router)

    from interfaces.api.routers.writing import router as writing_router
    app.include_router(writing_router)

    from interfaces.api.routers.chat import router as chat_router
    app.include_router(chat_router)

    from interfaces.api.routers.wiki import router as wiki_router
    app.include_router(wiki_router)

    from interfaces.api.routers.bibliography import router as bibliography_router
    app.include_router(bibliography_router)

    from interfaces.api.routers.scanner import router as scanner_router
    app.include_router(scanner_router)

    from interfaces.api.routers.export import router as export_router
    app.include_router(export_router)
