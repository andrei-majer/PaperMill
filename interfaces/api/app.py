import logging
from pathlib import Path
from fastapi import FastAPI, Depends, APIRouter
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import config
from interfaces.api.deps import require_token

logger = logging.getLogger(__name__)
_SPA_DIR = Path(__file__).resolve().parent.parent / "spa"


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

    # Routers (added in later tasks) are included here, each with dependencies=[Depends(require_token)].
    _include_routers(app)

    # SPA static files mounted LAST so /api/* takes precedence.
    if _SPA_DIR.exists():
        app.mount("/", StaticFiles(directory=str(_SPA_DIR), html=True), name="spa")
    return app


def _include_routers(app: FastAPI) -> None:
    # Populated in later tasks. Kept as a separate function so tests can import create_app early.
    # Temporary protected probe so auth is testable now; Task 14 replaces this with the real settings router.
    probe = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
    @probe.get("/settings")
    async def _settings_probe():
        return {"probe": True}
    app.include_router(probe)

    from interfaces.api.jobs import router as jobs_router
    app.include_router(jobs_router)

    from interfaces.api.routers.sources import router as sources_router
    app.include_router(sources_router)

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
