from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
import config

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
_SECRET_KEYS = {
    "anthropic_api_key",
    "openai_api_key",
    "openrouter_api_key",
    "embedding_api_key",
    "api_token",
}
# Keys with defaults in config.py that aren't necessarily persisted yet — always
# shown in Settings so they're discoverable and editable without an env var.
# The provider selectors must be here too, or a fresh install (settings.json holding
# only api_token) renders an empty Language Models card.
_CONFIG_BACKED_KEYS = (
    "paper_title",
    "wiki_focus",
    "llm_provider", "embedding_provider",
    "openai_base_url", "openai_draft_model", "openai_polish_model",
    "lmstudio_url", "lmstudio_draft_model", "lmstudio_polish_model", "lmstudio_context_tokens",
    "ollama_url", "ollama_draft_model", "ollama_polish_model", "ollama_context_tokens", "ollama_thinking",
    "openrouter_draft_model", "openrouter_polish_model",
)


def _default_visible() -> dict:
    # Built per request, not at import: config values change on every save/reload
    # and env-supplied values must show pre-filled so one Save can persist them.
    s = {k: getattr(config, k.upper()) for k in _CONFIG_BACKED_KEYS}
    s.update({k: "" for k in _SECRET_KEYS if k != "api_token"})  # api_token is always already set
    return s


@router.get("/settings")
async def get_settings():
    s = {**_default_visible(), **config._load_settings()}
    for k in _SECRET_KEYS:
        if k in s:
            s[k] = "set" if s[k] else "unset"
    return s


@router.put("/settings")
async def put_settings(body: dict):
    config.save_settings(body)
    return {"saved": True}


class ResetIn(BaseModel):
    confirm: str


@router.post("/reset")
async def reset(body: ResetIn):
    """Wipe all user content (keep config). Requires the exact confirm phrase."""
    from core.reset import reset_content, CONFIRM_PHRASE

    if body.confirm != CONFIRM_PHRASE:
        raise HTTPException(status_code=400, detail=f'Confirmation phrase must be "{CONFIRM_PHRASE}"')
    return await run_in_threadpool(reset_content)
