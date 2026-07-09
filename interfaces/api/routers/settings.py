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
_DEFAULT_VISIBLE_KEYS = {
    "openai_base_url": "",
    "openai_draft_model": "gpt-5.4-mini",
    "openai_polish_model": "gpt-5.5",
    **{k: "" for k in _SECRET_KEYS if k != "api_token"},  # api_token is always already set
}


@router.get("/settings")
async def get_settings():
    s = {**_DEFAULT_VISIBLE_KEYS, **config._load_settings()}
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
