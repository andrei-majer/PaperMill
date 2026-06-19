from fastapi import APIRouter, Depends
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


@router.get("/settings")
async def get_settings():
    s = dict(config._load_settings())
    for k in _SECRET_KEYS:
        if k in s:
            s[k] = "set" if s[k] else "unset"
    return s


@router.put("/settings")
async def put_settings(body: dict):
    config.save_settings(body)
    return {"saved": True}
