import secrets
from fastapi import Header, HTTPException
import config


async def require_token(x_api_token: str | None = Header(default=None)) -> None:
    expected = config.API_TOKEN or ""
    provided = x_api_token or ""
    if not expected or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")
