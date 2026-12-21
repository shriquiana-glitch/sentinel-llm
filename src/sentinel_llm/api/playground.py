"""Same-origin playground. Debug records are scoped to a single browser run."""

import re
import secrets
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from sentinel_llm.api.routes import authenticate
from sentinel_llm.application.cache import digest
from sentinel_llm.application.chat import GatewayError
from sentinel_llm.domain.privacy import Privacy

router = APIRouter(include_in_schema=False)
_PAGE = Path(__file__).with_name("playground.html")
_PRIVATE = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def run_key(token: str, request_id: str, tenant: str, key_id: str) -> str | None:
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        return None
    return digest([token, request_id, tenant, key_id])


@router.get("/ui")
def playground() -> HTMLResponse:
    nonce = secrets.token_urlsafe(24)
    policy = (
        f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; "
        "form-action 'none'"
    )
    return HTMLResponse(
        _PAGE.read_text(encoding="utf-8").replace("__NONCE__", nonce),
        headers={**_PRIVATE, "Content-Security-Policy": policy},
    )


class Preview(BaseModel):
    text: str = Field(min_length=1, max_length=4096)


@router.post("/ui/preview")
def preview(request: Request, body: Preview) -> JSONResponse:
    authenticate(request)
    privacy = Privacy(False)
    # Suppress the random marker namespace and any request-local restoration map.
    return JSONResponse({"text": privacy.output(privacy.mask(body.text))}, headers=_PRIVATE)


@router.get("/ui/log/{request_id}")
async def record(request: Request, request_id: str) -> JSONResponse:
    user = authenticate(request)
    key = run_key(request.headers.get("x-playground-id", ""), request_id, user.tenant, user.key_id)
    event = request.app.state.ui_events.get(key) if key else None
    if not event:
        raise GatewayError(404, "event_not_found", "Request event unavailable.")
    return JSONResponse(event, headers=_PRIVATE)
