from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from sentinel_llm.api.logging import RequestLog, configure_logging
from sentinel_llm.api.routes import router
from sentinel_llm.application.chat import GatewayError
from sentinel_llm.application.guardrails import GuardedProvider
from sentinel_llm.infrastructure.provider import OpenAIProvider, build_client
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.vector_cache import Encoder, open_cache


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    encoder: Encoder | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        config = settings or Settings()
        async with build_client(config, transport) as client, open_cache(config, encoder) as cache:
            application.state.provider = GuardedProvider(
                OpenAIProvider(client), restore=config.restore_pii, cache=cache
            )
            yield

    app = FastAPI(title="Sentinel-LLM", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestLog)
    app.include_router(router)

    @app.exception_handler(GatewayError)
    async def gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        request.state.error_code = exc.code
        request.state.guardrail_rule = exc.rule
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else {}
        return JSONResponse(exc.payload(), status_code=exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, _: RequestValidationError) -> JSONResponse:
        error = GatewayError(
            400, "invalid_request", "Invalid chat request. Check model and messages."
        )
        return await gateway_error(request, error)

    return app
