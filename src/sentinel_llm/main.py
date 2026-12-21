from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from sentinel_llm.api.logging import RequestLog, configure_logging
from sentinel_llm.api.playground import router as playground_router
from sentinel_llm.api.routes import router
from sentinel_llm.application.auth import Authenticator
from sentinel_llm.application.cache import ExpiringLRU, digest
from sentinel_llm.application.chat import GatewayError
from sentinel_llm.application.dispatch import Dispatcher, Endpoint
from sentinel_llm.application.evaluation import open_evaluations
from sentinel_llm.application.guardrails import GuardedProvider
from sentinel_llm.application.traffic import Traffic
from sentinel_llm.domain.routing import SemanticRouter
from sentinel_llm.infrastructure.ledger import open_ledger
from sentinel_llm.infrastructure.notifier import open_notifier
from sentinel_llm.infrastructure.provider import OpenAIProvider, build_client
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.telemetry import open_telemetry
from sentinel_llm.infrastructure.traffic import open_traffic
from sentinel_llm.infrastructure.vector_cache import Encoder, SharedEmbeddings, open_cache


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    encoder: Encoder | None = None,
    traffic: Traffic | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        config = settings or Settings()
        embeddings = SharedEmbeddings(config.embedding_dir, encoder)
        async with AsyncExitStack() as stack:
            telemetry = await stack.enter_async_context(open_telemetry(config))
            application.state.telemetry = telemetry
            application.state.ui_events = ExpiringLRU[dict[str, object]](256)
            control = traffic or await stack.enter_async_context(open_traffic(config))
            application.state.traffic = control
            application.state.auth = Authenticator(config)
            application.state.config = config
            application.state.notifier = await stack.enter_async_context(open_notifier(config))
            application.state.ledger = await stack.enter_async_context(
                open_ledger(
                    config.database_url.get_secret_value(),
                    getattr(control, "redis", None),
                    config=config,
                    notifier=application.state.notifier,
                )
            )
            application.state.evaluations = await stack.enter_async_context(
                open_evaluations(
                    config, application.state.ledger, telemetry, getattr(control, "redis", None)
                )
            )
            cache = await stack.enter_async_context(open_cache(config, embeddings))
            router = SemanticRouter(
                config.routes,
                config.route_examples,
                embeddings,
                config.route_threshold,
                config.route_max_chars,
            )
            configs = {"default": config}
            for name, provider in config.providers.items():
                configs[name] = config.model_copy(
                    update={
                        "upstream_base_url": provider.base_url,
                        "upstream_api_key": provider.api_key,
                    }
                )
            endpoints: dict[str, Endpoint] = {}
            for name, settings_ in configs.items():
                client = await stack.enter_async_context(build_client(settings_, transport))
                identity = digest(
                    [
                        name,
                        str(settings_.upstream_base_url),
                        settings_.upstream_api_key.get_secret_value(),
                    ]
                )
                endpoints[name] = Endpoint(OpenAIProvider(client), identity)
            dispatcher = Dispatcher(
                endpoints, control, config.max_retries, config.backoff_s, config.read_timeout_s
            )
            application.state.provider = GuardedProvider(
                dispatcher,
                router,
                restore=config.restore_pii,
                cache=cache,
                memo_entries=config.vector_memo_entries,
                memo_ttl=min(config.l1_ttl_s, config.cache_ttl_s),
            )
            yield

    app = FastAPI(title="Sentinel-LLM", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestLog)
    app.include_router(router)
    app.include_router(playground_router)

    @app.exception_handler(GatewayError)
    async def gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        request.state.error_code = exc.code
        request.state.guardrail_rule = exc.rule
        headers = {"Cache-Control": "no-store"}
        if exc.status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        if bill := getattr(request.state, "bill", None):
            headers.update(bill.headers())
        if limit := getattr(request.state, "limit", None):
            headers.update(limit.headers())
        if exc.retry_after:
            headers["Retry-After"] = exc.retry_after
        return JSONResponse(exc.payload(), status_code=exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, _: RequestValidationError) -> JSONResponse:
        error = GatewayError(
            400, "invalid_request", "Invalid chat request. Check model and messages."
        )
        return await gateway_error(request, error)

    return app
