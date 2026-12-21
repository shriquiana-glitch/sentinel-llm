import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import cast
from uuid import uuid4

import httpx
import pytest
from fakeredis.aioredis import FakeRedis
from pydantic import SecretStr, ValidationError

from sentinel_llm.application.auth import Authenticator
from sentinel_llm.application.usage import TokenMeter
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.finops import Budget, Key, Price, Usage, signature, usd
from sentinel_llm.domain.routing import Target
from sentinel_llm.infrastructure.ledger import open_ledger
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.tokenizer import offline_encoding
from sentinel_llm.main import create_app

PATH = "/v1/chat/completions"
BODY = {"model": "metered", "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 1}
SECRET = SecretStr("synthetic-pepper-1234567890-abcdef")
TOKEN = "synthetic-client-key"
OTHER = "synthetic-other-key"


def auth(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": "Bearer " + token}


def policy(key: str = "0.01", tenant: str = "0.02") -> Settings:
    price = Price(input_usd_per_million=Decimal(0), output_usd_per_million=Decimal("1000"))
    return Settings(
        auth_required=True,
        auth_secret=SECRET,
        api_keys={
            "one": Key(tenant="alpha", digest=signature(TOKEN, SECRET), budget_usd=Decimal(key)),
            "two": Key(tenant="alpha", digest=signature(OTHER, SECRET), budget_usd=Decimal(key)),
            "disabled": Key(tenant="alpha", digest=signature("disabled", SECRET), enabled=False),
        },
        tenants={"alpha": Budget(budget_usd=Decimal(tenant))},
        prices={"metered": price},
    )


def reply(output: int = 1) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": output},
        },
    )


@asynccontextmanager
async def session(
    config: Settings, handler: Callable[[httpx.Request], httpx.Response]
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(config, transport=httpx.MockTransport(handler))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway"
        ) as client,
    ):
        yield client


def test_decimal_catalog_and_invalid_credentials() -> None:
    price = Price(input_usd_per_million=Decimal("0.000001"), output_usd_per_million=Decimal("0.15"))
    assert usd(price.cost(1, 3)) == "0.000000450001"
    assert TOKEN not in repr(policy()) and SECRET.get_secret_value() not in repr(policy())
    with pytest.raises(ValidationError):
        Settings(auth_required=True)
    with pytest.raises(ValidationError):
        Key(tenant="alpha", digest=TOKEN)
    with pytest.raises(ValidationError):
        Settings(auth_secret=SECRET, api_keys=policy().api_keys)
    with pytest.raises(ValidationError):
        Budget(budget_usd=Decimal("-1"))


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("Authorization", "Basic synthetic-client-key")],
        [("Authorization", "Bearer wrong")],
        [("Authorization", "Bearer disabled")],
        [("X-API-Key", TOKEN)],
        [("Authorization", "Bearer " + TOKEN)] * 2,
    ],
)
async def test_invalid_auth_never_reaches_provider(headers: list[tuple[str, str]]) -> None:
    def reject(_: httpx.Request) -> httpx.Response:
        pytest.fail("Unauthorized provider request")

    async with session(policy(), reject) as client:
        response = await client.post(PATH, json=BODY, headers=headers)
    assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
    assert TOKEN not in response.text


async def test_alert_exact_cost_and_exhausted_key(capsys: pytest.CaptureFixture[str]) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "authorization" not in request.headers
        return reply(json.loads(request.content)["max_tokens"])

    async with session(policy(), handle) as client:
        first = await client.post(PATH, headers=auth(), json={**BODY, "max_tokens": 8})
        assert first.headers["x-cost-usd"] == "0.008"
        assert first.headers["x-input-tokens"] == "7"
        assert first.headers["x-output-tokens"] == "8"
        assert first.headers["x-budget-remaining"] == "0.002"
        assert first.headers["x-budget-warning"] == "soft-limit"
        receipt_path = "/v1/usage/" + first.headers["x-request-id"]
        assert (await client.get(receipt_path, headers=auth(OTHER))).status_code == 404
        assert (await client.get(receipt_path, headers=auth())).json()["cost_usd"] == "0.008"
        assert (
            await client.post(PATH, headers=auth(), json={**BODY, "max_tokens": 2})
        ).status_code == 200
        blocked = await client.post(PATH, headers=auth(), json=BODY)
        assert blocked.status_code == 402 and blocked.headers["x-budget-remaining"] == "0"
        assert (await client.post(PATH, headers=auth(OTHER), json=BODY)).status_code == 200
        assert calls == 3
    logs = capsys.readouterr().out
    assert TOKEN not in logs and SECRET.get_secret_value() not in logs
    assert logs.count("budget_soft_limit") == 1


async def test_price_scope_reservation_release_and_unpriced_model() -> None:
    config = policy("1", "1")
    config.prices["default/metered"] = Price(
        input_usd_per_million=Decimal("1.5"), output_usd_per_million=Decimal("3.75")
    )
    statuses = iter((503, 200))

    def handle(_: httpx.Request) -> httpx.Response:
        return reply(2) if next(statuses) == 200 else httpx.Response(503)

    async with session(config, handle) as client:
        assert (
            await client.post(PATH, headers=auth(), json={**BODY, "model": "unknown"})
        ).status_code == 400
        assert (await client.post(PATH, headers=auth(), json=BODY)).status_code == 503
        result = await client.post(PATH, headers=auth(), json={**BODY, "max_tokens": 10})
        assert result.headers["x-cost-usd"] == "0.000018"
        assert result.headers["x-budget-remaining"] == "0.999982"


async def test_redis_mirror_settlement_idempotence_and_reordered_updates() -> None:
    config = policy()
    user = Authenticator(config).authenticate([auth()["Authorization"]])
    redis = FakeRedis()
    try:
        async with open_ledger(config.database_url.get_secret_value(), redis) as ledger:
            accepted, before = await ledger.reserve(user, "request", "default", "metered", 200)
            assert accepted
            final = await ledger.finish(user, "request", Usage(1, 2, "provider"), 150)
            duplicate = await ledger.finish(user, "request", Usage(1, 2, "provider"), 150)
            assert final == duplicate
            await ledger._publish(before)
            for account in final.accounts:
                key = "sentinel:{finops}:v1:" + account.account
                assert await cast(Awaitable[object], redis.hget(key, "spent")) == b"150"
                assert await cast(Awaitable[object], redis.hget(key, "held")) == b"0"
                assert ledger.counters[account.account].spent == 150
    finally:
        await redis.aclose()


async def test_file_database_restart_and_two_workers() -> None:
    # A private directory avoids sharing pytest's system temp root across Windows identities.
    import tempfile

    user = Authenticator(policy("0.001", "0.001")).authenticate([auth()["Authorization"]])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "usage.db"
        url = "sqlite+aiosqlite:///" + path.as_posix()
        async with open_ledger(url, None) as first, open_ledger(url, None) as second:
            ids = [uuid4().hex for _ in range(8)]
            results = await asyncio.gather(
                *(
                    (first if i % 2 else second).reserve(user, rid, "default", "metered", 10**9)
                    for i, rid in enumerate(ids)
                )
            )
            assert sum(ok for ok, _ in results) == 1
            rid = ids[next(i for i, (ok, _) in enumerate(results) if ok)]
            await first.finish(user, rid, Usage(2, 1, "provider"), 10**9)
        async with open_ledger(url, None) as restarted:
            accepted, after = await restarted.reserve(user, "another", "default", "metered", 10**9)
            assert not accepted and after.remaining == 0
            assert (await restarted.receipt(user, rid) or {})["cost_usd"] == "0.001"


def test_fragmented_token_and_repeated_usage() -> None:
    meter = TokenMeter(ChatRequest.model_validate(BODY), "cl100k_base")
    for text in ("Hel", "lo"):
        meter.feed({"choices": [{"delta": {"content": text}}]})
    estimate = meter.usage()
    if offline_encoding("cl100k_base"):
        assert estimate.completion == 1 and estimate.source == "estimated"
    else:
        assert estimate.completion == 5 and estimate.source == "byte_estimate"
    for output in (1, 5, 5):
        meter.feed({"usage": {"prompt_tokens": 12, "completion_tokens": output}})
    assert meter.usage() == Usage(12, 5, "provider")


async def test_reprice_fallback_and_release_original_hold() -> None:
    config = policy("0.002", "0.002")
    config.routes["simple"] = (Target(model="metered"), Target(model="other"))
    config.prices["other"] = Price(
        input_usd_per_million=Decimal(0), output_usd_per_million=Decimal(2000)
    )
    calls: list[str] = []

    def fallback(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        return httpx.Response(500) if model == "metered" else reply()

    async with session(config, fallback) as client:
        r = await client.post(PATH, headers=auth(), json={**BODY, "model": "simple"})
        assert r.headers["x-cost-usd"] == "0.002"
        assert r.headers["x-budget-remaining"] == "0"
        data = (await client.get(r.headers["x-usage-receipt"], headers=auth())).json()
        assert data["model"] == "other" and calls == ["metered", "other"]


async def test_cache_hit_is_free_and_isolated() -> None:
    class Encoder:
        dimension = 2

        def encode(self, text: str) -> list[float]:
            return [0.0, 1.0]

    config = policy()
    config.cache_enabled = True
    app = create_app(config, encoder=Encoder(), transport=httpx.MockTransport(lambda _: reply()))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        first = await client.post(PATH, json=BODY, headers=auth())
        hit = await client.post(PATH, json=BODY, headers=auth())
        other = await client.post(PATH, json=BODY, headers=auth(OTHER))
        assert first.headers["x-cache"] == other.headers["x-cache"] == "MISS"
        assert hit.headers["x-cache"] == "HIT"
        assert hit.headers["x-cost-usd"] == "0"
        assert hit.headers["x-budget-remaining"] == first.headers["x-budget-remaining"]


async def test_interrupted_stream_records_partial_charge() -> None:
    def broken(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"choices":[{"delta":{"content":"Hi "}}],'
                '"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
            ),
        )

    async with session(policy(), broken) as client:
        response = await client.post(
            PATH, headers=auth(), json={**BODY, "stream": True, "max_tokens": 5}
        )
        assert "incomplete_stream" in response.text
        receipt = await client.get(response.headers["x-usage-receipt"], headers=auth())
        assert receipt.json()["source"] == "partial_provider"
        assert receipt.headers["x-cost-usd"] == "0.001"
        assert receipt.headers["x-budget-remaining"] == "0.009"


async def test_hard_reservation_rejects_before_inference() -> None:
    def unexpected(_: httpx.Request) -> httpx.Response:
        pytest.fail("Insufficient budget must not reach provider")

    async with session(policy(), unexpected) as client:
        response = await client.post(PATH, headers=auth(), json={**BODY, "max_tokens": 6, "n": 2})
        assert response.status_code == 402
        assert response.headers["x-budget-remaining"] == "0.01"
