# API keys, usage receipts and budgets

## Start a local session

The default development mode accepts requests without credentials and records usage under `local`. Keep this mode on loopback. Configure `SENTINEL_AUTH_REQUIRED=true` on every shared deployment so an empty key registry denies all calls. Configuring any tenants or keys also activates authentication. Health checks stay public.

For a fresh PowerShell session, generate a temporary server secret and issue a caller key. The following example captures the only copy of the bearer credential in `$issued[0]`. The gateway receives only its HMAC-SHA256 digest, a stable ID and the tenant policy.

```powershell
$env:SENTINEL_AUTH_SECRET = uv run --locked python -c "import secrets; print(secrets.token_hex(32))"
$issued = @(uv run --locked python -m sentinel_llm.application.auth)
if ($LASTEXITCODE -ne 0 -or $issued.Count -ne 2) { throw "Key generation failed" }
$env:SENTINEL_AUTH_REQUIRED = "true"
$env:SENTINEL_TENANTS = '{"team":{"budget_usd":"25","soft_limit":"0.8"}}'
$env:SENTINEL_API_KEYS = @{
    demo = @{ tenant="team"; digest=$issued[1].Split(" ")[1]; budget_usd="5" }
} | ConvertTo-Json -Depth 4 -Compress
$headers = @{ Authorization=$issued[0] }
```

Start the gateway with the [local development command](local-development.md) in the configured environment. Use `$headers` with `Invoke-WebRequest` from the issuing session. In a persistent deployment, provision the server secret from a secret manager, deliver each bearer token privately and keep the same server secret across workers and restarts. Never put a client token in the gateway configuration, source control or logs.

Use `uv run --locked python -m sentinel_llm.application.auth` again to rotate a key. Replace its digest under the same ID to retain spend. Set `enabled` to `false` on a key or tenant to disable it. Restart all workers after changes. Server secret rotation requires new digests for all keys. Use TLS outside loopback. Only a single valid `Authorization: Bearer …` header is accepted in strict mode. Invalid credentials receive HTTP 401.

## Configure prices

`SENTINEL_PRICES` replaces the whole catalog. Include every allowed model, including fallback targets. A `provider/model` entry takes precedence over the model name alone. The two default local Qwen models have zero prices. In strict mode missing prices produce HTTP 400 before inference. In open mode the cost is labeled `unpriced`.

This example uses illustrative USD prices per million tokens for a model called `demo`.

```powershell
$env:SENTINEL_PRICES = '{"demo":{"input_usd_per_million":"1.5","output_usd_per_million":"3.75","encoding":"cl100k_base"}}'
```

Costs are stored in integer units of 10⁻¹² USD. For 12 input tokens and 3 output tokens the charge is `(12 × 1.5 + 3 × 3.75) / 1,000,000 = 0.00002925 USD`. The catalog covers input and output rates only. Provider-specific discounts, tools billed per call and taxes require separate reconciliation.

## Follow a request

1. The gateway checks both budgets. Available funds equal the smaller remaining balance after outstanding reservations. An omitted budget is unlimited. Limits are cumulative, with no scheduled reset.
2. Before a priced upstream attempt, one SQL transaction reserves funds for both limited accounts. Zero-price and unpriced local attempts skip monetary holds. For budgeted text calls, the input allowance uses serialized UTF-8 bytes plus framing headroom. The output allowance uses `n` times `max_tokens` or `max_completion_tokens`. When omitted the gateway sets `max_tokens` to `SENTINEL_DEFAULT_OUTPUT_TOKENS` (1024). A conservative reservation can reject a request that would have produced a shorter answer.
3. An exhausted account or insufficient reservation returns HTTP 402. HTTP 429 indicates rate limiting. A failed attempt before delivery releases the hold. A fallback gets a new reservation at its own price. Cache hits recheck both budgets from a SQL snapshot before queueing a zero-token, zero-cost receipt. On file SQLite, a positive in-process balance can skip a preliminary SQL read. A concurrent external write may therefore allow a lookup, but SQL rejects the request before any cache replay or provider dispatch.
4. The gateway settles once against reported usage or a labeled estimate. The `budget_soft_limit` JSON event fires when spend crosses `soft_limit` (default 0.8). The response includes `X-Budget-Warning: soft-limit` at or above this threshold. A provider that exceeds the allowance can cause an overrun. The gateway records the charge, logs `reservation_overrun` and blocks further calls if exhausted.

### Read the final cost

JSON responses include `X-Input-Tokens`, `X-Output-Tokens`, `X-Cost-USD` and `X-Usage-Source`. Limited accounts also receive `X-Budget-Remaining` in USD. In strict mode, `X-Usage-Receipt` points to `GET /v1/usage/{request_id}`. Use the same authenticated key to read it. Other keys receive HTTP 404, including keys in the same tenant.

Live SSE headers report `pending` and `X-Cost-Reserved-USD` because the response starts before generation finishes. Fetch the receipt after `[DONE]` for the final cost and current balance. The gateway requests [streamed usage](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/) for priced models. It uses the last cumulative totals once. Interrupted streams use the observed portion and a `partial_` source prefix. Providers can charge for tokens the gateway never received.

For missing totals, the gateway reassembles text fragments per choice and field before tokenization. Install local vocabularies once with `uv run --locked python -m sentinel_llm.infrastructure.tokenizer` before starting the service. Choose `cl100k_base` or `o200k_base` per model. The source is `estimated` because chat framing and model tokenizers vary. Without vocabularies or over 1 MiB of captured output, the fallback uses UTF-8 byte counts labeled `byte_estimate`.

## Persistence and recovery

- Native runs use `sqlite+aiosqlite:///./sentinel.db`. Compose stores SQLite in the `accounting` volume. For isolated tests use `SENTINEL_DATABASE_URL=sqlite+aiosqlite:///:memory:` in one process.
- For PostgreSQL, provision `POSTGRES_PASSWORD`, run `docker compose --profile postgres up -d --wait postgres` and set the gateway's `SENTINEL_DATABASE_URL` to `postgresql+asyncpg://sentinel:<URL-encoded-password>@postgres:5432/sentinel` inside the Compose network. Then start the gateway. Use the same database for all replicas.
- SQLite uses WAL on disk. Paid file-backed transactions use `BEGIN IMMEDIATE` with full synchronization in a worker thread. Free receipts are batched. A hard stop can discard unflushed zero-cost rows. A receipt read on the originating worker forces a flush. Other replicas see the row after commit.
- SQL owns reservations and receipts. Database errors during admission return HTTP 503. A startup and periodic sweeper marks stale pending records as `expired`, releases the original held amount on both accounts and republishes their revisions. See [operations](operations.md) for lease timing and provider reconciliation.
- With `SENTINEL_REDIS_URL` configured, Lua atomically publishes versioned `spent` and `held` counters after each commit under `sentinel:{finops}:v1:tenant:<tenant>` and `sentinel:{finops}:v1:key:<tenant>:<id>`. During Redis outages the mirror stays in memory. A subsequent successful write refreshes affected accounts. SQL still enforces the limits.

Run `uv run --locked pytest -v tests/test_finops.py tests/test_live.py -k finops` to exercise the local accounting and TCP tests without a paid provider.
