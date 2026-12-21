# Run Sentinel-LLM locally

The gateway exposes `POST /v1/chat/completions`, `GET /v1/usage/{request_id}` and `GET /healthz`. Health reports process liveness. Use a chat request to verify a model. Keep open mode on loopback. See [API keys, receipts and budgets](finops.md), [security guardrails](security.md) and [routing, rate limits and recovery](routing-and-resilience.md).

## Run without containers

Install Python 3.12 and uv. Start Ollama locally and download a model once. Substitute any installed chat model in both the pull command and the request.

```powershell
uv sync --locked
uv run --locked python -m sentinel_llm.infrastructure.download_model
ollama pull qwen2.5:0.5b
uv run uvicorn sentinel_llm.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or use the requests below.

The model installer verifies the local FastEmbed weights. Skip it to run the proxy without caching. See [semantic cache](semantic-cache.md) for the offline TCP demo, isolation rules and optional Qdrant server.

## Run with Compose

Docker Compose starts Redis, the ARQ evaluation worker and an isolated Ollama service with a persistent model volume. By default only the gateway publishes a host port. Model downloads require network access. See [traces, metrics and evaluation](observability.md) for the optional Jaeger profile and the local evaluation mode.

```powershell
docker compose config --quiet
uv run --locked python -m sentinel_llm.infrastructure.download_model
docker compose up -d --build --wait
docker compose exec ollama ollama pull qwen2.5:0.5b
docker compose ps
```

Run `docker compose down` to stop the stack and keep the model volume.

## Configure the provider

Copy `.env.example` to `.env` to override defaults. Native runs use `http://127.0.0.1:11434/v1`. Compose uses `http://ollama:11434/v1`. For a remote provider set `SENTINEL_UPSTREAM_BASE_URL` to its HTTPS API base including the version path, and set `SENTINEL_UPSTREAM_API_KEY`. The gateway appends `/chat/completions` and supplies its own bearer token. It ignores the caller's credentials. Restart after changes. Prompts leave the machine when a remote provider is configured.

Each process shares an HTTP connection pool. Set both connection limits when reducing the pool below 20. The read timeout applies between chunks, so a healthy stream can run longer than this value.

## Try both response modes

Run from another PowerShell window. The streaming command uses curl's unbuffered output.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/healthz
$chat = @{
    model = "qwen2.5:0.5b"
    messages = @(@{role = "user"; content = "Name two planets."})
    stream = $false
}
$url = "http://127.0.0.1:8000/v1/chat/completions"
Invoke-RestMethod -Method Post -Uri $url -ContentType "application/json" -Body ($chat | ConvertTo-Json -Depth 5)
$chat.stream = $true
$chat | ConvertTo-Json -Depth 5 -Compress | curl.exe -sS -N -H "Content-Type: application/json" --data-binary "@-" $url
```

Check for a final `data: [DONE]` on successful streams. Before streaming starts, errors use HTTP status codes with a JSON error object. Once headers are committed, a failed upstream read emits an SSE data event containing an error object and closes the stream. Use the `X-Request-ID` header to correlate responses with JSON request logs.

## Verify without an LLM

```powershell
uv sync --locked
uv run ruff format --check
uv run ruff check
uv run mypy --strict
uv run pytest -q
uv run pytest -vs tests/test_live.py
```

The unit tests use HTTPX MockTransport. The integration tests start two Uvicorn servers on ephemeral loopback ports. The upstream test server waits for proof that the client received the first SSE event before sending the final event. The disconnect test limits the pool to one connection and makes a second request after the stream is cancelled. These tests exercise transport behavior without measuring model latency.
