# Routing, admission and recovery

A valid chat request spends one request token before the security checks, including cache hits and blocked prompts. Guardrails protect the input before automatic routing. The selected primary model and provider determine the cache partition. A hit skips all upstream attempts. A miss enters the provider's circuit breaker.

## Run the local demo

Provision the embedding weights and two Ollama models for native use. Both defaults stay on the configured upstream, initially Ollama on loopback.

```powershell
uv sync --locked
uv run --locked python -m sentinel_llm.infrastructure.download_model
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:7b
uv run --locked uvicorn sentinel_llm.main:create_app --factory --no-access-log
```

From another PowerShell window, inspect the routing and rate headers.

```powershell
$body = @{
    model = "auto"
    messages = @(@{role = "user"; content = "Analyze tradeoffs in distributed systems."})
    stream = $true
}
$body | ConvertTo-Json -Depth 5 -Compress | curl.exe -sS -i -N -H "Content-Type: application/json" --data-binary "@-" http://127.0.0.1:8000/v1/chat/completions
```

For a demonstration without an LLM, run the integration tests below. They start loopback HTTP servers on ephemeral ports.

```powershell
uv run --locked pytest -vs tests/test_live.py -k "routing or breaker or fallback"
uv run --locked pytest -q tests/test_traffic.py tests/test_routing.py
```

## Model selection

| Requested model | Behavior |
| --- | --- |
| `auto` | Select a route from the masked input |
| `simple` | Try `qwen2.5:0.5b`, then `qwen2.5:7b` by default |
| `complex` | Try `qwen2.5:7b`, then `qwen2.5:0.5b` by default |
| Another configured route | Try its ordered list of provider and model pairs |
| Any other name | Pass the explicit model through to the default provider |

Automatic routing prioritizes complex prompts containing code fences, engineering keywords, tool definitions, non-text messages or more than 1,400 characters of conversation. The router otherwise compares the last message with configured examples using cosine similarity. It selects the closest example above the configured threshold or the simple route if confidence is low. The local model is English-oriented. Evaluate examples and thresholds for other languages.

Example embeddings are computed once on first use. The cache and router share a FastEmbed instance, and a classification vector can also serve the cache lookup. With missing weights, the router uses the deterministic rules and the cache bypasses lookup. A request marked `no-store` can still use local inference for routing.

## Configure independent endpoints

Each environment variable containing JSON replaces its entire map. The following settings use a second local service on port 11435. A second endpoint must actually be running there. Inside Compose use a service DNS name reachable from the gateway container. Restart after configuration changes.

```dotenv
SENTINEL_PROVIDERS='{"standby":{"base_url":"http://127.0.0.1:11435/v1","api_key":""}}'
SENTINEL_ROUTES='{"simple":[{"model":"qwen2.5:0.5b"},{"provider":"standby","model":"qwen2.5:3b"}],"complex":[{"model":"qwen2.5:7b"},{"provider":"standby","model":"qwen2.5:7b"}]}'
SENTINEL_ROUTE_EXAMPLES='{"simple":["Translate this text","Resume este correo"],"complex":["Analyze tradeoffs in distributed systems","Encuentra una condición de carrera"]}'
```

Each provider has its own HTTP pool and credentials. An alternate provider never inherits the default bearer token. A remote endpoint receives masked prompts, subject to the [recognizer limits](security.md). Only configure services authorized to receive those messages. Enable [authentication and budgets](finops.md) before sharing the gateway. Route aliases are selectable by callers.

## Failure handling

Transient network failures, timeouts, HTTP 429 and 5xx can advance to another target. HTTP 429 and a provider retry delay skip further attempts against the same provider for this request. Client and credential errors stop dispatch. Configure an independent endpoint to survive a provider-wide outage. The two default models share a single circuit.

The circuit starts closed. Three consecutive transient failures open it for 30 seconds by default. After cooldown, one half-open probe can proceed. Success closes the circuit. Failure or cancellation of a probe opens it again. A finite probe lease allows recovery if a worker disappears. A generation counter ignores late completions from older attempts. If all targets are unavailable because of open circuits, the gateway returns HTTP 503 with `Retry-After`.

The dispatcher waits for the first SSE data event before sending response headers. Comments alone cannot commit a response. After commitment, an interrupted stream emits a sanitized error and terminates without switching providers or fabricating a success marker. A fallback never writes into the primary cache partition.

Retries against the same target default to zero. Enable up to three for workloads where duplicate generation is acceptable. Delay is sampled uniformly between zero and `backoff_s * 2 ** retry_index`. A provider may already have processed a timed-out request.

## Token bucket and state

A bucket holds 60 requests by default and refills continuously at one per second. Strict mode scopes the bucket to a verified tenant and key ID. Open mode hashes the Authorization header, X-API-Key or client IP in that order and accepts unverified identifiers. The gateway returns HTTP 429 with a whole-second `Retry-After` when the bucket is empty. Budget rejection uses HTTP 402.

Compose starts a private Redis service. For native use set `SENTINEL_REDIS_URL` to an existing server or leave it unset for process-local state. The Redis implementation uses [atomic Lua scripts](https://redis.io/docs/latest/develop/programmability/eval-intro/) and the Redis server clock for admission and breaker transitions.

If Redis is unreachable, the gateway uses local state and retries Redis after five seconds. Each worker has its own local buckets, bounded to 10,000 identities. Local state is independent of Redis. A transition may temporarily permit a fresh burst or another probe. Monitor the backend header. The Lua tests use fakeredis with a Lua runtime and a real client connection-refusal test checks degradation.

| Signal | Interpretation |
| --- | --- |
| X-Route, X-Provider | Selected route and serving provider alias |
| X-Upstream-Attempts | Actual upstream calls, including retries. Zero on cache hits |
| X-Fallback | Whether a later route target served the response |
| X-RateLimit-Limit, X-RateLimit-Remaining | Bucket capacity and remaining whole request tokens |
| X-RateLimit-Backend | redis or memory |
| Retry-After | Seconds until a blocked request may be tried again |

See [the environment template](../.env.example) for threshold, refill, capacity, lease, cooldown and retry settings.
