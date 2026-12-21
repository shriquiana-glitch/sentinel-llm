# Semantic cache

The gateway embeds the last user message with a local, quantized BGE Small English model and queries Qdrant by cosine similarity. The model produces 384-dimensional vectors. The default Qdrant instance lives in the gateway process and starts empty. Each worker owns a separate cache.

## Reproduce the TCP demonstration

Install Python 3.12 and uv. Run the following commands from the repository root.

```powershell
uv sync --locked
uv run --locked python -m sentinel_llm.infrastructure.download_model
uv run --locked pytest -vs "tests/test_live.py::test_live_semantic_cache[fastembed]"
```

The installer downloads six files from a [pinned model revision](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q/tree/aa8f8b060edb00e03bfdd08813a2949946c8ba55), verifies SHA-256 checksums and reuses valid files in `.models/bge-small-en-v1.5`. The weights are excluded from Git and Docker builds. Provision them once before starting the gateway. Inference and startup use local files only. If initialization fails, requests bypass the cache until the next restart.

The integration test starts a gateway and an HTTP provider fixture on loopback. It uses real FastEmbed inference and an in-memory Qdrant collection. It requires no Docker daemon, API key or LLM. Without weights the normal test suite skips only the real-encoder case and still exercises Qdrant and both HTTP hops with deterministic vectors.

| Request | Expected X-Cache | Observed cosine in the local demonstration |
| --- | --- | --- |
| What is the capital of France? | MISS | Empty collection |
| Which city is the capital of France? | HIT | 0.959356 |
| Same paraphrase with streaming enabled | HIT | 0.959356 |
| How can I bake a sourdough loaf? | MISS | 0.290749 |
| Original question with different system instructions, temperature or model | MISS | Separate context |
| Original question with Cache-Control no-store | BYPASS | No lookup |

The first three requests made one upstream call in this fixture. See the [measured load test](benchmarks.md) for the latency and modeled cost of a controlled mix of requests.

## Isolation and lifecycle

1. Both input guards run before lookup. Blocked requests return HTTP 403. Requests with detected sensitive entities, even when restoration is enabled, bypass the cache. A client sending `Cache-Control: no-store` skips embedding, lookup and insertion. Upstream `no-store` blocks insertion.
2. Only single-choice text chat is eligible. Tools, multimodal input, structured output, stored completions, log probabilities and final questions over 480 UTF-8 bytes bypass reuse.
3. The scope is a digest of provider configuration, credential context, the complete chat history including system and developer messages, model and generation parameters. Authorization, X-API-Key, OpenAI-Organization and OpenAI-Project contribute to caller separation. The final user text is the vector search input. Streaming and the usage delivery option can vary. Qdrant filters by scope and expiry before selecting a neighbor.
4. Only protected assistant text with a successful stop reason is eligible. Stream misses pass through incrementally and require a final `[DONE]` before insertion. Answers with redaction markers, recognized sensitive data or more than 65,536 characters are excluded. The point payload holds the response text, opaque scope and expiry. It contains no original prompt, headers, upstream IDs or restoration map.
5. A hit receives a fresh completion ID and timestamp. SSE replay includes the assistant role, content deltas, stop reason, optional usage and one `[DONE]`. Usage on hits counts zero new upstream inference tokens. The gateway returns `X-Cache-Similarity` when it evaluated a candidate, including a score below the threshold. JSON logs expose cache status and similarity.

[Authenticated requests](finops.md) include the tenant and key ID in the cache partition. In open mode, callers sharing a client IP and headers can share a partition. Use `no-store` for sensitive or user-specific workloads and keep the gateway on loopback. Detection follows the [guardrail coverage limits](security.md). An embedding itself may reveal information. A high cosine score can still conflate different facts or intent. Validate the threshold on representative data, particularly outside English.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| SENTINEL_CACHE_ENABLED | true | Enable lookups when the local model is available |
| SENTINEL_CACHE_THRESHOLD | 0.95 | Minimum cosine similarity for reuse |
| SENTINEL_CACHE_TTL_S | 600 | Lifetime in seconds |
| SENTINEL_CACHE_MAX_ENTRIES | 1000 | FIFO capacity per in-memory worker |
| SENTINEL_EMBEDDING_DIR | .models/bge-small-en-v1.5 | Directory holding the verified model |
| SENTINEL_QDRANT_URL | unset | Optional Qdrant server URL |

Local mode uses exact search. The optional server profile uses a persistent collection with Qdrant's own indexing settings. On the server, expired points are excluded immediately and cleaned up on writes at most once per minute. Manage server disk capacity separately. Lookup and insertion errors are logged by exception class and leave the provider path available.

For the optional Compose deployment, provision the weights on the host, start Qdrant first and wait for it to become ready. Then run the gateway with the internal service URL.

```powershell
docker compose --profile vector up -d qdrant
$env:SENTINEL_QDRANT_URL = "http://qdrant:6333"
docker compose --profile vector up -d --build gateway ollama redis worker
```

In memory, expired entries are excluded by the query filter. At capacity, each write replaces the oldest point in place. This bounds Qdrant's allocated point IDs even when deleted vectors would otherwise leave tombstones. Expired payloads can remain in memory until overwritten or the process exits.

For the default in-memory deployment, leave the URL unset. See [local development](local-development.md) for Ollama setup and chat examples.
