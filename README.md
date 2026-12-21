# Sentinel-LLM

**Enterprise AI Gateway, Semantic Router & Autonomous LLMOps Control Plane**

[![Gateway CI](https://github.com/shriquiana-glitch/sentinel-llm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shriquiana-glitch/sentinel-llm/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](src/sentinel_llm/main.py)
[![Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?logo=ruff&logoColor=black)](.github/workflows/ci.yml)
[![mypy strict](https://img.shields.io/badge/mypy-strict-2A6DB2)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-2563EB)](LICENSE)

Sentinel-LLM gives applications a single OpenAI-compatible `POST /v1/chat/completions` endpoint for JSON and streaming responses. It centralizes decisions that otherwise drift across services. Which model should answer? What data can leave the process? Can this tenant afford the request? What happens if a provider fails mid-stream?

The gateway runs locally with Ollama, SQLite and an embedded vector index. Teams can add independent provider endpoints, shared state and background evaluation as they scale. The [benchmark](docs/benchmarks.md) shows why those choices matter. A semantic hit was slower than bypassing the cache with a 15 ms simulated provider delay and **54.0% faster** at 100 ms.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Engineering decisions](#engineering-decisions) · [Documentation](#documentation)

## Six technical pillars

| Pillar | Behavior |
| --- | --- |
| Identity and safety | Tenant-scoped Bearer keys verified with HMAC-SHA256, concurrent injection detection and PII masking, and output filtering across SSE boundaries. |
| Semantic routing | Explicit models, ordered aliases or `auto`. Complexity rules and local FastEmbed similarity select the configured tier. |
| Semantic reuse | Qdrant cosine search partitions answers by caller, provider, model, conversation and generation settings. Hits support JSON and SSE replay. |
| Traffic and recovery | Token buckets, per-provider circuit breakers, optional jittered retries and ordered fallback before the response starts. |
| FinOps | Atomic key and tenant reservations, fixed-point pricing, usage receipts and soft-limit alerts. SQL holds the authoritative balance. |
| Observability and evaluation | OpenTelemetry traces, Prometheus metrics, JSON request logs and sampled quality scoring with drift alerts. |

## Quickstart

Start from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/). The commands assume a clean checkout with default settings. Initial downloads require network access. Keep the default open development mode on loopback.

### Local with uv

Start Ollama locally. If the desktop service is inactive, run `ollama serve` in a separate terminal. Then run the following commands.

```sh
uv sync --locked
uv run --locked python -m sentinel_llm.infrastructure.download_model
ollama pull qwen2.5:0.5b
uv run --locked uvicorn sentinel_llm.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

The installer verifies the local BGE Small weights. Without those files the gateway bypasses vector caching and uses routing rules. The example requests name one model explicitly. Pull `qwen2.5:7b` as well before trying the default `auto` route.

### Docker Compose

Use Docker with Compose and run the embedding installer on the host. The gateway mounts `.models` read-only. Compose starts the gateway, Ollama, Redis and the ARQ worker. The model volume is independent of any native Ollama installation.

```sh
uv run --locked python -m sentinel_llm.infrastructure.download_model
docker compose config --quiet
docker compose up -d --build --wait
docker compose exec ollama ollama pull qwen2.5:0.5b
```

Run `docker compose down` to stop the services. Optional profiles add PostgreSQL, Qdrant server and Jaeger. See the [configuration template](.env.example) before changing endpoints or enabling authentication.

### Exercise the gateway

In another terminal, check process health and send a chat request. These curl examples use Bash quoting. [PowerShell examples](docs/local-development.md) are also available.

```bash
curl -fsS http://127.0.0.1:8000/healthz
curl -sS -i http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"qwen2.5:0.5b","temperature":0,"messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Inspect `X-Trace-ID`, `X-Request-ID`, `X-Cache` and `X-Upstream-Attempts`. A healthy process can still have an unavailable model. To exercise live streaming explicitly, bypass cache lookup and storage.

```bash
curl -sS -i -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Cache-Control: no-store' \
  --data-binary '{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"Name two planets."}]}'
```

A successful stream terminates with `data: [DONE]`. For a semantic reuse check, run this Python example in the project environment after the first curl request. It sends a paraphrase with the same model and temperature.

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "qwen2.5:0.5b",
        "temperature": 0,
        "messages": [{"role": "user", "content": "Which city is the capital of France?"}],
    },
    timeout=120,
    trust_env=False,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
print(response.headers["x-cache"], response.headers.get("x-cache-similarity"))
```

A hit requires a cacheable first answer and sufficient cosine similarity. A hit returns `X-Upstream-Attempts: 0` and zero inference cost. For a deterministic demonstration without Ollama, run `uv run --locked pytest -q tests/test_live.py -k semantic_cache`.

## Architecture

```mermaid
flowchart TD
    A["Client · JSON or SSE"] --> B["FastAPI · trace context and Bearer identity"]
    B --> C["Rate limit · token bucket"]
    C --> D["Check key and tenant balances"]
    D --> E["Parallel guardrails · mask PII and detect injection"]
    E --> F["Semantic router · rules and FastEmbed"]
    F --> G{"Scoped Qdrant lookup"}
    G -->|Hit| H["Zero-cost receipt and cached replay"]
    G -->|Miss or bypass| I["Circuit breaker and target selection"]
    I --> J["Reserve both budgets at target price"]
    J --> K["Pooled HTTPX · Ollama or compatible API"]
    K -->|Eligible failure before commit| L["Release hold and retry or fall back"]
    L --> I
    K -->|JSON or SSE| M["Meter usage and protect output"]
    M -->|Safe eligible answer| N["Write scoped cache entry"]
    M --> O["Settle actual or estimated charge"]
    H --> P["Client response completes"]
    O --> P
    H -.-> Q[("SQL ledger · SQLite or PostgreSQL")]
    J -.-> Q
    O -.-> Q
    Q -.-> R[("Redis spend mirror")]
    C -.-> S["Redis or local traffic state"]
    I -.-> S
    B -.-> T["Request and stage spans · Prometheus · JSON logs"]
    P -.-> T
    T -.-> U["OTLP/HTTP to Jaeger or test exporter"]
    P -.->|Eligible sample| V["ARQ over Redis or in-process queue"]
    V --> W["Heuristic or LLM judge"]
    W --> X["SQL score history and drift alerts"]
```

**Admission.** Invalid credentials return 401 in strict mode. Rate exhaustion returns 429, insufficient budget returns 402 and detected injection returns 403. An exhausted budget blocks even a potential cache hit. Each fallback target requires its own price and reservation.

**Streaming.** The gateway waits for the first upstream data event before committing the response. It forwards protected deltas during generation and settles before forwarding the successful terminal event. A failure after commitment ends the stream with an in-band error. The client never receives a second model's continuation.

**Accounting.** JSON responses expose `X-Cost-USD` and `X-Usage-Source`. Live SSE starts with pending usage and `X-Cost-Reserved-USD`. In strict mode, fetch the path in `X-Usage-Receipt` with the same key to obtain the final charge. Provider usage takes priority over labeled estimates. The default local model prices are zero.

**Operations.** `GET /metrics` exposes per-process Prometheus data. Keep this unauthenticated endpoint on a monitoring network. A W3C `traceparent` follows the request to the provider and sampled judge. By default the worker scores 20% of eligible exchanges using a local heuristic. A configured judge receives selected text and may incur separate costs. SQL stores evaluation scores and identifiers without conversation text.

## Benchmarks

The load generator used real HTTP connections, FastEmbed, local Qdrant and on-disk SQLite on Windows with two logical CPUs and Python 3.12.10. The upstream was a controlled HTTP fixture. Each trial randomized the order of a direct call, a gateway bypass and a semantic hit. **Paired overhead** measures bypass minus direct latency within each trial.

| Simulated delay | Single-client JSON path | p50 ms | p95 ms | p99 ms |
| --- | --- | ---: | ---: | ---: |
| 15 ms · 300 trials | Direct | 18.828 | 35.314 | 37.457 |
| | Gateway bypass | 52.401 | 187.451 | 398.452 |
| | Semantic hit | 65.305 | 181.067 | 386.463 |
| | **Paired overhead** | **34.670** | **167.212** | **375.749** |
| 100 ms · 150 trials | Direct | 108.939 | 126.387 | 130.932 |
| | Gateway bypass | 142.079 | 167.219 | 237.500 |
| | Semantic hit | 65.287 | 77.597 | 132.594 |
| | **Paired overhead** | **30.757** | **66.940** | **134.952** |

Compared with bypass, the median hit was **24.6% slower at 15 ms** and **54.0% faster at 100 ms**. The value of semantic reuse depends on the relative cost of vector search and upstream generation.

![Measured throughput, paired JSON latencies and gateway memory during the 15 ms run](docs/benchmark.png)

| Sustained run with 8 users and 4 tenants | Result |
| --- | --- |
| Mixed throughput | 3,360 requests in 182.309 s, **18.43 RPS**, including 336 expected injection blocks |
| End-to-end latency | p50 447.580 ms · p95 570.191 ms · p99 807.887 ms |
| Semantic reuse | 1,344 hits and 1,344 misses, plus 336 bypasses |
| Modeled inference spend | USD 0.707616 → USD 0.393120, **44.44% saved** |
| Gateway RSS | 288.348 MiB after warm-up, 289.008 MiB sampled peak, 288.141 MiB after cooldown |
| After cooldown | Zero open HTTP connections, active requests or queued samples |

The workload deliberately produced a 50% hit rate among eligible requests. The cost model used fixed token counts and illustrative prices. No provider was billed. The run showed no sustained RSS increase or retained connections over the measured interval. Longer tests and representative prompts are necessary for production capacity planning.

[Full analysis](docs/benchmarks.md) · [Reproduce the workload](docs/load-testing.md) · [15 ms JSON](docs/benchmark-windows.json) · [100 ms JSON](docs/benchmark-100ms.json) · [Vector chart](docs/benchmark.svg)

## Engineering decisions

| Decision | Benefit | Trade-off |
| --- | --- | --- |
| Local embeddings and tenant-scoped search | Reuse equivalent prompts without a remote embedding call. | CPU time, per-worker memory and a risk of semantically similar but incorrect matches. |
| SQL reservations before inference | Concurrent requests cannot reserve the same remaining budget twice. | Extra writes and conservative admission. A crashed process can leave a pending hold for reconciliation. |
| Redis for shared traffic state | Atomic rate-limit and circuit transitions across replicas. | During an outage, process-local fallback may admit an extra burst or probe. |
| Commit only after upstream data | A failed provider can be replaced before streaming starts. | Once committed, recovery requires a new client request. |
| Bounded evaluation queue | The client can finish while the judge is still running. | Saturation drops samples. Heuristic and model scores are estimates of quality and risk. |

## Verification

```sh
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy --strict
uv run --locked pytest -q
uv build --no-sources
```

[GitHub Actions](.github/workflows/ci.yml) runs on pushes and pull requests. It also validates Compose, builds the container and checks the worker import and gateway health. A checkout without BGE weights skips two real-encoder cases. The remaining tests use deterministic vectors and local HTTP fixtures.

## Documentation

| Guide | Use it to |
| --- | --- |
| [Local development](docs/local-development.md) | Configure Ollama, remote providers, Compose and PowerShell requests. |
| [Security controls](docs/security.md) | Understand recognition limits, PII restoration and fragmented SSE filtering. |
| [Semantic cache](docs/semantic-cache.md) | Tune thresholds, isolate context and operate Qdrant. |
| [Routing and resilience](docs/routing-and-resilience.md) | Configure aliases, independent endpoints, retries and breakers. |
| [FinOps](docs/finops.md) | Issue and rotate credentials, configure prices, enforce budgets and inspect receipts. |
| [Observability](docs/observability.md) | Export traces, query metrics, run ARQ and investigate drift. |
| [Load testing](docs/load-testing.md) | Reproduce the benchmark and resource checks. |
| [Performance measurements](docs/benchmarks.md) | Review latency distributions, cost assumptions and limitations. |

Before sharing a deployment, enable strict authentication, configure every target's price, restrict access to Redis and metrics, and review the data policy for each upstream and judge. Use TLS outside loopback.

## License

[MIT](LICENSE) © 2026 Ana Shriqui. Downloaded model weights and third-party services have their own licensing terms.
