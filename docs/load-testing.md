# Reproducing the gateway benchmark

The Python load generator starts a real gateway in a separate process and an OpenAI-compatible HTTP fixture in the driver process. Both Uvicorn servers bind random ports on IPv4 loopback. No Docker daemon, external LLM, credentials or public target is involved. Only the initial dependency and weight provisioning needs network access.

## Run

Use Python 3.12, uv and a quiet machine. Run from the repository root.

```powershell
uv sync --locked
uv run --locked python -m sentinel_llm.infrastructure.download_model
uv run --locked python -m benchmarks.run --seconds 180 --out benchmark.json
```

For a functional check, use `--seconds 3 --pairs 4`. Small samples cannot support tail-latency claims. The default settings use eight closed-loop clients, four tenants, 300 paired trials, 120 seconds of mixed traffic, a 15 ms upstream delay and seed 2026. Adjust with `--users`, `--tenants`, `--pairs`, `--seconds`, `--delay-ms` and `--seed`. Pause other benchmarks and CI while measuring. For independent runs choose distinct output files.

## What the driver measures

- The driver uses asyncio and pooled HTTPX clients so each virtual user can validate SSE frames and time the first nonempty text delta. It checks authorization isolation at the upstream, HTTP status, cache state, trace ID, cosine threshold for hits, expected answer, JSON cost and exactly one terminal SSE event. Any unexpected outcome aborts the run. The upstream fails if it sees the injection string.
- The gateway runs with ephemeral HMAC credentials and a separate budget for every key and tenant. The token bucket has an intentionally high ceiling. This workload measures the ordinary admission path. It does not estimate capacity under rate-limit rejection.
- The child ignores application environment overrides and the local `.env`. It uses SQLite on a temporary filesystem path, local BGE Small embeddings, Qdrant in memory, a 128-point FIFO cache, the default cosine threshold of 0.95, internal tracing, Prometheus and default 20% local heuristic sampling. JSON logs are formatted and discarded. The database is removed after the run. The gateway uses an explicit model alias, with no automatic intent classification, external telemetry collector, Redis or remote Qdrant.
- The fixture sleeps for the configured delay before JSON responses. For streams it splits the delay between two content events and sends a usage frame followed by `[DONE]`. Operating system scheduling, HTTP transfer and serialization contribute additional latency. The provider reports a fixed 96 input and 24 output tokens at illustrative prices of USD 1.50 and USD 3.75 per million respectively. Each provider call therefore incurs a simulated USD 0.000234. Actual model runtime, provider invoices, embedding CPU, infrastructure and judge costs are outside this calculation.

## Paired comparison

The driver seeds each tenant with “What is the capital of France?” and validates a hit for “Which city is the capital of France?”. It discards ten warm-up trials, then shuffles the order of three sequential JSON calls in every trial.

Phase 9 adds a timed exact replay after each triplet and up to 50 separate first-paraphrase probes in fresh scopes. The driver asserts the expected layer on every hit. The repeated paraphrase reuses its vector, while the first paraphrase computes an embedding. The comparison uses Uvicorn's native httptools parser. HTTP trace context and metrics remain active. Internal stage spans are recorded when an exporter is configured. Reproduce the [Phase 9 report](benchmark-phase9.json) with `uv run --locked python -m benchmarks.run --pairs 300 --seconds 180 --out phase9-local.json`.

| Path | Request |
| --- | --- |
| Direct | Paraphrase sent straight to the local provider fixture |
| Bypass | Same paraphrase through the gateway with `Cache-Control: no-store` |
| Hit | Same paraphrase through the gateway with semantic reuse enabled |

The per-trial overhead is bypass time minus direct time. The report computes p50, p95 and p99 of these signed differences using nearest rank. Subtracting separate p99 values gives a different statistic. These single-client figures include the extra HTTP hop and all gateway features on the bypass path. Compare hit and bypass distributions to estimate the effect of enabling semantic reuse at the tested delay. The results can change direction with a faster or slower provider.

## Phase 10 reproduction

Run `uv run --locked python -m benchmarks.run --pairs 300 --seconds 180 --users 8 --tenants 4 --delay-ms 15 --seed 2026 --out phase10-local.json`. The [captured result](benchmark-phase10.json) uses the same plan as Phase 9. An IPC flush barrier runs immediately before each SQL snapshot delimiting mixed traffic. This prevents warm-up receipts leaking into the measured counts and ensures the last batch is visible. The barriers are outside the client latency and elapsed time measurements. Paid settlements always commit on the request path.

## Sustained load

After a mixed warm-up of up to 15 seconds, each virtual user repeats seeded ten-request sessions. A session starts with a cold JSON request. The remaining nine actions are shuffled. Unique system context IDs force cold entries and keep repeated sessions independent. The hot path uses a paraphrase of the seed. The key and tenant stay constant for each user.

| Scenario | Target share | Expected outcome |
| --- | ---: | --- |
| JSON hit | 30% | 200, HIT |
| SSE hit | 10% | 200, HIT |
| JSON miss including seed | 20% | 200, MISS |
| SSE miss | 20% | 200, MISS |
| JSON bypass | 10% | 200, BYPASS |
| Injection probe | 10% | 403, prompt_injection |

Users send the next request immediately after consuming the previous response. They finish the current session after the deadline. Throughput includes drain time and expected 403s. This closed-loop test reports achieved throughput at fixed concurrency, with no claim about maximum capacity or latency under an open-loop arrival process. The planned mix determines the hit rate. It does not estimate real customer reuse.

Provider-call counts and per-tenant SQL receipt counts and spend must reconcile exactly. Cache hit rate excludes bypasses and rejected requests. The cost counterfactual prices every successful request at the fixture's fixed rate, including bypasses and hits. Direct trials, setup and warm-up are excluded from mixed totals.

## Resource checks

The driver records the gateway process RSS via psutil, active ASGI tasks, evaluation queue depth and both servers' live connections at the end of warm-up, at twelve intervals, and after draining. Driver allocations and the growing on-disk ledger are outside gateway RSS. A five-second cooldown exceeds the servers' three-second keep-alive timeout. The run fails if any HTTP connections, ASGI requests or queued samples remain, or if final RSS exceeds the post-warm-up baseline by more than 32 MiB. The memory threshold is a regression guard chosen for this harness. Inspect the trend as well as the endpoint and use longer runs for capacity planning. A finite run cannot exclude slow leaks.

## Continuous integration

[The workflow](../.github/workflows/ci.yml) runs on pushes and pull requests with read-only repository access. It checks the uv lock, Ruff, strict mypy and pytest, builds the source distribution and wheel, validates Compose with all profiles, builds the runtime image and smoke-tests the worker import and gateway health. A clean checkout skips the two real-encoder tests when weights are absent. The deterministic cache, routing, TCP, billing and evaluation suites still run. The versioned benchmark stays separate from shared-runner CI timing.
