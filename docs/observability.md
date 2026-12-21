# Traces, metrics and asynchronous evaluation

## Run locally

Follow [local development](local-development.md) to start the gateway. With no collector or Redis configured, the gateway generates trace IDs and metrics and evaluates a sample locally. No model download is required for the heuristic. To exercise the instrumentation with loopback HTTP servers and no model, run these commands.

```powershell
uv run --locked pytest -v tests/test_live.py -k "distributed or otlp"
uv run --locked pytest -v tests/test_observability.py
```

The slow-judge test uses a synchronization event. It verifies that the client has read the terminal SSE frame before allowing the judge to respond. This tests independence from judge completion. Measure latency overhead separately under load.

## Follow one trace

Clients can send a W3C `traceparent`. The gateway returns the 32-hex-digit `X-Trace-ID` and a separate `X-Request-ID`. Use the latter for [FinOps receipts](finops.md). The same trace ID appears in the structured request log. The gateway creates new child span IDs for outbound calls. The judge continues the trace asynchronously, even after the server span has ended.

| Span | What to look for |
| --- | --- |
| `POST /v1/chat/completions` | HTTP status, completion state, request ID and first visible SSE text event |
| `rate_limit` | Token bucket backend |
| `security_guardrails` | Parallel injection detection and masking, blocked decision |
| `semantic_router` | Selected tier |
| `semantic_cache` | Lookup duration, outcome and available cosine similarity |
| `upstream_inference` | One client span per attempt, provider alias, fallback, HTTP status and time to upstream headers |
| `finops_settlement` | Release or charge, usage source, tokens and USD when priced |
| `llm_evaluation` | Consumer span with aggregate quality and any drift event |

A hit skips inference. Guardrail blocks stop before routing. The inference span stays open during streaming and includes downstream processing while the upstream response remains open. Time to headers includes provider processing. Neither duration measures isolated network round-trip time. Spans omit prompts, replies, authorization headers and exception text.

For development, `SENTINEL_TRACE_MEMORY=true` enables the SDK's in-memory exporter at `app.state.telemetry.memory`. Use it only for short tests because it retains finished spans. For an external collector set `SENTINEL_OTLP_ENDPOINT` to the full HTTP traces URL including `/v1/traces`. A batch processor exports protobuf off the request thread.

### Jaeger with Compose

```powershell
$env:SENTINEL_OTLP_ENDPOINT = "http://jaeger:4318/v1/traces"
docker compose --profile tracing up -d --build --wait
docker compose exec ollama ollama pull qwen2.5:0.5b
```

Issue chat requests and look up the trace ID in [Jaeger](http://127.0.0.1:16686). The [all-in-one Jaeger deployment](https://www.jaegertracing.io/docs/2.23/getting-started/) uses transient storage. The services are `sentinel-llm` and `sentinel-judge`. For a gateway running on the host use `http://127.0.0.1:4318/v1/traces` instead. A remote parent can carry an unsampled flag. Evaluation sampling is independent of trace sampling.

## Scrape operational metrics

```powershell
(Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/metrics).Content
```

`GET /metrics` exposes aggregate, per-process Prometheus data. Restrict this unauthenticated route to the monitoring network. Scrape each replica separately and aggregate counters in Prometheus. The registry has no prompt, credential, tenant or request-ID labels. Counters reset on restart. Use the SQL ledger for durable spend.

| Metric | Meaning |
| --- | --- |
| `sentinel_request_duration_seconds` | Chat request histogram through the last ASGI body send, or exit on interruption |
| `sentinel_ttft_seconds` | Time from ingress through sending the first nonempty SSE text delta, including guardrail buffering |
| `sentinel_cache_total{result="HIT"}` | Cache outcomes by HIT, MISS or BYPASS |
| `sentinel_cache_hit_ratio` | Hits divided by hits plus misses since process start |
| `sentinel_security_blocks_total` | Requests blocked for prompt injection |
| `sentinel_spend_usd_total` | Sum of known inference charges processed by the gateway |
| `sentinel_fallbacks_total` | Chats selecting a fallback |
| `sentinel_evaluations_total` | Pipeline events by outcome in this process. A separate ARQ worker reports scores and drift through SQL, logs and traces |

Example PromQL for fleet-wide p95 streaming TTFT over five minutes.

```promql
histogram_quantile(0.95, sum by (le) (rate(sentinel_ttft_seconds_bucket[5m])))
```

## Choose a worker and a judge

- `SENTINEL_EVALUATION_SAMPLE_RATE` defaults to `0.2`. Set it to `0` to disable sampling or `1` for a controlled demo. This probability applies to eligible traffic and does not guarantee a fixed count.
- After the final response, a nonblocking handoff places samples into a bounded local queue. `SENTINEL_EVALUATION_QUEUE_SIZE` defaults to 128. If full, a sample is dropped and counted. Shutdown drains the queue for up to two seconds. Evaluation is best effort.
- With `SENTINEL_EVALUATION_BACKEND=auto` and a configured Redis URL, the background dispatcher enqueues JSON jobs on `sentinel:judge:v1` with a five-minute expiry. Compose starts the worker. For native execution start `uv run --locked python -m sentinel_llm.worker` in a separate process with the same Redis URL, database, judge and collector settings. Use shared PostgreSQL or a shared SQLite file for separate processes.
- Missing Redis or an enqueue connection error selects local evaluation. A healthy Redis instance with a stopped worker still accepts jobs. Monitor worker availability. Set `SENTINEL_EVALUATION_BACKEND=memory` to force in-process execution.
- By default the heuristic compares word overlap, unsupported numeric claims and a short abuse lexicon. These weak signals can misclassify correct answers. For a model judge set `SENTINEL_JUDGE_BASE_URL` to an approved OpenAI-compatible base URL, for example `http://ollama:11434/v1` in Compose. Pull the configured `SENTINEL_JUDGE_MODEL` first. The default is `qwen2.5:7b`. Use a separate `SENTINEL_JUDGE_API_KEY` when needed. Never point the judge at the gateway itself. Judge calls use the judge's own account and are outside caller budgets.
- The judge must support JSON output with scores between 0 and 1. Timeout defaults to 15 seconds. Failed or malformed evaluations log a sanitized error and produce no quality score.

## Privacy and audit

Only the final user text and visible assistant text are considered, with at most 8,192 characters per field. Detected input PII, recognized sensitive output, redaction markers, client or upstream `no-store`, blocked requests and interrupted streams are excluded. [Recognition has limits](security.md). Eligible text travels in the queue and to the selected judge. Restrict Redis access, choose an authorized endpoint, and disable sampling where content may not leave the request. Neither SQL audit rows nor trace attributes store the conversation.

The audit table records one result per request ID. A cohort is a digest of provider alias and serving model. Each tenant, cohort and judge has independent adjacent windows. Quality is the mean of relevance, faithfulness, one minus hallucination risk and one minus toxicity. These are estimates based on the last exchange. They do not verify claims against a ground-truth knowledge base.

Once two windows are available, a drop of at least `SENTINEL_DRIFT_THRESHOLD` (default 0.15) triggers a `quality_drift` log, a trace event and an audit flag. With `SENTINEL_DRIFT_WINDOW=20` this requires 40 scored samples per group. The comparison runs on every new score and can alert more than once during sustained degradation.

```sql
SELECT request_id, trace_id, judge, relevance, faithfulness, hallucination,
       toxicity, quality, drift, alerted
FROM sentinel_evaluations
ORDER BY created_ns DESC
LIMIT 20;
```
