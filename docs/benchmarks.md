# Sentinel-LLM performance measurements

The [Phase 10 comparison](../README.md#phase-10-under-concurrency) and [raw data](benchmark-phase10.json) supersede the historical measurements below for current performance planning.

[Reproduction guide](load-testing.md) · [Phase 9 JSON](benchmark-phase9.json) · [Phase 7 JSON](benchmark-windows.json) · [Historical sensitivity run](benchmark-100ms.json)

![Gateway latency, throughput, simulated spend and sampled resident memory](benchmark.svg)

## Phase 9 results

The [before and after table](../README.md#historical-paired-measurements) uses the same 15 ms upstream fixture, four tenant keys and 300 paired trials as Phase 7. The randomized comparison uses a repeated paraphrase. Its vector stays hot and each request still queries Qdrant. A separate exact repeat bypasses both components. Fifty fresh scopes isolate first-paraphrase cost. Each series includes the full HTTP exchange through body consumption.

| Phase 9 workload | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: |
| Single client, L1 exact hit | 8.831 | 12.270 | 15.824 |
| Single client, repeated L2 hit | 9.991 | 13.978 | 17.361 |
| Single client, first L2 hit | 43.834 | 47.868 | 50.246 |
| Eight users, JSON hits | 65.949 | 459.132 | 736.121 |
| Eight users, SSE hits | 74.870 | 456.928 | 634.757 |
| Eight users, all responses | 248.031 | 600.211 | 835.497 |

The mixed run completed 5,790 requests over 181.011 seconds, reaching 31.987 RPS. It included 2,895 upstream calls and 579 expected policy blocks. Modeled spend fell 44.44% relative to the same successful traffic without reuse. The benchmark fixes that fraction by design. RSS increased 3.015 MiB over the run with no active requests, queued evaluations or tracked HTTP connections after cooldown.

The faster warm paths coexist with worse mixed tails (+30.020 ms at p95 and +27.610 ms at p99). First-time queries still incur inference, and concurrent writes share a SQLite writer. Profiling these waits separately under an open-loop arrival rate would help isolate saturation. Across runs the direct provider median also changed. The data cannot attribute the entire improvement to one component.

## Phase 7 environment and historical results

The primary run finished on 2026-12-21 at 00:53 UTC on Windows build 17763 with two logical CPUs and Python 3.12.10. Dependencies came from the project lockfile. The client and simulated provider shared a process. The gateway ran in its own process with SQLite on disk, local FastEmbed BGE Small and an in-memory Qdrant cache capped at 128 points. The gateway used strict authentication, budgets, guardrails and local telemetry. All HTTP traffic used loopback.

```powershell
uv run --locked python -m benchmarks.run --seconds 180 --out benchmark.json
uv run --locked python -m benchmarks.run --pairs 150 --delay-ms 100 --seconds 15 --out sensitivity.json
```

## Single-client overhead

For a configured 15 ms provider delay, 300 randomized triplets yielded the following wall-clock latencies. Timings include client-side body consumption and validation.

| JSON path | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: |
| Direct to fixture | 18.828 | 35.314 | 37.457 |
| Gateway with no-store | 52.401 | 187.451 | 398.452 |
| Semantic cache hit | 65.305 | 181.067 | 386.463 |
| Paired overhead, no-store minus direct | 34.670 | 167.212 | 375.749 |

The median hit took 12.904 ms longer than the median bypass (+24.6%). The hit avoids provider generation but still pays for local embedding, vector search, authentication and accounting. Tail latency varied considerably on this machine. This experiment does not isolate the contribution of each stage.

### Sensitivity to provider latency

With the configured delay raised to 100 ms, a separate 150-triplet run measured a median of 108.939 ms direct, 142.079 ms through the gateway with bypass and 65.287 ms on a semantic hit. Reuse reduced the median gateway latency by 76.792 ms (54.0%) in this run. This change of direction is a reason to benchmark representative upstream distributions before enabling reuse solely for speed. The short 15-second mixed phase in this run is a functional check, separate from the primary sustained measurement.

## Sustained mix at 15 ms

After a 15 s warm-up, eight clients completed **3,360 requests in 182.309 s** including final session drains. Throughput was **18.43 requests/s** including expected blocks and **16.59 successful completions/s**. All four tenants completed 840 requests each. All responses matched the expected status, content and cache policy. The 336 injection requests were rejected before inference.

| Scenario | Count | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| All traffic | 3,360 | 447.580 | 570.191 | 807.887 |
| JSON hit | 1,008 | 445.487 | 542.940 | 839.465 |
| JSON miss | 672 | 473.248 | 597.451 | 791.103 |
| JSON bypass | 336 | 428.302 | 530.794 | 842.463 |
| SSE hit | 336 | 444.818 | 556.246 | 773.210 |
| SSE miss | 672 | 458.902 | 593.749 | 841.231 |
| Blocked injection | 336 | 135.031 | 168.954 | 244.187 |

The median JSON hit was 5.9% faster than a miss under this mix. A miss performs both lookup and inference. It is a different baseline from a bypass. Median time to first visible text was **442.777 ms** for SSE hits and **317.395 ms** for SSE misses. Cache replay settles the zero-cost receipt before sending data, while a live stream can send text before settlement. Use traces and further controlled runs to isolate contention before attributing the difference to a specific operation.

### Modeled inference cost

The seeded traffic generated 1,344 hits and 1,344 misses, plus 336 uncached requests. The resulting 50% hit ratio among eligible requests is a workload input. Each successful non-hit cost a simulated USD 0.000234. We verified the 1,680 actual fixture calls against the delta in each tenant's SQL receipts.

| Scenario | Calls | Modeled USD |
| --- | ---: | ---: |
| Every successful request billed | 3,024 | 0.707616 |
| With semantic reuse | 1,680 | 0.393120 |
| Avoided by hits | 1,344 | 0.314496 |

The reduction in modeled inference spend was **44.44%**. This excludes infrastructure costs. No external provider was billed.

### Resource stability

The local Qdrant client marks deleted vectors without reclaiming their slots. The gateway now overwrites the oldest point at capacity. A regression test exercises 30 writes in three slots and checks that old contexts cannot be retrieved.

Gateway RSS was 288.348 MiB after warm-up. The twelve load samples ranged from 287.141 to 289.008 MiB. After the five-second cooldown, RSS was 288.141 MiB (−0.207 MiB relative to baseline). At most eight inbound and three upstream connections were observed at sample times. Both counts returned to zero, along with active server tasks and queued samples. We observed no sustained memory increase or retained HTTP connections during this run. This is a bounded observation on a single host.
