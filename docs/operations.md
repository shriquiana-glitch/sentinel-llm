# Production operations

## Receipt delivery

The gateway maintains a bounded FIFO per process for zero-cost cache hits, zero-priced completions and unpriced local usage. Free requests still check the authoritative SQL balance. Paid attempts keep their reservation, settlement and release on the synchronous decision path. File SQLite performs each paid transaction in a single worker call with full synchronization. PostgreSQL continues to lock the tenant and key rows in a consistent order.

| Variable | Default | Behavior |
| --- | ---: | --- |
| `SENTINEL_RECEIPT_BATCH_SIZE` | 64 | Maximum records per SQL batch and wake-up threshold |
| `SENTINEL_RECEIPT_FLUSH_S` | 0.1 | Periodic flush interval in seconds |
| `SENTINEL_RECEIPT_QUEUE_SIZE` | 4096 | Per-process capacity, including in-flight rows |
| `SENTINEL_HOLD_TTL_S` | 900 | Minimum age in seconds before a pending hold can expire |
| `SENTINEL_SWEEP_INTERVAL_S` | 60 | Periodic recovery interval in seconds |

A flush removes rows only after commit. The writer retries failed batches and logs `receipt_batch_failed`. Duplicate IDs cannot overwrite existing records. A full queue rejects new records with `ledger_unavailable`. For a stream whose headers have already been sent a gateway error is signaled in-band. An immediate receipt lookup on the originating worker triggers a flush. A different worker may return 404 until commit. A graceful shutdown drains the queue before closing SQL and surfaces a final write error. A hard kill can lose queued free records. Allow sufficient shutdown grace for storage retries and monitor failures.

## Reservation recovery

On gateway startup and periodically, the sweeper scans indexed pending records in bounded groups. Each transition rechecks the receipt state, tenant, key, age, lack of a charge and absence of a recent live lease. Expiration releases the original hold from both accounts in one transaction, advances the revisions and records an `expired` receipt with zero cost. Settled receipts stay unchanged. Redis snapshots and the structured `budget_hold_expired` log are published after commit. A repeated sweep is safe.

Active gateway requests refresh their lease at least once per third of the TTL under normal operation. Use synchronized clocks and a TTL comfortably above anticipated outages, process stalls and provider timeouts. An interrupted worker cannot renew a lease. After its lease expires, an eventual late settlement cannot charge the expired receipt. Check provider statements for externally billed work if delivery or confirmation was interrupted. Alert on `budget_sweep_failed` and unusually high expiration counts.

## Signed webhook alerts

Delivery is disabled until a URL is configured. Set these values on the gateway and the standalone ARQ worker. Inject a separate random secret through a secret manager. Keep the endpoint on a trusted network with restricted egress. HTTPS is required outside loopback. Redirects and environment proxies are disabled.

| Variable | Default | Behavior |
| --- | --- | --- |
| `SENTINEL_ALERT_WEBHOOK_URL` | Unset | HTTP POST destination |
| `SENTINEL_ALERT_WEBHOOK_SECRET` | Unset | Dedicated signing secret of at least 32 characters |
| `SENTINEL_ALERT_QUEUE_SIZE` | 128 | Maximum pending events per process |
| `SENTINEL_ALERT_TIMEOUT_S` | 3 | Whole delivery deadline in seconds |

Each JSON body includes `event`, `event_id`, `timestamp` (Unix seconds), `request_id` and `tenant`. No prompts, completions, bearer tokens or provider credentials are forwarded.

| Event | Trigger | Additional fields |
| --- | --- | --- |
| `prompt_injection` | Request blocked by the prompt guardrail | None |
| `budget_soft_limit` | Committed spend crosses an account threshold, 80% by default | `account`, `spent_usd`, `limit_usd`, `soft_limit` |
| `quality_drift` | A new evaluation crosses the configured adjacent-window drop threshold | `cohort`, `drop`, `window` |

The gateway signs the exact UTF-8 request body. Verify the signature before parsing the JSON. The receiver should reject stale timestamps and deduplicate event IDs. The following Python function checks the signature.

```python
import hmac


def valid_signature(body: bytes, header: str, secret: str) -> bool:
    expected = "sha256=" + hmac.digest(secret.encode(), body, "sha256").hex()
    return hmac.compare_digest(expected.encode(), header.encode())
```

Read the header as `X-Sentinel-Signature`. Respond with a 2xx status promptly. Delivery is asynchronous and best effort. Network errors, timeouts and non-2xx responses log `alert_delivery_failed`. A full queue logs `alert_dropped`. Shutdown gives pending notifications a bounded drain window before logging `alert_drain_timeout`. The request handler never waits for the receiver. These queues do not provide durable retries.

## Verification

Run `uv run --locked pytest -q tests/test_operations.py` for isolated loopback checks and follow the [benchmark guide](load-testing.md) for the eight-user workload.
