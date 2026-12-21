"""Bounded, best-effort delivery of redacted operational events."""

import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from time import time
from typing import Literal
from uuid import uuid4

import httpx
import structlog

from sentinel_llm.infrastructure.settings import Settings

type Event = Literal["prompt_injection", "budget_soft_limit", "quality_drift"]


class Notifier:
    def __init__(self, settings: Settings) -> None:
        self.url = str(settings.alert_webhook_url)
        self.secret = settings.alert_webhook_secret.get_secret_value().encode()
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(settings.alert_queue_size)
        self.timeout = settings.alert_timeout_s

    def submit(self, event: Event, **fields: str | float | int) -> None:
        body = json.dumps(
            {"event": event, "event_id": uuid4().hex, "timestamp": int(time()), **fields},
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        try:
            self.queue.put_nowait(body)
        except asyncio.QueueFull:
            structlog.get_logger().warning("alert_dropped", reason="full", kind=event)

    async def run(self, client: httpx.AsyncClient) -> None:
        while True:
            body = await self.queue.get()
            try:
                signature = hmac.digest(self.secret, body, "sha256").hex()
                async with asyncio.timeout(self.timeout):
                    async with client.stream(
                        "POST",
                        self.url,
                        content=body,
                        headers={
                            "Content-Type": "application/json",
                            "X-Sentinel-Signature": "sha256=" + signature,
                        },
                    ) as response:
                        response.raise_for_status()
            except Exception as exc:
                structlog.get_logger().warning("alert_delivery_failed", failure=type(exc).__name__)
            finally:
                self.queue.task_done()


@asynccontextmanager
async def open_notifier(config: Settings) -> AsyncIterator[Notifier | None]:
    if config.alert_webhook_url is None:
        yield None
        return
    notifier = Notifier(config)
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=notifier.timeout
    ) as client:
        task = asyncio.create_task(notifier.run(client), name="sentinel-webhooks")
        try:
            yield notifier
        finally:
            try:
                async with asyncio.timeout(notifier.timeout + 1):
                    await notifier.queue.join()
            except TimeoutError:
                structlog.get_logger().warning("alert_drain_timeout", queued=notifier.queue.qsize())
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
