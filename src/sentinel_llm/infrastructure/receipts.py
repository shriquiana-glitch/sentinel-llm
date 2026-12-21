"""Single event-loop writer. Pending rows stay queued until SQL commits."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from itertools import islice

import structlog

from sentinel_llm.application.chat import GatewayError

type Receipt = dict[str, str | int | None]


class ReceiptWriter:
    def __init__(
        self,
        write: Callable[[list[Receipt]], Awaitable[None]],
        size: int,
        interval: float,
        capacity: int,
    ) -> None:
        self.write = write
        self.size = size
        self.interval = interval
        self.capacity = capacity
        self.pending: deque[Receipt] = deque()
        self.signal = asyncio.Event()
        self.lock = asyncio.Lock()
        self.stopping = False

    def enqueue(self, row: Receipt) -> None:
        if self.stopping or len(self.pending) >= self.capacity:
            raise GatewayError(503, "ledger_unavailable", "Accounting queue unavailable.")
        self.pending.append(row)
        if len(self.pending) >= self.size:
            self.signal.set()

    async def flush(self) -> None:
        async with self.lock:
            # Drain the current prefix so new arrivals cannot starve a receipt reader.
            remaining = len(self.pending)
            while remaining:
                rows = list(islice(self.pending, min(remaining, self.size)))
                await self.write(rows)
                for _ in rows:
                    self.pending.popleft()
                remaining -= len(rows)

    async def run(self) -> None:
        while not self.stopping:
            try:
                async with asyncio.timeout(self.interval):
                    await self.signal.wait()
            except TimeoutError:
                pass
            self.signal.clear()
            try:
                await self.flush()
            except GatewayError as exc:
                structlog.get_logger().warning(
                    "receipt_batch_failed", queued=len(self.pending), failure=exc.code
                )
                if not self.stopping:
                    await asyncio.sleep(self.interval)
        # A persistent failure must surface to the lifespan owner.
        await self.flush()
