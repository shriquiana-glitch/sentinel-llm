"""Run the dedicated Redis evaluator with python -m sentinel_llm.worker."""

import asyncio
import logging
from typing import Any

import httpx
from arq import Worker
from arq.connections import RedisSettings

from sentinel_llm.api.logging import configure_logging
from sentinel_llm.application.evaluation import QUEUE, Evaluator, deserialize, serialize
from sentinel_llm.domain.evaluation import Sample
from sentinel_llm.infrastructure.ledger import open_ledger
from sentinel_llm.infrastructure.notifier import open_notifier
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.telemetry import open_telemetry


async def evaluate_sample(ctx: dict[str, Any], data: dict[str, Any]) -> None:
    evaluator: Evaluator = ctx["evaluator"]
    await evaluator.evaluate(Sample.model_validate(data))


async def main() -> None:
    configure_logging()
    # ARQ's INFO start line includes job arguments.
    logging.getLogger("arq.worker").setLevel(logging.WARNING)
    config = Settings()
    if not config.redis_url:
        raise SystemExit("The ARQ worker requires SENTINEL_REDIS_URL.")
    async with (
        open_telemetry(config, "sentinel-judge") as telemetry,
        open_notifier(config) as notifier,
        open_ledger(config.database_url.get_secret_value(), None, notifier=notifier) as ledger,
        httpx.AsyncClient(timeout=config.judge_timeout_s, trust_env=False) as client,
    ):
        worker = Worker(
            [evaluate_sample],
            queue_name=QUEUE,
            redis_settings=RedisSettings.from_dsn(config.redis_url.get_secret_value()),
            ctx={"evaluator": Evaluator(config, ledger, telemetry, client)},
            job_serializer=serialize,
            job_deserializer=deserialize,
            max_jobs=4,
            keep_result=0,
            log_results=False,
            job_timeout=config.judge_timeout_s + 10,
        )
        try:
            await worker.async_run()
        finally:
            await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
