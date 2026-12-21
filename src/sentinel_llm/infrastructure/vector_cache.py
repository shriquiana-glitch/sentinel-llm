"""Local CPU embeddings and an async Qdrant cosine index."""

import asyncio
import math
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import time
from typing import Protocol
from uuid import uuid4

import structlog
from qdrant_client import AsyncQdrantClient, models

from sentinel_llm.application.cache import ExpiringLRU, Lookup, SemanticCache, digest
from sentinel_llm.infrastructure.download_model import FILES, verified
from sentinel_llm.infrastructure.settings import Settings

_MODEL = "BAAI/bge-small-en-v1.5"
_COLLECTION = "sentinel_chat_bge_small_en_v15_v1"


class Encoder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode(self, text: str) -> list[float]: ...


class LocalEncoder:
    dimension = 384

    def __init__(self, directory: Path) -> None:
        if not all(verified(directory / name, checksum) for name, checksum in FILES.items()):
            raise ValueError("Missing or invalid FastEmbed model")
        from fastembed import TextEmbedding

        self._model = TextEmbedding(
            model_name=_MODEL,
            specific_model_path=str(directory),
            local_files_only=True,
            threads=1,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, text: str) -> list[float]:
        return [float(value) for value in next(iter(self._model.embed([text])))]


class SharedEmbeddings:
    def __init__(self, directory: Path, encoder: Encoder | None) -> None:
        self.directory = directory
        self.encoder = encoder
        self._lock = asyncio.Lock()
        self._inference = asyncio.Semaphore(2)
        self._failed = False

    async def load(self) -> Encoder:
        async with self._lock:
            if self._failed:
                raise ValueError("Local embeddings unavailable")
            if self.encoder is None:
                try:
                    self.encoder = await asyncio.to_thread(LocalEncoder, self.directory)
                except Exception:
                    self._failed = True
                    raise
            return self.encoder

    async def vector(self, text: str) -> list[float]:
        encoder = await self.load()
        async with self._inference:
            vector = await asyncio.to_thread(encoder.encode, text)
        if (
            len(vector) != encoder.dimension
            or not all(map(math.isfinite, vector))
            or not any(vector)
        ):
            raise ValueError("Invalid embedding")
        return vector


class QdrantCache:
    def __init__(
        self, client: AsyncQdrantClient, encoder: SharedEmbeddings, config: Settings
    ) -> None:
        self.client = client
        self.encoder = encoder
        self.threshold = config.cache_threshold
        self.ttl = config.cache_ttl_s
        self.capacity = config.cache_max_entries
        self.local = config.qdrant_url is None
        self.l1_ttl = min(config.l1_ttl_s, self.ttl)
        self.exact = ExpiringLRU[str](min(config.l1_max_entries, self.capacity), lambda: time())
        self.vectors = ExpiringLRU[list[float]](config.vector_memo_entries)
        self.namespace = digest(
            [
                _MODEL,
                str(config.upstream_base_url),
                config.upstream_api_key.get_secret_value(),
            ]
        )
        self._order: deque[str] = deque()
        self._write_lock = asyncio.Lock()
        self._last_cleanup = 0.0

    async def initialize(self) -> None:
        if not await self.client.collection_exists(_COLLECTION):
            await self.client.create_collection(
                collection_name=_COLLECTION,
                vectors_config=models.VectorParams(
                    size=(await self.encoder.load()).dimension, distance=models.Distance.COSINE
                ),
            )
        if not self.local:
            for field, schema in (
                ("scope", models.PayloadSchemaType.KEYWORD),
                ("expires", models.PayloadSchemaType.FLOAT),
            ):
                await self.client.create_payload_index(_COLLECTION, field, schema)

    async def lookup(self, scope: str, query: str, vector: list[float] | None = None) -> Lookup:
        scope = digest([self.namespace, scope])
        # Preserve case, whitespace and Unicode in prompts, including code and literals.
        key = digest([scope, query])
        cached = self.exact.get(key)
        if cached is not None:
            return Lookup(scope, [], 1.0, cached, key, "L1")
        if vector is None:
            vector = self.vectors.get(key)
        if vector is None:
            vector = await self.encoder.vector(query)
        result = await self.client.query_points(
            collection_name=_COLLECTION,
            query=vector,
            limit=1,
            with_payload=True,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(key="scope", match=models.MatchValue(value=scope)),
                    models.FieldCondition(key="expires", range=models.Range(gt=time())),
                ]
            ),
        )
        if not result.points:
            return Lookup(scope, vector, None, None, key)
        point = result.points[0]
        payload = point.payload or {}
        if payload.get("scope") != scope or not math.isfinite(point.score):
            raise ValueError("Invalid vector result")
        score = max(-1.0, min(1.0, point.score))
        text = payload.get("answer")
        hit = isinstance(text, str) and score >= self.threshold
        if hit:
            # Reuse the query vector, never turn a paraphrase into a new answer anchor.
            self.vectors.put(key, vector, min(self.l1_ttl, float(payload["expires"]) - time()))
        return Lookup(scope, vector, score, text if hit else None, key)

    async def store(self, lookup: Lookup, answer: str) -> None:
        async with self._write_lock:
            now = time()
            if not self.local and now - self._last_cleanup >= 60:
                expired = models.FieldCondition(key="expires", range=models.Range(lte=now))
                await self.client.delete(_COLLECTION, points_selector=models.Filter(must=[expired]))
                self._last_cleanup = now
            # Local Qdrant retains tombstones and vector slots after delete. Reuse
            # the oldest slot at capacity. Queries always filter expired payloads.
            recycle = self.local and len(self._order) >= self.capacity
            identifier = self._order[0] if recycle else str(uuid4())
            point = models.PointStruct(
                id=identifier,
                vector=lookup.vector,
                payload={"scope": lookup.scope, "answer": answer, "expires": now + self.ttl},
            )
            await self.client.upsert(_COLLECTION, points=[point], wait=True)
            if lookup.key:
                remaining = min(self.l1_ttl, self.ttl) - (time() - now)
                self.exact.put(lookup.key, answer, remaining)
                self.vectors.put(lookup.key, lookup.vector, remaining)
            if self.local:
                if recycle:
                    self._order.popleft()
                self._order.append(identifier)


@asynccontextmanager
async def open_cache(
    config: Settings, encoder: SharedEmbeddings
) -> AsyncIterator[SemanticCache | None]:
    if not config.cache_enabled:
        yield None
        return
    log = structlog.get_logger()
    client: AsyncQdrantClient | None = None
    cache: QdrantCache | None = None
    try:
        try:
            await encoder.load()
            if config.qdrant_url is None:
                client = AsyncQdrantClient(":memory:")
            else:
                client = AsyncQdrantClient(url=str(config.qdrant_url), timeout=3)
            candidate = QdrantCache(client, encoder, config)
            await candidate.initialize()
            cache = candidate
        except Exception as exc:
            log.warning("cache_unavailable", failure=type(exc).__name__)
        yield cache
    finally:
        if client is not None:
            await client.close()
