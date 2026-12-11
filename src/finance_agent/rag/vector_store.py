"""Vector store abstraction with Pinecone and in-memory implementations.

The metadata filter language is Pinecone's (``{"ticker": {"$in": ["AAPL"]}}``)
so filters written once work in both back-ends. The in-memory store supports
the subset used by this project (``$eq``, ``$ne``, ``$in``, ``$nin``,
``$and``) and exists for local development and tests.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pinecone import Pinecone

from finance_agent.config import PineconeSettings
from finance_agent.exceptions import ConfigurationError, ExternalServiceError
from finance_agent.logging_config import get_logger
from finance_agent.rag.ranking import cosine_similarity
from finance_agent.schemas.documents import IndexStats

logger = get_logger(__name__)

MetadataFilter = dict[str, Any]

_UPSERT_BATCH = 100
_DELETE_BATCH = 1000
_INDEX_READY_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class VectorRecord:
    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class VectorMatch:
    id: str
    score: float
    metadata: dict[str, Any]
    values: list[float] | None = field(default=None)


class VectorStore(Protocol):
    """Interface used by the ingestion pipeline and the retriever."""

    backend: str

    async def upsert(self, records: Sequence[VectorRecord]) -> int: ...

    async def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        metadata_filter: MetadataFilter | None = None,
        include_values: bool = False,
    ) -> list[VectorMatch]: ...

    async def delete_document(self, document_id: str) -> bool: ...

    async def stats(self) -> IndexStats: ...


def document_id_prefix(document_id: str) -> str:
    """Vector ids are ``{document_id}#{chunk_index}``; this is the shared prefix."""
    return f"{document_id}#"


# --------------------------------------------------------------------------- #
# Pinecone
# --------------------------------------------------------------------------- #
class PineconeVectorStore:
    """Pinecone serverless index accessed through the vectors API.

    The index is created lazily on first use (if ``auto_create_index`` is on),
    so the API can start even when Pinecone is briefly unreachable. Pinecone's
    Python SDK is synchronous; calls run in a worker thread to keep the event
    loop responsive.
    """

    backend = "pinecone"

    def __init__(
        self,
        settings: PineconeSettings,
        *,
        dimension: int,
        client: Pinecone | None = None,
    ) -> None:
        if client is None:
            if not settings.is_configured:
                raise ConfigurationError("PINECONE_API_KEY is not set.")
            assert settings.api_key is not None
            client = Pinecone(api_key=settings.api_key.get_secret_value())
        self._client = client
        self._settings = settings
        self._dimension = dimension
        self._index: Any = None
        self._lock = threading.Lock()

    # ---------------------------- public API ---------------------------- #
    async def upsert(self, records: Sequence[VectorRecord]) -> int:
        if not records:
            return 0
        payload = [
            {"id": record.id, "values": record.values, "metadata": record.metadata}
            for record in records
        ]
        await self._run(self._upsert_sync, payload)
        return len(payload)

    async def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        metadata_filter: MetadataFilter | None = None,
        include_values: bool = False,
    ) -> list[VectorMatch]:
        response = await self._run(
            lambda: self._get_index().query(
                vector=list(vector),
                top_k=top_k,
                namespace=self._settings.namespace,
                filter=metadata_filter or None,
                include_metadata=True,
                include_values=include_values,
            )
        )
        return [
            VectorMatch(
                id=match.id,
                score=float(match.score),
                metadata=dict(match.metadata or {}),
                values=list(match.values) if include_values and match.values else None,
            )
            for match in response.matches
        ]

    async def delete_document(self, document_id: str) -> bool:
        return bool(await self._run(self._delete_document_sync, document_id))

    async def stats(self) -> IndexStats:
        response = await self._run(lambda: self._get_index().describe_index_stats())
        namespace = response.namespaces.get(self._settings.namespace)
        return IndexStats(
            backend=self.backend,
            index_name=self._settings.index_name,
            namespace=self._settings.namespace,
            dimension=response.dimension,
            vector_count=int(namespace.vector_count) if namespace else 0,
        )

    # ----------------------------- internals ---------------------------- #
    async def _run(self, func: Any, *args: Any) -> Any:
        try:
            return await asyncio.to_thread(func, *args)
        except (ConfigurationError, ExternalServiceError):
            raise
        except Exception as exc:
            raise ExternalServiceError(
                f"Pinecone operation failed: {exc}", provider="pinecone"
            ) from exc

    def _upsert_sync(self, payload: list[dict[str, Any]]) -> None:
        index = self._get_index()
        for start in range(0, len(payload), _UPSERT_BATCH):
            index.upsert(
                vectors=payload[start : start + _UPSERT_BATCH],
                namespace=self._settings.namespace,
                show_progress=False,
            )

    def _delete_document_sync(self, document_id: str) -> bool:
        index = self._get_index()
        ids: list[str] = []
        for page in index.list(
            prefix=document_id_prefix(document_id), namespace=self._settings.namespace
        ):
            ids.extend(item.id for item in page.vectors)
        for start in range(0, len(ids), _DELETE_BATCH):
            index.delete(ids=ids[start : start + _DELETE_BATCH], namespace=self._settings.namespace)
        return bool(ids)

    def _get_index(self) -> Any:
        if self._index is not None:
            return self._index
        with self._lock:
            if self._index is None:
                self._ensure_index_exists()
                self._index = self._client.Index(name=self._settings.index_name)
        return self._index

    def _ensure_index_exists(self) -> None:
        name = self._settings.index_name
        if self._client.indexes.exists(name):
            return
        if not self._settings.auto_create_index:
            raise ConfigurationError(
                f"Pinecone index '{name}' does not exist and PINECONE_AUTO_CREATE_INDEX is false."
            )
        logger.info(
            "Creating Pinecone index",
            extra={"index": name, "dimension": self._dimension, "metric": self._settings.metric},
        )
        # ``_values`` is the reserved field the vectors API (upsert/query) addresses.
        self._client.indexes.create(
            name=name,
            schema={
                "fields": {
                    "_values": {
                        "type": "dense_vector",
                        "dimension": self._dimension,
                        "metric": self._settings.metric,
                    }
                }
            },
            deployment={
                "deployment_type": "managed",
                "cloud": self._settings.cloud,
                "region": self._settings.region,
            },
            timeout=_INDEX_READY_TIMEOUT_SECONDS,
        )


# --------------------------------------------------------------------------- #
# In-memory
# --------------------------------------------------------------------------- #
class InMemoryVectorStore:
    """Exact cosine search over vectors held in process memory.

    Data is lost on restart. Intended for local development (``RAG_VECTOR_STORE=memory``)
    and for tests.
    """

    backend = "memory"

    def __init__(self, dimension: int | None = None) -> None:
        self._dimension = dimension
        self._records: dict[str, VectorRecord] = {}

    async def upsert(self, records: Sequence[VectorRecord]) -> int:
        for record in records:
            if self._dimension is not None and len(record.values) != self._dimension:
                raise ValueError(
                    f"Vector '{record.id}' has dimension {len(record.values)}, "
                    f"expected {self._dimension}"
                )
            self._records[record.id] = record
        return len(records)

    async def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        metadata_filter: MetadataFilter | None = None,
        include_values: bool = False,
    ) -> list[VectorMatch]:
        scored = [
            VectorMatch(
                id=record.id,
                score=cosine_similarity(vector, record.values),
                metadata=dict(record.metadata),
                values=list(record.values) if include_values else None,
            )
            for record in self._records.values()
            if matches_filter(record.metadata, metadata_filter)
        ]
        scored.sort(key=lambda match: match.score, reverse=True)
        return scored[:top_k]

    async def delete_document(self, document_id: str) -> bool:
        prefix = document_id_prefix(document_id)
        doomed = [key for key in self._records if key.startswith(prefix)]
        for key in doomed:
            del self._records[key]
        return bool(doomed)

    async def stats(self) -> IndexStats:
        return IndexStats(
            backend=self.backend, dimension=self._dimension, vector_count=len(self._records)
        )


def matches_filter(metadata: dict[str, Any], metadata_filter: MetadataFilter | None) -> bool:
    """Evaluate a Pinecone-style metadata filter against a metadata dict."""
    if not metadata_filter:
        return True
    for key, condition in metadata_filter.items():
        if key == "$and":
            if not all(matches_filter(metadata, sub) for sub in condition):
                return False
            continue
        if key == "$or":
            if not any(matches_filter(metadata, sub) for sub in condition):
                return False
            continue
        value = metadata.get(key)
        if not isinstance(condition, dict):
            condition = {"$eq": condition}
        for operator, expected in condition.items():
            if operator == "$eq" and value != expected:
                return False
            if operator == "$ne" and value == expected:
                return False
            if operator == "$in" and value not in expected:
                return False
            if operator == "$nin" and value in expected:
                return False
    return True
