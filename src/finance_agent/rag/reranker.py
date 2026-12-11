"""Optional second-stage reranking with a cross-encoder."""

from __future__ import annotations

import asyncio
from typing import Protocol

from pinecone import Pinecone

from finance_agent.logging_config import get_logger
from finance_agent.schemas.documents import RetrievedChunk

logger = get_logger(__name__)


class Reranker(Protocol):
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]: ...


class PineconeReranker:
    """Rerank candidates with a Pinecone-hosted model (default ``bge-reranker-v2-m3``).

    Vector similarity is a fast first-stage filter; a cross-encoder reads the
    query and each passage together and is markedly better at ordering the
    final handful of results. If reranking fails, the original order is kept.
    """

    def __init__(self, client: Pinecone, *, model: str = "bge-reranker-v2-m3") -> None:
        self._client = client
        self._model = model

    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        documents = [{"id": chunk.id, "text": chunk.text} for chunk in chunks]
        try:
            result = await asyncio.to_thread(
                self._client.inference.rerank,
                model=self._model,
                query=query,
                documents=documents,
                rank_fields=["text"],
                top_n=min(top_n, len(chunks)),
                return_documents=False,
            )
        except Exception as exc:
            logger.warning("Reranking failed; using vector order", extra={"error": str(exc)})
            return chunks[:top_n]
        return [
            chunks[item.index].model_copy(update={"rerank_score": round(float(item.score), 4)})
            for item in result.data
        ]
