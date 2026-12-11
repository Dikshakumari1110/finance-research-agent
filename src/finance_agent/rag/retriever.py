"""Contextual semantic retrieval.

Pipeline for each query::

    query ──► contextualise (add tickers) ──► embed ──► vector search (fetch_k,
    metadata filter) ──► score threshold ──► rerank (cross-encoder) or MMR
    (diversity) ──► top_k chunks

If a ticker filter returns nothing (e.g. documents were ingested without a
ticker), the search is retried without the filter so the knowledge base still
contributes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

from finance_agent.config import RAGSettings
from finance_agent.logging_config import get_logger
from finance_agent.rag.ranking import maximal_marginal_relevance
from finance_agent.rag.reranker import Reranker
from finance_agent.rag.vector_store import MetadataFilter, VectorMatch, VectorStore
from finance_agent.schemas.documents import DocumentType, RetrievedChunk

logger = get_logger(__name__)


def contextualize_query(query: str, tickers: Sequence[str] = ()) -> str:
    """Align the query with how chunks were embedded (chunks carry a company header)."""
    if not tickers:
        return query
    return f"Companies: {', '.join(tickers)}\n{query}"


def build_filter(
    tickers: Sequence[str] = (), doc_types: Sequence[DocumentType] = ()
) -> MetadataFilter | None:
    clauses: list[MetadataFilter] = []
    if tickers:
        clauses.append({"ticker": {"$in": list(tickers)}})
    if doc_types:
        clauses.append({"doc_type": {"$in": [doc_type.value for doc_type in doc_types]}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class KnowledgeRetriever:
    """Semantic search over the indexed knowledge base."""

    def __init__(
        self,
        embeddings: Embeddings,
        store: VectorStore,
        settings: RAGSettings,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self._embeddings = embeddings
        self._store = store
        self._settings = settings
        self._reranker = reranker

    async def retrieve(
        self,
        query: str,
        *,
        tickers: Sequence[str] = (),
        doc_types: Sequence[DocumentType] = (),
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self._settings.top_k
        fetch_k = max(self._settings.fetch_k, k)
        query_vector = await self._embeddings.aembed_query(contextualize_query(query, tickers))
        use_mmr = self._reranker is None and self._settings.mmr_lambda < 1.0

        metadata_filter = build_filter(tickers, doc_types)
        matches = await self._store.query(
            query_vector, top_k=fetch_k, metadata_filter=metadata_filter, include_values=use_mmr
        )
        if not matches and tickers:
            logger.debug("No ticker-filtered matches; retrying without ticker filter")
            matches = await self._store.query(
                query_vector,
                top_k=fetch_k,
                metadata_filter=build_filter((), doc_types),
                include_values=use_mmr,
            )

        matches = [match for match in matches if match.score >= self._settings.min_score]
        if not matches:
            return []

        if self._reranker is not None:
            candidates = [self._to_chunk(match) for match in matches]
            return await self._reranker.rerank(query, candidates, top_n=k)
        if use_mmr:
            matches = self._apply_mmr(query_vector, matches, k)
        return [self._to_chunk(match) for match in matches[:k]]

    async def retrieve_many(
        self,
        queries: Sequence[str],
        *,
        tickers: Sequence[str] = (),
        top_k: int | None = None,
        max_results: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve for several queries concurrently and merge (best score wins)."""
        batches = await asyncio.gather(
            *(self.retrieve(query, tickers=tickers, top_k=top_k) for query in queries)
        )
        best: dict[str, RetrievedChunk] = {}
        for chunk in (chunk for batch in batches for chunk in batch):
            current = best.get(chunk.id)
            if current is None or _rank_key(chunk) > _rank_key(current):
                best[chunk.id] = chunk
        merged = sorted(best.values(), key=_rank_key, reverse=True)
        return merged[: max_results or self._settings.top_k * 2]

    def _apply_mmr(
        self, query_vector: list[float], matches: list[VectorMatch], k: int
    ) -> list[VectorMatch]:
        with_values = [match for match in matches if match.values]
        if len(with_values) <= k:
            return matches
        order = maximal_marginal_relevance(
            query_vector,
            [match.values for match in with_values if match.values],
            k=k,
            lambda_mult=self._settings.mmr_lambda,
        )
        return [with_values[index] for index in order]

    @staticmethod
    def _to_chunk(match: VectorMatch) -> RetrievedChunk:
        return RetrievedChunk.from_metadata(match.id, round(match.score, 4), match.metadata)


def _rank_key(chunk: RetrievedChunk) -> float:
    return chunk.rerank_score if chunk.rerank_score is not None else chunk.score
