"""Contextual chunk enrichment ("contextual retrieval").

A chunk taken out of a 100-page filing often lacks the information needed to
retrieve it: *"Segment revenue increased 14% year over year"* never names the
company, the segment or the period. Before embedding, we ask the LLM for one or
two sentences that situate the chunk in its document and store that context
alongside the chunk. The context is embedded together with the chunk text.

Enrichment is best-effort: if the LLM fails for a chunk, ingestion continues
with an empty context for that chunk.
"""

from __future__ import annotations

import asyncio

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from finance_agent.logging_config import get_logger
from finance_agent.prompts import CHUNK_CONTEXT_PROMPT
from finance_agent.schemas.documents import DocumentChunk

logger = get_logger(__name__)

_MAX_CONTEXT_CHARS = 400


class ChunkContextualizer:
    """Generate situating context for chunks with bounded concurrency."""

    def __init__(
        self,
        llm: BaseChatModel,
        *,
        concurrency: int = 4,
        max_document_chars: int = 12_000,
    ) -> None:
        self._llm = llm
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_document_chars = max_document_chars

    async def contextualize(
        self, document_text: str, chunks: list[DocumentChunk]
    ) -> list[DocumentChunk]:
        excerpt = self._document_excerpt(document_text)
        results = await asyncio.gather(*(self._one(excerpt, chunk) for chunk in chunks))
        succeeded = sum(1 for chunk in results if chunk.context)
        logger.info(
            "Contextual enrichment complete",
            extra={"chunks": len(chunks), "enriched": succeeded},
        )
        return list(results)

    async def _one(self, excerpt: str, chunk: DocumentChunk) -> DocumentChunk:
        prompt = CHUNK_CONTEXT_PROMPT.format(
            title=chunk.metadata.title,
            document=excerpt,
            chunk=chunk.text,
        )
        async with self._semaphore:
            try:
                response = await self._llm.ainvoke([HumanMessage(content=prompt)])
            except Exception as exc:
                logger.warning(
                    "Chunk contextualisation failed",
                    extra={"chunk_id": chunk.id, "error": str(exc)},
                )
                return chunk
        context = " ".join(response.text.split())[:_MAX_CONTEXT_CHARS]
        return chunk.model_copy(update={"context": context})

    def _document_excerpt(self, text: str) -> str:
        if len(text) <= self._max_document_chars:
            return text
        head = text[: int(self._max_document_chars * 0.8)]
        tail = text[-int(self._max_document_chars * 0.2) :]
        return f"{head}\n\n[... document truncated ...]\n\n{tail}"
