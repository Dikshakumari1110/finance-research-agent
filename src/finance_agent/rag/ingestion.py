"""Document ingestion: load -> chunk -> enrich -> embed -> upsert.

Ingestion is idempotent: by default the document id is a hash of the content,
and any vectors previously stored for that id are removed before the new ones
are written, so re-ingesting a revised file never leaves orphaned chunks.
"""

from __future__ import annotations

import hashlib
import time

from langchain_core.embeddings import Embeddings

from finance_agent.exceptions import DocumentProcessingError
from finance_agent.logging_config import get_logger
from finance_agent.rag.chunking import DocumentChunker
from finance_agent.rag.contextualizer import ChunkContextualizer
from finance_agent.rag.loaders import LoadedDocument, load_bytes
from finance_agent.rag.vector_store import VectorRecord, VectorStore
from finance_agent.schemas.documents import DocumentChunk, DocumentMetadata, IngestionResult

logger = get_logger(__name__)


def compute_document_id(text: str) -> str:
    """Deterministic id derived from the document content."""
    return "doc-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class IngestionPipeline:
    """Coordinates the stages of indexing a document into the vector store."""

    def __init__(
        self,
        *,
        chunker: DocumentChunker,
        embeddings: Embeddings,
        store: VectorStore,
        contextualizer: ChunkContextualizer | None = None,
        embedding_batch_size: int = 64,
    ) -> None:
        self._chunker = chunker
        self._embeddings = embeddings
        self._store = store
        self._contextualizer = contextualizer
        self._batch_size = embedding_batch_size

    async def ingest_file(
        self,
        content: bytes,
        filename: str,
        metadata: DocumentMetadata,
        *,
        document_id: str | None = None,
    ) -> IngestionResult:
        document = load_bytes(content, filename)
        return await self.ingest_document(document, metadata, document_id=document_id)

    async def ingest_text(
        self,
        text: str,
        metadata: DocumentMetadata,
        *,
        document_id: str | None = None,
    ) -> IngestionResult:
        return await self.ingest_document(
            LoadedDocument(text=text.strip()), metadata, document_id=document_id
        )

    async def ingest_document(
        self,
        document: LoadedDocument,
        metadata: DocumentMetadata,
        *,
        document_id: str | None = None,
    ) -> IngestionResult:
        started = time.perf_counter()
        doc_id = document_id or compute_document_id(document.text)

        chunks = self._build_chunks(document, metadata, doc_id)
        if not chunks:
            raise DocumentProcessingError("Document produced no indexable chunks")

        contextualized = False
        if self._contextualizer is not None:
            chunks = await self._contextualizer.contextualize(document.text, chunks)
            contextualized = any(chunk.context for chunk in chunks)

        vectors = await self._embed([chunk.embedding_text() for chunk in chunks])
        records = [
            VectorRecord(id=chunk.id, values=vector, metadata=chunk.to_vector_metadata())
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        await self._store.delete_document(doc_id)
        written = await self._store.upsert(records)

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Document ingested",
            extra={"document_id": doc_id, "chunks": written, "duration_ms": duration_ms},
        )
        return IngestionResult(
            document_id=doc_id,
            title=metadata.title,
            chunks_indexed=written,
            characters=len(document.text),
            pages=document.page_count,
            contextualized=contextualized,
            duration_ms=duration_ms,
        )

    def _build_chunks(
        self, document: LoadedDocument, metadata: DocumentMetadata, doc_id: str
    ) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                id=f"{doc_id}#{piece.index:04d}",
                document_id=doc_id,
                chunk_index=piece.index,
                text=piece.text,
                section=piece.section,
                page=document.page_for_offset(piece.start),
                metadata=metadata,
            )
            for piece in self._chunker.split(document.text)
        ]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(
                await self._embeddings.aembed_documents(texts[start : start + self._batch_size])
            )
        return vectors
