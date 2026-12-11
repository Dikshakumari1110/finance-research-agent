"""Models for the RAG knowledge base (ingestion and retrieval)."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from finance_agent.schemas.common import normalize_ticker


class DocumentType(StrEnum):
    ANNUAL_REPORT = "annual_report"  # e.g. 10-K / 20-F
    QUARTERLY_REPORT = "quarterly_report"  # e.g. 10-Q
    EARNINGS_CALL = "earnings_call"
    ANALYST_NOTE = "analyst_note"
    PRESS_RELEASE = "press_release"
    RESEARCH = "research"
    OTHER = "other"


class DocumentMetadata(BaseModel):
    """Metadata supplied (or inferred) when a document is ingested."""

    title: str = Field(min_length=1, max_length=300)
    source: str = Field(default="upload", description="File name, URL or other provenance.")
    ticker: str | None = None
    doc_type: DocumentType = DocumentType.OTHER
    published_date: date | None = None
    extra: dict[str, str] = Field(default_factory=dict)

    @field_validator("ticker")
    @classmethod
    def _normalise_ticker(cls, value: str | None) -> str | None:
        return normalize_ticker(value) if value else None


class DocumentChunk(BaseModel):
    """A chunk ready to be embedded and written to the vector store."""

    id: str
    document_id: str
    chunk_index: int
    text: str = Field(description="Original chunk text, shown to the LLM and the user.")
    context: str = Field(
        default="", description="Situating context generated during contextual enrichment."
    )
    section: str | None = None
    page: int | None = None
    metadata: DocumentMetadata

    def embedding_text(self) -> str:
        """Text that is actually embedded: header + context + chunk.

        Prepending document-level context lets a chunk such as *"Revenue grew
        12%"* be found by a query about *"ACME revenue growth in FY2026"* even
        though the chunk itself never names the company or the period.
        """
        header_parts = [f"Document: {self.metadata.title}"]
        if self.metadata.ticker:
            header_parts.append(f"Company: {self.metadata.ticker}")
        header_parts.append(f"Type: {self.metadata.doc_type.value.replace('_', ' ')}")
        if self.metadata.published_date:
            header_parts.append(f"Date: {self.metadata.published_date.isoformat()}")
        if self.section:
            header_parts.append(f"Section: {self.section}")
        header = " | ".join(header_parts)
        context = f"\nContext: {self.context}" if self.context else ""
        return f"{header}{context}\n\n{self.text}"

    def to_vector_metadata(self) -> dict[str, Any]:
        """Flat metadata stored next to the vector (Pinecone accepts scalars and string lists)."""
        meta: dict[str, Any] = {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "context": self.context,
            "title": self.metadata.title,
            "source": self.metadata.source,
            "doc_type": self.metadata.doc_type.value,
        }
        optional: dict[str, Any] = {
            "ticker": self.metadata.ticker,
            "section": self.section,
            "page": self.page,
            "published_date": (
                self.metadata.published_date.isoformat() if self.metadata.published_date else None
            ),
        }
        meta.update({key: value for key, value in optional.items() if value is not None})
        return meta


class RetrievedChunk(BaseModel):
    """A chunk returned by semantic retrieval."""

    id: str
    document_id: str
    text: str
    score: float = Field(description="Vector similarity score.")
    rerank_score: float | None = Field(
        default=None, description="Cross-encoder relevance score when reranking is enabled."
    )
    title: str
    source: str
    context: str = ""
    ticker: str | None = None
    doc_type: str | None = None
    section: str | None = None
    page: int | None = None
    published_date: str | None = None

    @classmethod
    def from_metadata(
        cls, vector_id: str, score: float, metadata: dict[str, Any]
    ) -> RetrievedChunk:
        page = metadata.get("page")
        return cls(
            id=vector_id,
            score=score,
            document_id=str(metadata.get("document_id", vector_id.split("#", 1)[0])),
            text=str(metadata.get("text", "")),
            context=str(metadata.get("context", "")),
            title=str(metadata.get("title", "Untitled document")),
            source=str(metadata.get("source", "unknown")),
            ticker=metadata.get("ticker"),
            doc_type=metadata.get("doc_type"),
            section=metadata.get("section"),
            page=int(page) if page is not None else None,
            published_date=metadata.get("published_date"),
        )

    def citation_label(self) -> str:
        location = f", p.{self.page}" if self.page else ""
        section = f" - {self.section}" if self.section else ""
        return f"{self.title}{section}{location}"


# --------------------------------------------------------------------------- #
# API payloads
# --------------------------------------------------------------------------- #
class IngestTextRequest(BaseModel):
    """Ingest raw text (e.g. a pasted transcript) into the knowledge base."""

    text: str = Field(min_length=20, max_length=2_000_000)
    metadata: DocumentMetadata
    document_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_\-]{1,64}$",
        description="Optional stable id; defaults to a content hash so re-ingesting is idempotent.",
    )


class IngestionResult(BaseModel):
    document_id: str
    title: str
    chunks_indexed: int
    characters: int
    pages: int | None = None
    contextualized: bool
    duration_ms: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    tickers: list[str] = Field(default_factory=list, max_length=20)
    doc_types: list[DocumentType] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1, le=50)

    @field_validator("tickers")
    @classmethod
    def _normalise(cls, value: list[str]) -> list[str]:
        return [normalize_ticker(t) for t in value]


class SearchResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]


class DeleteDocumentResponse(BaseModel):
    document_id: str
    deleted: bool


class IndexStats(BaseModel):
    backend: str
    index_name: str | None = None
    namespace: str | None = None
    dimension: int | None = None
    vector_count: int
