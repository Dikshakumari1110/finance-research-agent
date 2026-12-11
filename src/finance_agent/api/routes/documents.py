"""Knowledge-base endpoints: ingest, search and delete documents."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from pydantic import ValidationError

from finance_agent.api.dependencies import get_ingestion_pipeline, get_retriever, get_vector_store
from finance_agent.exceptions import (
    DocumentProcessingError,
    ValidationFailedError,
    summarize_validation_errors,
)
from finance_agent.rag.ingestion import IngestionPipeline
from finance_agent.rag.loaders import SUPPORTED_EXTENSIONS
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.rag.vector_store import VectorStore
from finance_agent.schemas.documents import (
    DeleteDocumentResponse,
    DocumentMetadata,
    DocumentType,
    IndexStats,
    IngestionResult,
    IngestTextRequest,
    SearchRequest,
    SearchResponse,
)

router = APIRouter(prefix="/documents", tags=["knowledge base"])


@router.post(
    "/upload",
    response_model=IngestionResult,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF, Markdown or text file",
)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="PDF, .md, .markdown or .txt"),
    title: str | None = Form(None, description="Defaults to the file name."),
    ticker: str | None = Form(None, description="Company ticker the document is about."),
    doc_type: DocumentType = Form(DocumentType.OTHER),
    published_date: date | None = Form(None),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> IngestionResult:
    """Chunk, contextually enrich, embed and index a document.

    Re-uploading the same file is idempotent: its previous chunks are replaced.
    """
    filename = file.filename or "upload.txt"
    max_bytes = request.app.state.container.settings.rag.max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise DocumentProcessingError(
            f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit",
            details={"supported": sorted(SUPPORTED_EXTENSIONS)},
        )
    try:
        metadata = DocumentMetadata(
            title=title or filename,
            source=filename,
            ticker=ticker or None,
            doc_type=doc_type,
            published_date=published_date,
        )
    except ValidationError as exc:
        raise ValidationFailedError(
            "Invalid document metadata", details={"errors": summarize_validation_errors(exc)}
        ) from exc
    return await pipeline.ingest_file(content, filename, metadata)


@router.post(
    "",
    response_model=IngestionResult,
    status_code=status.HTTP_201_CREATED,
    summary="Index raw text",
)
async def ingest_text(
    payload: IngestTextRequest,
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> IngestionResult:
    return await pipeline.ingest_text(
        payload.text, payload.metadata, document_id=payload.document_id
    )


@router.post("/search", response_model=SearchResponse, summary="Semantic search")
async def search_documents(
    payload: SearchRequest,
    retriever: KnowledgeRetriever = Depends(get_retriever),
) -> SearchResponse:
    """Contextual semantic retrieval exactly as used by the Researcher agent."""
    results = await retriever.retrieve(
        payload.query,
        tickers=payload.tickers,
        doc_types=payload.doc_types,
        top_k=payload.top_k,
    )
    return SearchResponse(query=payload.query, results=results)


@router.get("/stats", response_model=IndexStats, summary="Vector index statistics")
async def index_stats(store: VectorStore = Depends(get_vector_store)) -> IndexStats:
    return await store.stats()


@router.delete("/{document_id}", response_model=DeleteDocumentResponse, summary="Delete a document")
async def delete_document(
    document_id: str,
    store: VectorStore = Depends(get_vector_store),
) -> DeleteDocumentResponse:
    deleted = await store.delete_document(document_id)
    return DeleteDocumentResponse(document_id=document_id, deleted=deleted)
