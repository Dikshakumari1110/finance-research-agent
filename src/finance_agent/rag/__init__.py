"""Retrieval-augmented generation: ingestion and contextual semantic retrieval."""

from finance_agent.rag.chunking import DocumentChunker, TextChunk
from finance_agent.rag.contextualizer import ChunkContextualizer
from finance_agent.rag.ingestion import IngestionPipeline, compute_document_id
from finance_agent.rag.loaders import LoadedDocument, load_bytes, load_path
from finance_agent.rag.reranker import PineconeReranker, Reranker
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.rag.vector_store import (
    InMemoryVectorStore,
    PineconeVectorStore,
    VectorMatch,
    VectorRecord,
    VectorStore,
)

__all__ = [
    "ChunkContextualizer",
    "DocumentChunker",
    "InMemoryVectorStore",
    "IngestionPipeline",
    "KnowledgeRetriever",
    "LoadedDocument",
    "PineconeReranker",
    "PineconeVectorStore",
    "Reranker",
    "TextChunk",
    "VectorMatch",
    "VectorRecord",
    "VectorStore",
    "compute_document_id",
    "load_bytes",
    "load_path",
]
