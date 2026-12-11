from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from finance_agent.config import RAGSettings
from finance_agent.exceptions import ExternalServiceError
from finance_agent.rag.chunking import DocumentChunker
from finance_agent.rag.contextualizer import ChunkContextualizer
from finance_agent.rag.embeddings import PineconeInferenceEmbeddings
from finance_agent.rag.ingestion import IngestionPipeline, compute_document_id
from finance_agent.rag.reranker import PineconeReranker
from finance_agent.rag.retriever import KnowledgeRetriever, build_filter, contextualize_query
from finance_agent.rag.vector_store import InMemoryVectorStore
from finance_agent.schemas.documents import DocumentMetadata, DocumentType, RetrievedChunk
from tests.fakes import ACME_NOTE, KeywordEmbeddings, ScriptedChatModel, make_pdf

DIM = 256


def rag_settings(**overrides: Any) -> RAGSettings:
    values: dict[str, Any] = {
        "vector_store": "memory",
        "chunk_size": 300,
        "chunk_overlap": 40,
        "top_k": 3,
        "fetch_k": 10,
        "min_score": 0.05,
        "mmr_lambda": 1.0,
    }
    values.update(overrides)
    return RAGSettings(**values)


def pipeline(
    store: InMemoryVectorStore,
    embeddings: KeywordEmbeddings,
    contextualizer: ChunkContextualizer | None = None,
) -> IngestionPipeline:
    return IngestionPipeline(
        chunker=DocumentChunker(300, 40),
        embeddings=embeddings,
        store=store,
        contextualizer=contextualizer,
        embedding_batch_size=2,
    )


ACME_META = DocumentMetadata(title="Acme FY2026 note", ticker="acme", doc_type="analyst_note")
INIT_TEXT = (
    "Initech Inc. annual summary. Initech sells printer software to banks. "
    "Margins declined because of rising support costs and weak demand in Europe."
)


class TestDocumentChunkModel:
    def test_embedding_text_includes_context_header(self) -> None:
        from finance_agent.schemas.documents import DocumentChunk

        chunk = DocumentChunk(
            id="d#0000",
            document_id="d",
            chunk_index=0,
            text="Revenue grew 12%.",
            context="Describes Acme FY2026 results.",
            section="Results",
            metadata=ACME_META,
        )
        text = chunk.embedding_text()
        assert text.startswith("Document: Acme FY2026 note | Company: ACME | Type: analyst note")
        assert "Section: Results" in text
        assert "Context: Describes Acme FY2026 results." in text
        assert text.endswith("Revenue grew 12%.")
        meta = chunk.to_vector_metadata()
        assert meta["ticker"] == "ACME"
        assert "page" not in meta  # None values are not stored


class TestIngestion:
    async def test_ingest_text_indexes_chunks(self) -> None:
        store, embeddings = InMemoryVectorStore(DIM), KeywordEmbeddings(DIM)
        result = await pipeline(store, embeddings).ingest_text(ACME_NOTE, ACME_META)

        assert result.document_id == compute_document_id(ACME_NOTE.strip())
        assert result.chunks_indexed == (await store.stats()).vector_count
        assert result.chunks_indexed >= 3
        assert result.contextualized is False

    async def test_reingestion_replaces_previous_chunks(self) -> None:
        store, embeddings = InMemoryVectorStore(DIM), KeywordEmbeddings(DIM)
        ingest = pipeline(store, embeddings)
        await ingest.ingest_text(ACME_NOTE, ACME_META, document_id="acme-note")
        await ingest.ingest_text(
            "Short replacement text about Acme.", ACME_META, document_id="acme-note"
        )
        assert (await store.stats()).vector_count == 1

    async def test_ingest_pdf_records_pages(self) -> None:
        store, embeddings = InMemoryVectorStore(DIM), KeywordEmbeddings(DIM)
        pdf = make_pdf(["Acme cash position is strong.", "Acme risk factors include suppliers."])
        result = await pipeline(store, embeddings).ingest_file(pdf, "acme.pdf", ACME_META)
        assert result.pages == 2
        matches = await store.query(await embeddings.aembed_query("risk"), top_k=5)
        assert {match.metadata.get("page") for match in matches} <= {1, 2}

    async def test_contextualizer_adds_context(self) -> None:
        store, embeddings = InMemoryVectorStore(DIM), KeywordEmbeddings(DIM)
        llm = ScriptedChatModel(text="  This chunk covers Acme FY2026 risk factors.  ")
        contextualizer = ChunkContextualizer(llm, concurrency=2)
        result = await pipeline(store, embeddings, contextualizer).ingest_text(ACME_NOTE, ACME_META)

        assert result.contextualized is True
        assert llm.count("text") == result.chunks_indexed
        match = (await store.query(await embeddings.aembed_query("Acme"), top_k=1))[0]
        assert match.metadata["context"] == "This chunk covers Acme FY2026 risk factors."

    async def test_contextualizer_failure_is_tolerated(self) -> None:
        class BrokenModel(ScriptedChatModel):
            def _generate(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("provider outage")

        store, embeddings = InMemoryVectorStore(DIM), KeywordEmbeddings(DIM)
        contextualizer = ChunkContextualizer(BrokenModel(), concurrency=2)
        result = await pipeline(store, embeddings, contextualizer).ingest_text(ACME_NOTE, ACME_META)
        assert result.contextualized is False
        assert result.chunks_indexed > 0

    def test_long_documents_are_truncated_for_context(self) -> None:
        contextualizer = ChunkContextualizer(ScriptedChatModel(), max_document_chars=100)
        excerpt = contextualizer._document_excerpt("x" * 1000)
        assert "[... document truncated ...]" in excerpt
        assert len(excerpt) < 200


class TestRetriever:
    @pytest.fixture
    async def indexed(self) -> tuple[InMemoryVectorStore, KeywordEmbeddings]:
        store, embeddings = InMemoryVectorStore(DIM), KeywordEmbeddings(DIM)
        ingest = pipeline(store, embeddings)
        await ingest.ingest_text(ACME_NOTE, ACME_META)
        await ingest.ingest_text(
            INIT_TEXT,
            DocumentMetadata(title="Initech summary", ticker="INIT", doc_type="annual_report"),
        )
        return store, embeddings

    async def test_relevant_chunk_ranks_first(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings())
        results = await retriever.retrieve("contract manufacturer supplier disruption risk")
        assert results
        assert "contract manufacturer" in results[0].text
        assert results[0].section == "Risk Factors"
        assert results[0].ticker == "ACME"

    async def test_ticker_filter(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings())
        results = await retriever.retrieve("margins declined", tickers=["INIT"])
        assert results
        assert {chunk.ticker for chunk in results} == {"INIT"}

    async def test_doc_type_filter(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings())
        results = await retriever.retrieve("company", doc_types=[DocumentType.ANNUAL_REPORT])
        assert {chunk.doc_type for chunk in results} == {"annual_report"}

    async def test_falls_back_when_ticker_filter_is_empty(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings())
        results = await retriever.retrieve("Acme cash share repurchase", tickers=["ZZZZ"])
        assert results  # unfiltered retry found Acme passages

    async def test_min_score_threshold(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings(min_score=0.99))
        assert await retriever.retrieve("completely unrelated astronomy question") == []

    async def test_mmr_path_returns_top_k(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings(mmr_lambda=0.5, top_k=2))
        results = await retriever.retrieve("Acme revenue cash risk")
        assert len(results) == 2
        assert len({chunk.id for chunk in results}) == 2

    async def test_reranker_takes_precedence(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        class ReverseReranker:
            async def rerank(
                self, query: str, chunks: list[RetrievedChunk], *, top_n: int
            ) -> list[RetrievedChunk]:
                return [
                    chunk.model_copy(update={"rerank_score": float(i)})
                    for i, chunk in enumerate(reversed(chunks))
                ][:top_n]

        store, embeddings = indexed
        retriever = KnowledgeRetriever(
            embeddings, store, rag_settings(), reranker=ReverseReranker()
        )
        results = await retriever.retrieve("Acme")
        assert results[0].rerank_score == 0.0

    async def test_retrieve_many_deduplicates(
        self, indexed: tuple[InMemoryVectorStore, KeywordEmbeddings]
    ) -> None:
        store, embeddings = indexed
        retriever = KnowledgeRetriever(embeddings, store, rag_settings())
        results = await retriever.retrieve_many(["Acme risk", "Acme supplier risk"], max_results=10)
        ids = [chunk.id for chunk in results]
        assert len(ids) == len(set(ids))
        assert results == sorted(results, key=lambda chunk: chunk.score, reverse=True)

    def test_query_contextualisation_and_filters(self) -> None:
        assert contextualize_query("growth?", ["ACME"]) == "Companies: ACME\ngrowth?"
        assert contextualize_query("growth?") == "growth?"
        assert build_filter() is None
        assert build_filter(["ACME"]) == {"ticker": {"$in": ["ACME"]}}
        assert build_filter(["ACME"], [DocumentType.EARNINGS_CALL]) == {
            "$and": [
                {"ticker": {"$in": ["ACME"]}},
                {"doc_type": {"$in": ["earnings_call"]}},
            ]
        }


class TestPineconeInference:
    class FakeInference:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def embed(self, *, model: str, inputs: list[str], parameters: dict[str, Any]) -> Any:
            from pinecone import DenseEmbedding

            self.calls.append({"model": model, "n": len(inputs), **parameters})
            return SimpleNamespace(
                data=[DenseEmbedding(values=[0.1, 0.2], vector_type="dense") for _ in inputs]
            )

        def rerank(self, **kwargs: Any) -> Any:
            self.rerank_kwargs = kwargs
            return SimpleNamespace(
                data=[SimpleNamespace(index=1, score=0.9), SimpleNamespace(index=0, score=0.4)]
            )

    def test_embeddings_batch_and_input_types(self) -> None:
        inference = self.FakeInference()
        client = SimpleNamespace(inference=inference)
        embedder = PineconeInferenceEmbeddings(
            api_key="",
            model="llama-text-embed-v2",
            dimensions=1024,
            batch_size=2,
            client=client,  # type: ignore[arg-type]
        )
        vectors = embedder.embed_documents(["a", "b", "c"])
        assert len(vectors) == 3
        assert [call["n"] for call in inference.calls] == [2, 1]
        assert inference.calls[0]["input_type"] == "passage"
        assert inference.calls[0]["dimension"] == 1024
        embedder.embed_query("q")
        assert inference.calls[-1]["input_type"] == "query"

    def test_embedding_errors_are_wrapped(self) -> None:
        class Broken:
            def embed(self, **_: Any) -> None:
                raise RuntimeError("quota")

        embedder = PineconeInferenceEmbeddings(
            api_key="",
            model="m",
            client=SimpleNamespace(inference=Broken()),  # type: ignore[arg-type]
        )
        with pytest.raises(ExternalServiceError, match="quota"):
            embedder.embed_query("q")

    async def test_reranker_reorders_and_scores(self) -> None:
        inference = self.FakeInference()
        reranker = PineconeReranker(SimpleNamespace(inference=inference))  # type: ignore[arg-type]
        chunks = [
            RetrievedChunk(
                id=f"d#{i}", document_id="d", text=f"t{i}", score=0.5, title="T", source="s"
            )
            for i in range(2)
        ]
        ranked = await reranker.rerank("q", chunks, top_n=2)
        assert [chunk.id for chunk in ranked] == ["d#1", "d#0"]
        assert ranked[0].rerank_score == 0.9
        assert inference.rerank_kwargs["model"] == "bge-reranker-v2-m3"

    async def test_reranker_failure_keeps_order(self) -> None:
        class Broken:
            def rerank(self, **_: Any) -> None:
                raise RuntimeError("down")

        reranker = PineconeReranker(SimpleNamespace(inference=Broken()))  # type: ignore[arg-type]
        chunks = [
            RetrievedChunk(id=f"d#{i}", document_id="d", text="t", score=0.5, title="T", source="s")
            for i in range(3)
        ]
        assert await reranker.rerank("q", chunks, top_n=2) == chunks[:2]
        assert await reranker.rerank("q", [], top_n=2) == []
