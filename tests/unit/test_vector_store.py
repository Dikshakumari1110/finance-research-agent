from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from finance_agent.config import PineconeSettings
from finance_agent.exceptions import ConfigurationError, ExternalServiceError
from finance_agent.rag.ranking import cosine_similarity, maximal_marginal_relevance
from finance_agent.rag.vector_store import (
    InMemoryVectorStore,
    PineconeVectorStore,
    VectorRecord,
    matches_filter,
)


def record(record_id: str, values: list[float], **metadata: Any) -> VectorRecord:
    return VectorRecord(id=record_id, values=values, metadata={"document_id": "d", **metadata})


class TestRanking:
    def test_cosine(self) -> None:
        assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert cosine_similarity([0, 0], [1, 1]) == 0.0

    def test_cosine_dimension_mismatch(self) -> None:
        with pytest.raises(ValueError, match="dimensions"):
            cosine_similarity([1, 0], [1, 0, 0])

    def test_mmr_prefers_diverse_results(self) -> None:
        query = [1.0, 0.0, 0.0]
        candidates = [[0.99, 0.1, 0.0], [0.98, 0.12, 0.0], [0.7, 0.0, 0.7]]
        assert maximal_marginal_relevance(query, candidates, k=2, lambda_mult=1.0) == [0, 1]
        assert maximal_marginal_relevance(query, candidates, k=2, lambda_mult=0.5) == [0, 2]

    def test_mmr_edge_cases(self) -> None:
        assert maximal_marginal_relevance([1.0], [], k=3) == []
        assert maximal_marginal_relevance([1.0], [[1.0]], k=0) == []


class TestMetadataFilter:
    @pytest.mark.parametrize(
        ("flt", "expected"),
        [
            (None, True),
            ({"ticker": "ACME"}, True),
            ({"ticker": {"$eq": "INIT"}}, False),
            ({"ticker": {"$ne": "INIT"}}, True),
            ({"ticker": {"$in": ["ACME", "INIT"]}}, True),
            ({"ticker": {"$nin": ["ACME"]}}, False),
            ({"$and": [{"ticker": "ACME"}, {"doc_type": "analyst_note"}]}, True),
            ({"$and": [{"ticker": "ACME"}, {"doc_type": "press_release"}]}, False),
            ({"$or": [{"ticker": "INIT"}, {"doc_type": "analyst_note"}]}, True),
            ({"missing": {"$in": ["x"]}}, False),
        ],
    )
    def test_operators(self, flt: dict[str, Any] | None, expected: bool) -> None:
        metadata = {"ticker": "ACME", "doc_type": "analyst_note"}
        assert matches_filter(metadata, flt) is expected


class TestInMemoryVectorStore:
    async def test_query_orders_by_similarity_and_filters(self) -> None:
        store = InMemoryVectorStore(dimension=2)
        await store.upsert(
            [
                record("a#0", [1.0, 0.0], ticker="ACME"),
                record("b#0", [0.8, 0.2], ticker="INIT"),
                record("c#0", [0.0, 1.0], ticker="ACME"),
            ]
        )
        matches = await store.query([1.0, 0.0], top_k=3)
        assert [match.id for match in matches] == ["a#0", "b#0", "c#0"]

        filtered = await store.query(
            [1.0, 0.0], top_k=3, metadata_filter={"ticker": {"$in": ["INIT"]}}
        )
        assert [match.id for match in filtered] == ["b#0"]

    async def test_include_values(self) -> None:
        store = InMemoryVectorStore()
        await store.upsert([record("a#0", [1.0, 0.0])])
        assert (await store.query([1.0, 0.0], top_k=1))[0].values is None
        assert (await store.query([1.0, 0.0], top_k=1, include_values=True))[0].values == [1.0, 0.0]

    async def test_dimension_is_enforced(self) -> None:
        store = InMemoryVectorStore(dimension=3)
        with pytest.raises(ValueError, match="dimension"):
            await store.upsert([record("a#0", [1.0, 0.0])])

    async def test_delete_document_by_prefix(self) -> None:
        store = InMemoryVectorStore()
        await store.upsert(
            [record("doc-1#0000", [1.0]), record("doc-1#0001", [1.0]), record("doc-2#0000", [1.0])]
        )
        assert await store.delete_document("doc-1") is True
        assert await store.delete_document("doc-1") is False
        assert (await store.stats()).vector_count == 1


# --------------------------------------------------------------------------- #
# Pinecone (with a fake SDK client)
# --------------------------------------------------------------------------- #
class FakeIndex:
    def __init__(self) -> None:
        self.upserts: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.ids = [f"doc-1#{i:04d}" for i in range(3)]

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str, show_progress: bool) -> None:
        self.upserts.append({"count": len(vectors), "namespace": namespace})

    def query(self, **kwargs: Any) -> Any:
        self.last_query = kwargs
        return SimpleNamespace(
            matches=[
                SimpleNamespace(
                    id="doc-1#0000", score=0.91, metadata={"text": "hello"}, values=[0.1, 0.2]
                )
            ]
        )

    def list(self, *, prefix: str, namespace: str) -> Any:
        matching = [SimpleNamespace(id=i) for i in self.ids if i.startswith(prefix)]
        yield SimpleNamespace(vectors=matching[:2])
        yield SimpleNamespace(vectors=matching[2:])

    def delete(self, *, ids: list[str], namespace: str) -> None:
        self.deleted.extend(ids)

    def describe_index_stats(self) -> Any:
        return SimpleNamespace(
            dimension=256, namespaces={"test-ns": SimpleNamespace(vector_count=42)}
        )


class FakeIndexes:
    def __init__(self, exists: bool) -> None:
        self._exists = exists
        self.created: dict[str, Any] | None = None

    def exists(self, name: str) -> bool:
        return self._exists

    def create(self, **kwargs: Any) -> None:
        self.created = kwargs


class FakePinecone:
    def __init__(self, exists: bool = True) -> None:
        self.indexes = FakeIndexes(exists)
        self.index = FakeIndex()

    def Index(self, name: str) -> FakeIndex:
        return self.index


@pytest.fixture
def pc_settings() -> PineconeSettings:
    return PineconeSettings(api_key="pc-test", index_name="test-index", namespace="test-ns")


class TestPineconeVectorStore:
    def test_requires_api_key(self) -> None:
        with pytest.raises(ConfigurationError):
            PineconeVectorStore(PineconeSettings(api_key=None), dimension=8)

    async def test_creates_missing_index_with_schema(self, pc_settings: PineconeSettings) -> None:
        fake = FakePinecone(exists=False)
        store = PineconeVectorStore(pc_settings, dimension=256, client=fake)  # type: ignore[arg-type]
        await store.upsert([record("doc-1#0000", [0.1] * 256)])

        created = fake.indexes.created
        assert created is not None
        assert created["name"] == "test-index"
        assert created["schema"]["fields"]["_values"] == {
            "type": "dense_vector",
            "dimension": 256,
            "metric": "cosine",
        }
        assert created["deployment"]["deployment_type"] == "managed"

    async def test_missing_index_without_autocreate(self) -> None:
        settings = PineconeSettings(api_key="pc", auto_create_index=False)
        store = PineconeVectorStore(settings, dimension=8, client=FakePinecone(exists=False))  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="does not exist"):
            await store.stats()

    async def test_upsert_is_batched(self, pc_settings: PineconeSettings) -> None:
        fake = FakePinecone()
        store = PineconeVectorStore(pc_settings, dimension=2, client=fake)  # type: ignore[arg-type]
        written = await store.upsert([record(f"d#{i}", [1.0, 0.0]) for i in range(250)])
        assert written == 250
        assert [batch["count"] for batch in fake.index.upserts] == [100, 100, 50]
        assert fake.index.upserts[0]["namespace"] == "test-ns"

    async def test_query_maps_matches(self, pc_settings: PineconeSettings) -> None:
        fake = FakePinecone()
        store = PineconeVectorStore(pc_settings, dimension=2, client=fake)  # type: ignore[arg-type]
        matches = await store.query(
            [0.1, 0.2], top_k=5, metadata_filter={"ticker": "ACME"}, include_values=True
        )
        assert matches[0].id == "doc-1#0000"
        assert matches[0].values == [0.1, 0.2]
        assert fake.index.last_query["filter"] == {"ticker": "ACME"}
        assert fake.index.last_query["include_metadata"] is True

    async def test_delete_document_lists_ids_by_prefix(self, pc_settings: PineconeSettings) -> None:
        fake = FakePinecone()
        store = PineconeVectorStore(pc_settings, dimension=2, client=fake)  # type: ignore[arg-type]
        assert await store.delete_document("doc-1") is True
        assert fake.index.deleted == fake.index.ids
        assert await store.delete_document("doc-404") is False

    async def test_stats(self, pc_settings: PineconeSettings) -> None:
        store = PineconeVectorStore(pc_settings, dimension=256, client=FakePinecone())  # type: ignore[arg-type]
        stats = await store.stats()
        assert stats.vector_count == 42
        assert stats.namespace == "test-ns"

    async def test_sdk_errors_are_wrapped(self, pc_settings: PineconeSettings) -> None:
        fake = FakePinecone()

        def explode(**_: Any) -> None:
            raise RuntimeError("network down")

        fake.index.query = explode  # type: ignore[method-assign]
        store = PineconeVectorStore(pc_settings, dimension=2, client=fake)  # type: ignore[arg-type]
        with pytest.raises(ExternalServiceError, match="network down"):
            await store.query([0.0, 1.0], top_k=1)
