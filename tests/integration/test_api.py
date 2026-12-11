"""HTTP API tests through FastAPI's TestClient (offline, with fakes)."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from finance_agent.api.app import create_app
from finance_agent.config import AppSettings
from finance_agent.container import AppContainer
from tests.conftest import make_settings
from tests.fakes import ACME_NOTE, FakeMarketDataProvider, make_pdf, scripted_llm

pytestmark = pytest.mark.integration

API = "/api/v1"


def ingest_acme_note(client: TestClient) -> str:
    response = client.post(
        f"{API}/documents",
        json={
            "text": ACME_NOTE,
            "metadata": {"title": "Acme note", "ticker": "acme", "doc_type": "analyst_note"},
        },
    )
    assert response.status_code == 201, response.text
    return str(response.json()["document_id"])


class TestHealth:
    def test_liveness(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.headers["X-Request-ID"]

    def test_request_id_is_echoed(self, client: TestClient) -> None:
        response = client.get("/health", headers={"X-Request-ID": "abc-123"})
        assert response.headers["X-Request-ID"] == "abc-123"

    def test_readiness_ready(self, client: TestClient) -> None:
        body = client.get("/health/ready").json()
        assert body["status"] == "ready"
        assert all(body["capabilities"].values())
        assert body["vector_store"] == "memory"

    def test_readiness_degraded(self) -> None:
        container = AppContainer.assemble(make_settings())
        with TestClient(create_app(container=container)) as client:
            body = client.get("/health/ready").json()
        assert body["status"] == "degraded"
        assert body["capabilities"]["research"] is False

    def test_root_redirects_to_docs(self, client: TestClient) -> None:
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == "/docs"

    def test_openapi_schema(self, client: TestClient) -> None:
        paths = client.get("/openapi.json").json()["paths"]
        assert f"{API}/research" in paths
        assert f"{API}/research/stream" in paths
        assert f"{API}/documents/upload" in paths


class TestResearch:
    def test_run_research(self, client: TestClient) -> None:
        ingest_acme_note(client)
        response = client.post(f"{API}/research", json={"query": "Compare Acme and Initech"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "completed"
        assert body["report"]["tickers"] == ["ACME", "INIT"]
        assert body["report"]["markdown"].startswith("# ")
        assert len(body["trace"]) == 8

    def test_validation_error_envelope(self, client: TestClient) -> None:
        response = client.post(f"{API}/research", json={"query": "hi"})
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "request_validation_error"
        assert error["details"]["errors"][0]["loc"][-1] == "query"

    def test_invalid_ticker_in_request(self, client: TestClient) -> None:
        response = client.post(
            f"{API}/research", json={"query": "Compare these", "tickers": ["not a ticker"]}
        )
        assert response.status_code == 422

    def test_stream_research(self, client: TestClient) -> None:
        events: list[tuple[str, dict[str, object]]] = []
        with client.stream(
            "POST", f"{API}/research/stream", json={"query": "Compare ACME and INIT"}
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            event_name = None
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:") and event_name:
                    events.append((event_name, json.loads(line.split(":", 1)[1])))
        names = [name for name, _ in events]
        assert names[0] == "started"
        assert "agent_step" in names
        assert names[-2:] == ["report", "completed"]

    def test_research_unavailable_without_llm(self) -> None:
        container = AppContainer.assemble(make_settings())
        with TestClient(create_app(container=container)) as client:
            response = client.post(f"{API}/research", json={"query": "Compare ACME and INIT"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "service_unavailable"


class TestReports:
    def test_list_get_and_markdown(self, client: TestClient) -> None:
        report_id = client.post(f"{API}/research", json={"query": "ACME outlook"}).json()[
            "report_id"
        ]
        listing = client.get(f"{API}/reports").json()
        assert listing[0]["report_id"] == report_id

        report = client.get(f"{API}/reports/{report_id}").json()
        assert report["report_id"] == report_id

        markdown = client.get(f"{API}/reports/{report_id}/markdown?download=true")
        assert markdown.status_code == 200
        assert markdown.headers["content-type"].startswith("text/markdown")
        assert f'filename="{report_id}.md"' in markdown.headers["content-disposition"]

    def test_missing_report(self, client: TestClient) -> None:
        response = client.get(f"{API}/reports/rpt_missing")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"


class TestDocuments:
    def test_ingest_search_stats_delete(self, client: TestClient) -> None:
        document_id = ingest_acme_note(client)

        stats = client.get(f"{API}/documents/stats").json()
        assert stats["vector_count"] > 0
        assert stats["backend"] == "memory"

        results = client.post(
            f"{API}/documents/search",
            json={"query": "supplier disruption risk", "tickers": ["ACME"], "top_k": 2},
        ).json()["results"]
        assert results
        assert "contract manufacturer" in results[0]["text"]

        deleted = client.delete(f"{API}/documents/{document_id}").json()
        assert deleted == {"document_id": document_id, "deleted": True}
        assert client.get(f"{API}/documents/stats").json()["vector_count"] == 0

    def test_upload_markdown_and_pdf(self, client: TestClient) -> None:
        response = client.post(
            f"{API}/documents/upload",
            files={"file": ("acme_note.md", ACME_NOTE.encode(), "text/markdown")},
            data={"ticker": "ACME", "doc_type": "analyst_note", "published_date": "2026-11-30"},
        )
        assert response.status_code == 201, response.text
        assert response.json()["title"] == "acme_note.md"

        pdf = make_pdf(["Initech quarterly results were weak.", "Initech margins fell."])
        response = client.post(
            f"{API}/documents/upload",
            files={"file": ("initech.pdf", pdf, "application/pdf")},
            data={"title": "Initech Q3", "ticker": "INIT"},
        )
        assert response.status_code == 201, response.text
        assert response.json()["pages"] == 2

    def test_upload_rejects_unsupported_type(self, client: TestClient) -> None:
        response = client.post(
            f"{API}/documents/upload", files={"file": ("data.xlsx", b"PK...", "application/zip")}
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "document_processing_error"

    def test_upload_rejects_bad_ticker(self, client: TestClient) -> None:
        response = client.post(
            f"{API}/documents/upload",
            files={"file": ("note.md", ACME_NOTE.encode(), "text/markdown")},
            data={"ticker": "not valid"},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_failed"


class TestMarket:
    def test_snapshot(self, client: TestClient) -> None:
        body = client.get(f"{API}/market/acme?include_news=true").json()
        assert body["ticker"] == "ACME"
        assert body["price"]["observations"] == 100
        assert body["news_sentiment"]["label"] == "Somewhat-Bullish"

    def test_unknown_symbol(self, client: TestClient) -> None:
        response = client.get(f"{API}/market/ZZZZ")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "symbol_not_found"

    def test_invalid_symbol(self, client: TestClient) -> None:
        response = client.get(f"{API}/market/not!valid")
        assert response.status_code == 422

    def test_rate_limit_maps_to_429(self) -> None:
        container = AppContainer.assemble(
            make_settings(), market_client=FakeMarketDataProvider(rate_limited=True)
        )
        with TestClient(create_app(container=container)) as client:
            response = client.get(f"{API}/market/ACME")
        assert response.status_code == 429
        assert response.json()["error"]["details"]["provider"] == "alpha_vantage"


class TestSecurity:
    @pytest.fixture
    def secured_client(self) -> Iterator[TestClient]:
        settings = make_settings(app=AppSettings(env="test", api_key="s3cret"))
        container = AppContainer.assemble(
            settings, llm=scripted_llm(), market_client=FakeMarketDataProvider()
        )
        with TestClient(create_app(container=container)) as client:
            yield client

    def test_missing_key_is_rejected(self, secured_client: TestClient) -> None:
        response = secured_client.get(f"{API}/market/ACME")
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "http_401"

    def test_valid_key_is_accepted(self, secured_client: TestClient) -> None:
        response = secured_client.get(f"{API}/market/ACME", headers={"X-API-Key": "s3cret"})
        assert response.status_code == 200

    def test_health_is_public(self, secured_client: TestClient) -> None:
        assert secured_client.get("/health").status_code == 200
