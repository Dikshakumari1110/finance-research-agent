# Deployment

## Docker

The image is built in two stages: the first stage builds a wheel into a
virtual environment, and the second copies that environment into a slim
runtime image that runs as a non-root user and has a health check. JSON
logging is on by default.

```bash
docker build -t finance-research-agent .
docker run --rm -p 8000:8000 --env-file .env finance-research-agent
```

Or with Compose:

```bash
cp .env.example .env   # add your keys
docker compose up --build -d
docker compose logs -f api
```

The container serves on port `8000` and reports healthy once `GET /health`
answers.

## Production checklist

- [ ] **Authentication.** Set `APP_API_KEY` (or put the service behind an API
      gateway or identity-aware proxy).
- [ ] **CORS.** Restrict `APP_CORS_ORIGINS` to your front-end origins.
- [ ] **Logging.** `APP_LOG_FORMAT=json`; ship stdout to your log platform and
      index on `request_id`.
- [ ] **Readiness.** Point the orchestrator's readiness probe at
      `/health/ready`. It reports `degraded` when an integration is missing,
      so alert on that.
- [ ] **Timeouts.** A research run takes tens of seconds. Raise proxy and
      load-balancer idle timeouts (≥ 120 s), or use the streaming endpoint.
      SSE keeps the connection active, and FastAPI sends keep-alive comments.
- [ ] **Pinecone.** Create the index ahead of time and set
      `PINECONE_AUTO_CREATE_INDEX=false` in production. Use namespaces to
      separate environments.
- [ ] **Quotas.** The free Alpha Vantage and Tavily tiers suit
      demonstrations. For production, use paid tiers, raise
      `ALPHA_VANTAGE_CACHE_TTL_SECONDS`, and consider a shared cache.
- [ ] **Tracing.** Enable LangSmith to inspect LLM calls and agent decisions.

## Scaling

* The API is stateless **except** for the in-memory report store and the
  per-process Alpha Vantage cache. To run several replicas, implement
  `ReportStore` on a shared backend (see below), and accept per-replica
  caching or move it to Redis.
* Research runs are I/O-bound (LLM and HTTP calls). One process handles many
  concurrent runs. Scale horizontally before adding workers.
* For long or bursty workloads, run research in a task queue and expose a
  job-status endpoint. The `ResearchService` is already independent of HTTP.

## Persistence

Reports are stored by `InMemoryReportStore`, which satisfies the
`ReportStore` protocol:

```python
class ReportStore(Protocol):
    def save(self, report: FinancialReport) -> None: ...
    def get(self, report_id: str) -> FinancialReport: ...
    def list_recent(self, limit: int = 20) -> list[ReportSummary]: ...
```

To persist reports, implement the protocol on Postgres, Redis or S3, and pass
your implementation to `AppContainer.assemble(..., report_store=...)`.
`FinancialReport` is a Pydantic model, so
`report.model_dump_json()` / `FinancialReport.model_validate_json(...)`
handle serialisation.

## Running without Docker

```bash
pip install ".[anthropic]"
finance-agent serve --host 0.0.0.0 --port 8000
# or
uvicorn finance_agent.main:app --host 0.0.0.0 --port 8000 --workers 2
```
