# API reference

Interactive docs are served by the running app:

* Swagger UI: <http://localhost:8000/docs>
* ReDoc: <http://localhost:8000/redoc>
* OpenAPI schema: <http://localhost:8000/openapi.json>

All business endpoints live under `/api/v1`. When `APP_API_KEY` is set, they
require the header `X-API-Key: <key>`. The health endpoints are always
public. Every response carries `X-Request-ID` and `X-Response-Time-Ms`
headers.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/research` | Run the workflow and return the report |
| `POST` | `/api/v1/research/stream` | Run the workflow, streaming Server-Sent Events |
| `GET` | `/api/v1/reports` | List recent reports |
| `GET` | `/api/v1/reports/{report_id}` | Report as JSON |
| `GET` | `/api/v1/reports/{report_id}/markdown` | Report as Markdown (`?download=true` for a file) |
| `POST` | `/api/v1/documents/upload` | Upload and index a PDF / Markdown / text file |
| `POST` | `/api/v1/documents` | Index raw text |
| `POST` | `/api/v1/documents/search` | Semantic search over the knowledge base |
| `GET` | `/api/v1/documents/stats` | Vector index statistics |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete a document and its chunks |
| `GET` | `/api/v1/market/{ticker}` | Market snapshot (`?include_news=true`) |
| `GET` | `/health` | Liveness |
| `GET` | `/health/ready` | Readiness and enabled capabilities |

---

## `POST /api/v1/research`

**Request**

```json
{
  "query": "Compare NVIDIA and AMD on AI data-center growth, valuation and key risks",
  "tickers": ["NVDA", "AMD"],
  "include_web_research": true,
  "include_knowledge_base": true,
  "include_market_data": true
}
```

| Field | Type | Notes |
|---|---|---|
| `query` | string, 5–2000 chars | Required |
| `tickers` | string[] | Optional. Normalised to upper case and de-duplicated. If omitted, the planner infers tickers. |
| `include_*` | bool | Switch individual evidence sources off |

**Response `200`** (abridged)

```json
{
  "report_id": "rpt_3f9a1c0b7d2e",
  "status": "completed",
  "duration_ms": 41873,
  "report": {
    "report_id": "rpt_3f9a1c0b7d2e",
    "title": "NVIDIA vs AMD: ...",
    "query": "Compare NVIDIA and AMD ...",
    "tickers": ["NVDA", "AMD"],
    "report_type": "comparison",
    "generated_at": "2026-12-11T09:30:12Z",
    "executive_summary": "... [W1][M1]",
    "key_takeaways": ["..."],
    "company_analyses": [{"ticker": "NVDA", "headline": "...", "analysis": "...", "strengths": [], "concerns": []}],
    "market_context": "...",
    "risks": ["..."],
    "outlook": "...",
    "research_sentiment": "mixed",
    "market_data": {"NVDA": {"price": {"last_close": 0.0, "...": "..."}, "fundamentals": {"...": "..."}}},
    "sources": [{"id": "W1", "kind": "web", "title": "...", "url": "https://..."}],
    "disclaimer": "...",
    "markdown": "# NVIDIA vs AMD ..."
  },
  "trace": [
    {"agent": "supervisor", "action": "plan", "detail": "comparison report; tickers=['NVDA', 'AMD']; 3 research questions", "duration_ms": 2310},
    {"agent": "supervisor", "action": "route -> researcher", "detail": "Gather qualitative context first."}
  ],
  "warnings": []
}
```

`status` is `completed_with_warnings` when some evidence was unavailable (a
missing key, a quota error, an unknown ticker). The `warnings` array explains
what happened.

## `POST /api/v1/research/stream`

Same request body. The response is `text/event-stream`:

```text
event: started
data: {"report_id":"rpt_3f9a1c0b7d2e","query":"Compare NVIDIA and AMD ..."}

event: agent_step
data: {"node":"supervisor","agent":"supervisor","action":"plan","detail":"...","duration_ms":2310,"timestamp":"..."}

event: agent_step
data: {"node":"researcher","agent":"researcher","action":"research","detail":"4 queries -> 11 web sources, 6 knowledge-base passages; tone mixed", ...}

event: report
data: { ...full FinancialReport... }

event: completed
data: {"report_id":"rpt_3f9a1c0b7d2e","duration_ms":41873,"warnings":[]}
```

If the run fails, an `error` event (`{"code": "...", "message": "..."}`) is
sent instead of `report` / `completed`. A Python client is provided in
[`examples/stream_client.py`](../examples/stream_client.py).

```bash
curl -N -X POST localhost:8000/api/v1/research/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "What are the main risks for Apple over the next year?"}'
```

## Reports

```bash
curl localhost:8000/api/v1/reports?limit=10
curl localhost:8000/api/v1/reports/rpt_3f9a1c0b7d2e
curl -OJ "localhost:8000/api/v1/reports/rpt_3f9a1c0b7d2e/markdown?download=true"
```

Reports are kept in an in-memory LRU store (`APP_REPORT_STORE_MAX_ITEMS`).
See [deployment.md](deployment.md#persistence) for durable storage.

## Knowledge base

### Upload a file

```bash
curl -X POST localhost:8000/api/v1/documents/upload \
  -F "file=@aapl-10k-2026.pdf" \
  -F "ticker=AAPL" \
  -F "doc_type=annual_report" \
  -F "published_date=2026-11-01"
```

Form fields: `file` (required; `.pdf`, `.md`, `.markdown`, `.txt`; up to
`RAG_MAX_UPLOAD_MB`), `title`, `ticker`, `doc_type`, `published_date`.

`doc_type` is one of `annual_report`, `quarterly_report`, `earnings_call`,
`analyst_note`, `press_release`, `research`, `other`.

**Response `201`**

```json
{
  "document_id": "doc-5d41402abc4b2a76",
  "title": "aapl-10k-2026.pdf",
  "chunks_indexed": 412,
  "characters": 486120,
  "pages": 96,
  "contextualized": true,
  "duration_ms": 58210
}
```

### Index raw text

```json
POST /api/v1/documents
{
  "text": "Transcript ...",
  "metadata": {"title": "MSFT Q1 FY2027 call", "ticker": "MSFT", "doc_type": "earnings_call", "published_date": "2026-10-28"},
  "document_id": "msft-q1-fy27-call"
}
```

### Search

```json
POST /api/v1/documents/search
{"query": "supplier concentration risk", "tickers": ["ACME"], "doc_types": ["annual_report"], "top_k": 5}
```

Each result includes `text`, `context`, `title`, `section`, `page`, `ticker`,
`score` (vector similarity) and `rerank_score` (when reranking is enabled).

### Stats and deletion

```bash
curl localhost:8000/api/v1/documents/stats
curl -X DELETE localhost:8000/api/v1/documents/doc-5d41402abc4b2a76
```

## Market data

```bash
curl "localhost:8000/api/v1/market/MSFT?include_news=true"
```

This returns `price` (returns, SMA, RSI, volatility, drawdown, trend),
`fundamentals` (valuation, margins, growth, beta, 52-week range),
`news_sentiment` (optional) and `warnings`. It uses 2–3 Alpha Vantage
requests per call. Responses are cached for `ALPHA_VANTAGE_CACHE_TTL_SECONDS`.

## Health

```bash
curl localhost:8000/health
# {"status":"ok","version":"1.0.0","environment":"production"}

curl localhost:8000/health/ready
# {"status":"degraded","capabilities":{"research":true,"knowledge_base":true,"web_search":false,"market_data":true}, ...}
```

## Errors

See [architecture.md](architecture.md#error-model) for the error envelope
and the full list of codes. Request validation errors use
`request_validation_error`, with per-field details:

```json
{
  "error": {
    "code": "request_validation_error",
    "message": "Invalid request",
    "details": {"errors": [{"loc": ["body", "query"], "msg": "String should have at least 5 characters", "type": "string_too_short"}]}
  },
  "request_id": "a1b2c3"
}
```
