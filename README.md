<div align="center">

# 📈 Finance Research Agent

**A multi-agent AI system that researches companies and writes cited financial reports.**

A LangGraph supervisor coordinates **Researcher**, **Data** and **Synthesizer** agents over a
**Pinecone RAG** knowledge base, **Tavily** web research and **Alpha Vantage** market data,
served through a **FastAPI** service and a CLI.

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-supervisor%20graph-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Pinecone](https://img.shields.io/badge/Pinecone-vector%20search-000000)](https://www.pinecone.io/)
[![Tests](https://img.shields.io/badge/tests-231%20passing-brightgreen)](#-testing--quality)
[![Coverage](https://img.shields.io/badge/coverage-96%25-brightgreen)](#-testing--quality)
[![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)](https://mypy-lang.org/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Features](#-features) ·
[Architecture](#-architecture) ·
[Quick start](#-quick-start) ·
[Usage](#-usage) ·
[API](#-api-reference) ·
[Docs](docs/)

</div>

---

Ask a question such as *"Compare NVIDIA and AMD on AI data-center growth, valuation and key
risks"*. The system then:

1. **plans** the research: which companies and tickers, what to search for, and which data it needs;
2. **researches** the web (Tavily) and your own documents (Pinecone RAG) **in parallel**;
3. **pulls market data** (Alpha Vantage) and computes indicators **deterministically**;
4. **writes a structured report** with an executive summary, per-company analysis, risks and
   outlook, **inline citations** (`[W1]`, `[K2]`, `[M1]`), and data tables that no LLM ever touches.

You can watch the agents work in real time through Server-Sent Events, or from the CLI:

```text
$ finance-agent research "Compare Acme and Initech on growth, valuation and risks" -o report.md

● supervisor   plan  comparison report; tickers=['ACME', 'INIT']; 2 research questions
● supervisor   route -> researcher  Gather qualitative context first.
● researcher   research  3 queries -> 7 web sources, 3 knowledge-base passages; tone mixed
● supervisor   route -> data_analyst  Only remaining required step: data_analyst.
● data_analyst fetch_market_data  2/2 tickers with market data: ACME 133.52, INIT 44.95
● supervisor   route -> synthesizer  All required evidence gathered; synthesising the report.
● synthesizer  write_report  'Acme vs Initech: growth leader against a value laggard' - 2 company analyses, 5 sources
● supervisor   route -> finish  Report complete.

✔ Report saved to report.md
```

> ℹ️ The output above comes from the offline demo harness, which uses fictional companies and
> synthetic data. See [`examples/sample_report.md`](examples/sample_report.md) for the full
> report it produced.

---

## 📑 Table of contents

- [Features](#-features)
- [Architecture](#-architecture)
  - [Agent workflow](#agent-workflow)
  - [RAG pipeline](#rag-pipeline)
- [Tech stack](#-tech-stack)
- [Project structure](#-project-structure)
- [Quick start](#-quick-start)
- [Usage](#-usage)
  - [REST API](#rest-api)
  - [Streaming (SSE)](#streaming-server-sent-events)
  - [Knowledge base](#knowledge-base)
  - [CLI](#cli)
  - [Python](#python)
- [Example report](#-example-report)
- [API reference](#-api-reference)
- [Configuration](#-configuration)
- [Testing & quality](#-testing--quality)
- [Docker & deployment](#-docker--deployment)
- [Design decisions](#-design-decisions)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License & disclaimer](#-license--disclaimer)

---

## ✨ Features

### 🤖 Multi-agent orchestration (LangGraph)

- **Supervisor pattern** with **conditional routing**. The supervisor plans the task (tickers,
  research questions, required evidence) and decides which agent runs next.
- **Guard-railed routing.** Deterministic guardrails compute the valid next steps, and the LLM
  chooses among them only when there is a real choice. Invalid choices are overridden and the
  override is logged in the trace.
- **Three specialists**, each with one job:
  - **Researcher**: web research and knowledge-base retrieval, run concurrently, producing
    structured, cited findings.
  - **Data analyst**: market data and technical/fundamental metrics, with **no LLM involved**.
  - **Synthesizer**: a cited narrative combined with tables rendered from data.
- **Bounded execution**: an iteration cap plus LangGraph's recursion limit.
- **Full execution trace** returned with every report and streamed live.

### 📚 RAG pipeline (Pinecone)

- **Loaders** for PDF (with **page tracking**), Markdown and text.
- **Section-aware chunking**: recursive splitting, with each chunk tagged by its governing heading
  (`Item 1A. Risk Factors`, Markdown headings, upper-case headings).
- **Contextual chunk enrichment**: the LLM writes a short context that situates each chunk in its
  document before embedding.
- **Contextual semantic retrieval**: ticker-aware query rewriting, metadata filtering
  (ticker, doc type), score thresholds, **MMR** diversity and optional **cross-encoder reranking**.
- **Idempotent ingestion**: content-hash ids, and old chunks are replaced on re-upload.
- Pinecone **serverless** index, created automatically. An **in-memory** store is available for
  local development.

### 🌐 Data integrations

- **Tavily** finance-topic web search with URL de-duplication and relevance ranking.
- **Alpha Vantage** daily prices, company overview and news sentiment, with a **TTL cache**,
  **request spacing** for free-tier limits, **retries with backoff** on transient errors, and
  typed errors for quota or unknown symbols.
- **Indicators computed in pure Python**: 1D/1W/1M/3M returns, SMA 20/50, Wilder RSI(14),
  annualised volatility, max drawdown and a trend label.

### 🚀 Production-ready service

- **FastAPI** with async endpoints, **Server-Sent Events** streaming, OpenAPI docs, multipart upload.
- **Graceful degradation**: missing keys disable features instead of crashing the service.
  `/health/ready` reports what is available, and reports list what evidence was missing.
- **Consistent error envelope** with stable codes, request ids and JSON logs.
- Optional **API-key auth**, CORS, and a **multi-stage non-root Docker image** with a health check.
- **Provider-agnostic**: OpenAI or Anthropic chat models, OpenAI or Pinecone embeddings, and
  native **JSON-schema structured outputs**.
- **Quality bar**: 231 offline tests (96% coverage), `mypy --strict`, ruff, and CI on Python 3.11–3.13.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Clients
        CLI["CLI<br/>finance-agent"]
        HTTP["HTTP clients<br/>REST · SSE"]
    end

    subgraph Service["FastAPI service"]
        API["Routers + middleware<br/>auth · request id · errors"]
        RS["ResearchService"]
        ING["IngestionPipeline"]
        MDS["MarketDataService"]
        STORE[("Report store")]
    end

    subgraph Graph["LangGraph workflow"]
        SUP{{"Supervisor"}}
        RES["Researcher"]
        DATA["Data analyst"]
        SYN["Synthesizer"]
    end

    subgraph Providers["External providers"]
        LLM["OpenAI / Anthropic"]
        TAV["Tavily"]
        PC[("Pinecone")]
        AV["Alpha Vantage"]
    end

    CLI --> RS
    HTTP --> API --> RS & ING & MDS
    RS --> SUP
    SUP <--> RES & DATA & SYN
    RES --> TAV
    RES --> PC
    DATA --> MDS --> AV
    SUP & RES & SYN --> LLM
    ING --> PC
    ING --> LLM
    SYN --> STORE
```

The codebase is layered (interface → services → agents → retrieval and integrations → domain),
with a single **composition root** (`container.py`) that wires concrete clients. Everything else
depends on small interfaces, so any provider can be swapped by configuration, and the whole
system can be tested offline with fakes. 📖 [docs/architecture.md](docs/architecture.md)

### Agent workflow

```mermaid
flowchart TD
    START((START)) --> SUP
    SUP{{"🧭 Supervisor<br/>plan · route"}}
    SUP -- "researcher" --> RES["🔎 Researcher<br/>Tavily ‖ Pinecone → findings"]
    SUP -- "data_analyst" --> DATA["📊 Data analyst<br/>Alpha Vantage → indicators"]
    SUP -- "synthesizer" --> SYN["📝 Synthesizer<br/>cited report"]
    SUP -- "finish" --> END((END))
    RES --> SUP
    DATA --> SUP
    SYN --> SUP
```

| Step | Agent | What happens | LLM? |
|---|---|---|---|
| 1 | **Supervisor** | Turns the request into a `ResearchPlan`: tickers, company names, report type, 2–4 search queries, required evidence | ✅ structured output |
| 2 | **Supervisor** | Computes the valid next steps (guardrails); if there is more than one, the LLM picks (`RoutingDecision`) | ✅ only on a real choice |
| 3 | **Researcher** | Runs Tavily searches and Pinecone retrieval concurrently, de-duplicates, numbers the evidence `W1…`/`K1…`, extracts `ResearchFindings` | ✅ structured output |
| 4 | **Data analyst** | Fetches prices, fundamentals and sentiment per ticker concurrently, then computes indicators | ❌ deterministic |
| 5 | **Synthesizer** | Writes a cited `ReportNarrative` and renders Markdown with data tables, keeping only the sources actually cited | ✅ structured output |
| 6 | **Supervisor** | Sees the report and routes to `END` | ❌ |

Every external dependency is optional, and failures become **warnings** rather than errors. With no
evidence at all, the Synthesizer **refuses to write from memory** and says so.
📖 [docs/agents.md](docs/agents.md)

### RAG pipeline

```mermaid
flowchart LR
    subgraph Ingestion
        A["PDF / MD / TXT"] --> B["Load + clean<br/>page offsets"] --> C["Section-aware<br/>chunking"] --> D["LLM contextual<br/>enrichment"] --> E["Embed<br/>header + context + chunk"] --> F[("Pinecone<br/>doc#0007")]
    end
    subgraph Retrieval
        Q["Question + tickers"] --> G["Contextualise<br/>+ embed"] --> H["Vector search<br/>filters · fetch_k"] --> I["Threshold"] --> J["Rerank or MMR"] --> K["Top-k passages<br/>with section & page"]
    end
    F -.-> H
```

📖 [docs/rag-pipeline.md](docs/rag-pipeline.md)

---

## 🧰 Tech stack

| Concern | Technology |
|---|---|
| Language | Python 3.11+ (fully typed, `mypy --strict`) |
| API | FastAPI, Uvicorn, native Server-Sent Events |
| Orchestration | LangGraph `StateGraph` (supervisor + conditional edges) |
| LLM | LangChain `ChatOpenAI` / `ChatAnthropic`, JSON-schema structured outputs |
| Vector DB | Pinecone serverless (vectors API, Inference embeddings and reranking) |
| Embeddings | OpenAI `text-embedding-3-small` or Pinecone `llama-text-embed-v2` |
| Web research | Tavily (`topic=finance`) |
| Market data | Alpha Vantage (`TIME_SERIES_DAILY`, `OVERVIEW`, `NEWS_SENTIMENT`) |
| Documents | pypdf, LangChain text splitters |
| Config | pydantic-settings (`.env` + environment) |
| Reports | Jinja2 Markdown templates |
| CLI | Typer + Rich |
| HTTP | httpx, tenacity (retries) |
| Quality | pytest, pytest-asyncio, respx, ruff, mypy, pre-commit, GitHub Actions |
| Packaging | hatchling, multi-stage Docker, docker compose |

---

## 📂 Project structure

```text
finance-research-agent/
├── src/finance_agent/
│   ├── agents/                  # 🤖 LangGraph workflow
│   │   ├── state.py             #    shared ResearchState (TypedDict + reducers)
│   │   ├── supervisor.py        #    planning, guardrails, conditional routing
│   │   ├── researcher.py        #    Tavily ‖ RAG → cited findings
│   │   ├── data_analyst.py      #    deterministic market data agent
│   │   ├── synthesizer.py       #    cited narrative + data-rendered report
│   │   ├── evidence.py          #    evidence formatting & citation ids
│   │   └── graph.py             #    StateGraph assembly (conditional edges)
│   ├── rag/                     # 📚 retrieval-augmented generation
│   │   ├── loaders.py           #    PDF/MD/TXT with page tracking
│   │   ├── chunking.py          #    section-aware recursive chunking
│   │   ├── contextualizer.py    #    LLM contextual chunk enrichment
│   │   ├── embeddings.py        #    Pinecone Inference embeddings
│   │   ├── vector_store.py      #    Pinecone + in-memory stores
│   │   ├── retriever.py         #    filters, threshold, MMR, reranking
│   │   ├── reranker.py          #    cross-encoder reranking
│   │   ├── ranking.py           #    cosine similarity, MMR
│   │   └── ingestion.py         #    load → chunk → enrich → embed → upsert
│   ├── integrations/            # 🌐 external data providers
│   │   ├── tavily.py            #    typed web search client
│   │   ├── alpha_vantage.py     #    market data client (cache, retries, quota errors)
│   │   └── cache.py             #    TTL cache + request spacer
│   ├── analytics/indicators.py  # 📐 pure indicator maths (RSI, volatility, drawdown…)
│   ├── reporting/               # 📝 Jinja2 Markdown renderer + number formatting
│   ├── services/                # 🧩 research runner, market snapshots, report store
│   ├── api/                     # 🚀 FastAPI app, routes, middleware, errors, auth
│   ├── schemas/                 # 🧾 Pydantic models (domain + API)
│   ├── llm/                     # 🔌 model factory + typed structured-output helper
│   ├── container.py             # 🏗  composition root (dependency injection)
│   ├── config.py                # ⚙️  grouped settings (pydantic-settings)
│   ├── prompts.py               # 💬 all prompt templates in one place
│   ├── exceptions.py            # ❗ typed errors with HTTP status + code
│   ├── logging_config.py        # 📜 text/JSON logs with request ids
│   ├── cli.py                   # ⌨️  finance-agent CLI
│   └── main.py                  #    ASGI entry point
├── tests/
│   ├── unit/                    # indicators, clients, RAG, agents, config…
│   ├── integration/             # graph, HTTP API, CLI, LLM provider contracts
│   ├── fakes.py                 # deterministic doubles (LLM, embeddings, search, market)
│   └── stub_llm_server.py       # local OpenAI/Anthropic-compatible stub
├── docs/                        # architecture, agents, RAG, API, config, deployment, testing
├── examples/                    # sample report, SSE client, .http request collection
├── data/sample_documents/       # fictional sample document for trying the RAG pipeline
├── scripts/                     # sample-report generator
├── .github/                     # CI workflow, Dependabot, issue/PR templates
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml · .env.example
└── README.md · CONTRIBUTING.md · CHANGELOG.md · SECURITY.md · LICENSE
```

---

## ⚡ Quick start

### 1. Prerequisites

- Python **3.11+**
- API keys. Only the LLM key is strictly required; every other integration is optional.

| Service | Used for | Get a key |
|---|---|---|
| OpenAI *(or Anthropic)* | Planning, analysis, writing, contextual chunks, embeddings | [platform.openai.com](https://platform.openai.com/api-keys) · [console.anthropic.com](https://console.anthropic.com/) |
| Pinecone | Knowledge-base vector index | [app.pinecone.io](https://app.pinecone.io/) |
| Tavily | Web research | [app.tavily.com](https://app.tavily.com/) |
| Alpha Vantage | Prices & fundamentals | [alphavantage.co](https://www.alphavantage.co/support/#api-key) |

### 2. Install

```bash
git clone https://github.com/your-username/finance-research-agent.git
cd finance-research-agent

make install                 # creates .venv, installs the package + dev tools, creates .env
source .venv/bin/activate
```

<details>
<summary>Without <code>make</code></summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,anthropic]"
cp .env.example .env
```
</details>

### 3. Configure

Edit `.env` and add your keys:

```dotenv
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pcsk_...
TAVILY_API_KEY=tvly-...
ALPHA_VANTAGE_API_KEY=...
```

Then check what is enabled:

```bash
finance-agent doctor
```

> 💡 No Pinecone account yet? Set `RAG_VECTOR_STORE=memory` to try the knowledge base in memory.

### 4. Run

```bash
make run                     # or: finance-agent serve --reload
```

Open **<http://localhost:8000/docs>** for the interactive API, then run your first report:

```bash
curl -s -X POST localhost:8000/api/v1/research \
  -H 'Content-Type: application/json' \
  -d '{"query": "Compare Microsoft and Alphabet on cloud growth, margins and valuation"}' \
  | python -m json.tool
```

---

## 🛠 Usage

### REST API

```bash
# Run research and wait for the full report
curl -X POST localhost:8000/api/v1/research \
  -H 'Content-Type: application/json' \
  -d '{
        "query": "Compare NVIDIA and AMD on AI data-center growth, valuation and key risks",
        "tickers": ["NVDA", "AMD"]
      }'

# Fetch it later as Markdown
curl "localhost:8000/api/v1/reports/<report_id>/markdown?download=true" -OJ

# Market snapshot for one ticker
curl "localhost:8000/api/v1/market/MSFT?include_news=true"
```

The response contains the `report` (structured fields plus `markdown`), the agent `trace`, any
`warnings`, and the timing.

### Streaming (Server-Sent Events)

```bash
curl -N -X POST localhost:8000/api/v1/research/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "What are the biggest risks for Tesla over the next year?"}'
```

```text
event: started       data: {"report_id": "rpt_...", "query": "..."}
event: agent_step    data: {"agent": "supervisor", "action": "plan", "detail": "...", "duration_ms": 2310}
event: agent_step    data: {"agent": "researcher", "action": "research", "detail": "4 queries -> 11 web sources, ..."}
...
event: report        data: { full report JSON }
event: completed     data: {"report_id": "rpt_...", "duration_ms": 41873, "warnings": []}
```

A ready-to-use Python client lives in [`examples/stream_client.py`](examples/stream_client.py).

### Knowledge base

Index filings, transcripts and notes, and the Researcher will cite them as `[K1]`, `[K2]`, and so on,
with section and page:

```bash
# Upload a 10-K (PDF) for Apple
curl -X POST localhost:8000/api/v1/documents/upload \
  -F "file=@aapl-10k-2026.pdf" -F "ticker=AAPL" -F "doc_type=annual_report"

# Semantic search (the same retrieval the Researcher uses)
curl -X POST localhost:8000/api/v1/documents/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "supply chain concentration risk", "tickers": ["AAPL"], "top_k": 5}'

# Delete a document and all its chunks
curl -X DELETE localhost:8000/api/v1/documents/<document_id>
```

> 💡 Annual and quarterly filings for US companies are freely available on
> [SEC EDGAR](https://www.sec.gov/edgar/search/). A fictional sample note is included in
> `data/sample_documents/` (`make ingest-sample`).

### CLI

```bash
finance-agent --help

finance-agent doctor                                        # config + integration status
finance-agent research "Compare Visa and Mastercard" -o reports/v-ma.md
finance-agent research "Apple outlook" -t AAPL --no-web     # skip web research
finance-agent ingest ./filings --ticker AAPL --doc-type annual_report
finance-agent search "share repurchase programme" -t AAPL -k 3
finance-agent market NVDA --news
finance-agent serve --port 8000
```

### Python

```python
import asyncio

from finance_agent.config import get_settings
from finance_agent.container import AppContainer
from finance_agent.schemas import ResearchRequest


async def main() -> None:
    container = AppContainer.from_settings(get_settings())
    try:
        response = await container.require_research().run(
            ResearchRequest(query="Compare Costco and Walmart on margins and growth")
        )
        print(response.report.markdown)
        for step in response.trace:
            print(step.agent, step.action, step.detail)
    finally:
        await container.aclose()


asyncio.run(main())
```

---

## 📄 Example report

An excerpt from [`examples/sample_report.md`](examples/sample_report.md), produced by the real
workflow and renderer **using synthetic test data and fictional companies**:

> ## Market Snapshot
>
> | Ticker | Last Close | As of | 1D | 1W | 1M | 3M | Volatility (ann.) | Max Drawdown | RSI (14) | Trend |
> |:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|
> | **ACME** | $133.52 | 2026-12-09 | +0.7% | +2.8% | +4.4% | +18.9% | 5.6% | -1.0% | 89.5 | uptrend |
> | **INIT** | $44.95 | 2026-12-09 | +0.3% | +0.8% | -4.0% | -7.6% | 5.6% | -12.1% | 31.8 | downtrend |
>
> ## Key Risks
>
> - Supply-chain concentration at the controller supplier [K3]
>
> ## Sources
>
> - **[W1]** [Analysis: Acme Corporation latest earnings and guidance](https://news.example.com/acme-corporation-latest-earnings-and-gui) — 2026-12-01
> - **[W2]** [Analysis: Initech Inc. competitive position and risks](https://news.example.com/initech-inc-competitive-position-and-ris) — 2026-12-01
> - **[K1]** Acme FY2026 research note - Liquidity and Capital Resources *(internal knowledge base)*
> - **[K3]** Acme FY2026 research note - Risk Factors *(internal knowledge base)*
> - **[M1]** Alpha Vantage market data (daily prices, company overview) for ACME, INIT — <https://www.alphavantage.co/>

Every report contains: title · question · executive summary · key takeaways · market snapshot
table · valuation & fundamentals table · optional news-sentiment table · per-company analysis
(strengths and concerns) · market context · key risks · outlook · data notes · sources ·
disclaimer.

Regenerate the sample offline with `make sample-report`.

---

## 📡 API reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/research` | Run the multi-agent workflow and return the report |
| `POST` | `/api/v1/research/stream` | Same, streaming agent steps as Server-Sent Events |
| `GET` | `/api/v1/reports` | List recent reports |
| `GET` | `/api/v1/reports/{id}` | Report as JSON |
| `GET` | `/api/v1/reports/{id}/markdown` | Report as Markdown (`?download=true`) |
| `POST` | `/api/v1/documents/upload` | Upload & index PDF / Markdown / text |
| `POST` | `/api/v1/documents` | Index raw text |
| `POST` | `/api/v1/documents/search` | Contextual semantic search |
| `GET` | `/api/v1/documents/stats` | Index statistics |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete a document and its chunks |
| `GET` | `/api/v1/market/{ticker}` | Market snapshot (prices, indicators, fundamentals, sentiment) |
| `GET` | `/health` · `/health/ready` | Liveness · readiness (which capabilities are enabled) |

All errors share one envelope:

```json
{"error": {"code": "symbol_not_found", "message": "No market data found for 'XYZ'", "details": {}}, "request_id": "6f1c0d2e"}
```

📖 Full reference with request and response schemas: [docs/api-reference.md](docs/api-reference.md) ·
Example requests: [`examples/requests.http`](examples/requests.http)

---

## 🔧 Configuration

All settings are environment variables (or `.env`), grouped by prefix. The most important ones:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `openai` / `gpt-6.1-terra` | Chat model (`anthropic` → `claude-sonnet-5-5`) |
| `EMBEDDING_PROVIDER` | `openai` | `openai` (1536-d) or `pinecone` (1024-d) |
| `RAG_VECTOR_STORE` | `pinecone` | `pinecone` or `memory` |
| `RAG_CONTEXTUALIZE_CHUNKS` | `true` | LLM contextual enrichment during ingestion |
| `RAG_RERANK_ENABLED` | `false` | Cross-encoder reranking via Pinecone |
| `TAVILY_TOPIC` | `finance` | Tavily search topic |
| `ALPHA_VANTAGE_CACHE_TTL_SECONDS` | `900` | Market-data cache |
| `AGENT_ROUTING_STRATEGY` | `llm` | `llm` or `deterministic` routing |
| `AGENT_MAX_ITERATIONS` | `8` | Supervisor turns before synthesis is forced |
| `APP_API_KEY` | – | Protect `/api/v1` with `X-API-Key` |
| `APP_LOG_FORMAT` | `text` | `json` for log aggregators |

📖 Every variable is documented in [`.env.example`](.env.example) and
[docs/configuration.md](docs/configuration.md).

---

## 🧪 Testing & quality

```bash
make test        # 231 tests, offline, about 10 seconds, no API keys needed
make coverage    # 96% line + branch coverage
make typecheck   # mypy --strict
make lint        # ruff check + format check
make check       # all of the above (what CI runs)
```

| Level | What is tested |
|---|---|
| **Unit** | Indicators, cache and rate limiting, Alpha Vantage parsing, retries and quota errors (`respx`), Tavily mapping, loaders (including a generated multi-page PDF), chunking and headings, both vector stores, MMR, retriever, ingestion idempotency, supervisor guardrails and fallbacks, each agent's degraded paths, config, rendering |
| **Integration** | The compiled LangGraph end to end (routing order, toggles, iteration limit, streaming), every HTTP endpoint (SSE, uploads, auth, error envelope), every CLI command |
| **Provider contracts** | The **real** `ChatOpenAI` / `ChatAnthropic` clients run the whole workflow against a local OpenAI/Anthropic-compatible stub server, checking JSON-schema structured-output requests and response parsing with no warnings |

Test doubles such as the scripted LLM, keyword-hashing embeddings, and synthetic market data
live in [`tests/fakes.py`](tests/fakes.py). 📖 [docs/testing.md](docs/testing.md)

---

## 🐳 Docker & deployment

```bash
cp .env.example .env          # add your keys
docker compose up --build -d  # http://localhost:8000/docs
```

The image is multi-stage, runs as a non-root user, logs in JSON, and has a health check on
`/health`. The production checklist covers auth, CORS, timeouts, Pinecone index provisioning,
quotas and scaling, and explains how to plug in a persistent report store.
📖 [docs/deployment.md](docs/deployment.md)

---

## 🧠 Design decisions

| Decision | Why |
|---|---|
| **Supervisor + conditional edges** rather than a fixed chain | The plan decides which evidence is needed: no market data for a macro question, no web search if it is disabled. The LLM decides order only among valid steps. |
| **Deterministic Data agent** | Financial numbers must be exact. Prices and indicators are computed in Python and rendered by a template, and the LLM only interprets them. |
| **Citations by stable id** (`W`, `K`, `M`) | Every claim can be traced to a source, and the source list is cross-checked against the citations actually used. |
| **Contextual chunk enrichment** | Chunks from long filings often lack the company or period. Adding situating context before embedding improves recall for real queries. |
| **MMR or reranking** | Filings repeat themselves, and diversity or cross-encoder reranking keeps the context window useful. |
| **Graceful degradation** | Missing keys or provider outages degrade the report, with explicit warnings, instead of failing the request. |
| **Refuse to answer from memory** | With no evidence, the Synthesizer returns an "insufficient evidence" report rather than plausible-sounding guesses. |
| **Composition root + interfaces** | Provider swaps are config changes, and the whole system is testable offline. |

📖 [docs/architecture.md](docs/architecture.md#key-design-decisions)

---

## 🩺 Troubleshooting

<details>
<summary><b><code>503 service_unavailable</code>: "Research is unavailable"</b></summary>

No LLM is configured. Set `OPENAI_API_KEY` (or `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`
and install the extra: `pip install -e ".[anthropic]"`). Check with `finance-agent doctor` or
`GET /health/ready`.
</details>

<details>
<summary><b>Reports say "Market data unavailable … rate limit"</b></summary>

The free Alpha Vantage tier allows about 25 requests per day. Each ticker uses 2 requests, or 3
with news sentiment. Responses are cached for `ALPHA_VANTAGE_CACHE_TTL_SECONDS`. Use a premium
key for heavier use.
</details>

<details>
<summary><b>Pinecone error about vector dimension</b></summary>

The index dimension must match the embedding model (1536 for `text-embedding-3-small`, 1024 for
`llama-text-embed-v2`). After switching models, set a new `PINECONE_INDEX_NAME`.
</details>

<details>
<summary><b>"No extractable text found" when uploading a PDF</b></summary>

The PDF is scanned (image only). Run OCR first, for example `ocrmypdf input.pdf output.pdf`.
</details>

<details>
<summary><b>Knowledge-base passages never show up in reports</b></summary>

Lower `RAG_MIN_SCORE`, make sure documents were ingested with the right `ticker`, and test
retrieval directly with `finance-agent search "..." -t TICKER`.
</details>

<details>
<summary><b>Requests time out behind a proxy or load balancer</b></summary>

A research run takes tens of seconds. Raise the idle timeout (120 s or more) or use
`/api/v1/research/stream`, which keeps the connection active with keep-alive pings.
</details>

---

## 🗺 Roadmap

- [ ] Persistent report store (Postgres / Redis) and background jobs with status polling
- [ ] Hybrid search (sparse + dense) for exact terms such as tickers and figures
- [ ] SEC EDGAR loader for automatic 10-K / 10-Q ingestion
- [ ] Additional agents: earnings-call analyst, peer-comparison agent
- [ ] Charts in reports (price history, valuation comparison)
- [ ] Evaluation harness (faithfulness, citation accuracy) with LangSmith datasets
- [ ] Web front end

---

## 🤝 Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, conventions and
the PR checklist. Please report security issues privately as described in [SECURITY.md](SECURITY.md).

---

## 📜 License & disclaimer

Released under the [MIT License](LICENSE).

> ⚠️ **Not financial advice.** This project generates reports automatically from web sources,
> indexed documents and third-party market data, which may be delayed, incomplete or wrong.
> The reports are for informational and educational purposes only. Always verify the information
> and consult a qualified professional before making investment decisions.

<div align="center">

Built with [LangGraph](https://github.com/langchain-ai/langgraph) ·
[FastAPI](https://fastapi.tiangolo.com/) · [Pinecone](https://www.pinecone.io/) ·
[Tavily](https://tavily.com/) · [Alpha Vantage](https://www.alphavantage.co/)

</div>
