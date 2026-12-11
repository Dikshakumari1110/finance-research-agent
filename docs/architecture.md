# Architecture

This document explains how the system is put together and why. For the agent
logic in detail see [agents.md](agents.md); for retrieval see
[rag-pipeline.md](rag-pipeline.md).

## System overview

```mermaid
flowchart LR
    subgraph Clients
        CLI["CLI<br/>finance-agent"]
        HTTP["HTTP clients<br/>REST / SSE"]
    end

    subgraph API["FastAPI service"]
        MW["Middleware<br/>request id · CORS · API key"]
        R["Routers<br/>research · reports · documents · market · health"]
    end

    subgraph Core["Application core"]
        RS["ResearchService"]
        G["LangGraph workflow<br/>supervisor + 3 agents"]
        ING["IngestionPipeline"]
        RET["KnowledgeRetriever"]
        MDS["MarketDataService"]
        STORE["ReportStore"]
    end

    subgraph External["External providers"]
        LLM["LLM<br/>OpenAI / Anthropic"]
        PC[("Pinecone<br/>vector index")]
        TV["Tavily<br/>web search"]
        AV["Alpha Vantage<br/>market data"]
    end

    CLI --> RS
    CLI --> ING
    HTTP --> MW --> R
    R --> RS & ING & RET & MDS & STORE
    RS --> G --> STORE
    G --> LLM
    G --> TV
    G --> RET --> PC
    G --> MDS --> AV
    ING --> LLM
    ING --> PC
```

## Layers

The code is organised in layers. Each layer depends only on the layers below it.

| Layer | Package | Responsibility |
|---|---|---|
| Interface | `api/`, `cli.py` | HTTP and command-line entry points. No business logic. |
| Composition root | `container.py` | Builds concrete clients from settings and wires everything together. |
| Services | `services/` | Use cases: run research, stream events, build market snapshots, store reports. |
| Agents | `agents/` | LangGraph state, supervisor, Researcher, Data analyst, Synthesizer. |
| Retrieval | `rag/` | Loading, chunking, enrichment, embeddings, vector stores, retrieval. |
| Integrations | `integrations/` | Typed clients for Tavily and Alpha Vantage, caching, rate limiting. |
| Domain | `schemas/`, `analytics/`, `reporting/` | Pydantic models, pure indicator maths, Markdown rendering. |
| Cross-cutting | `config.py`, `exceptions.py`, `logging_config.py`, `llm/`, `prompts.py` | Settings, errors, logging, model factory, prompts. |

## Key design decisions

### 1. Dependency injection through a single composition root

`AppContainer` is the only place that knows about concrete classes such as
`ChatOpenAI`, `PineconeVectorStore` and `AlphaVantageClient`. Everything else
receives its collaborators through constructors and depends on small
interfaces (`WebSearchClient`, `MarketDataProvider`, `VectorStore`, LangChain's
`BaseChatModel` and `Embeddings`).

There are two benefits:

* **Testability.** `AppContainer.assemble(...)` accepts fakes, so the entire
  system, including HTTP routes and the LangGraph workflow, is tested offline.
* **Swappability.** Changing the LLM provider, the embedding model or the
  vector store is a configuration change.

### 2. Graceful degradation instead of hard failures

Missing credentials never stop the service from starting. Each capability is
enabled only when its integration is configured, and `GET /health/ready`
reports exactly what is available. At run time, a failing provider (a Tavily
quota error, say, or an unknown ticker at Alpha Vantage) becomes a **warning**
in the response, not a 500 error. The report states what evidence was missing.

### 3. Numbers never pass through the LLM

The Data agent is deterministic. Prices come from Alpha Vantage, and
indicators (returns, RSI, volatility, drawdown, moving averages) are computed
in plain Python in `analytics/indicators.py`. Report tables are rendered
straight from that data by a Jinja2 template. The LLM writes only the
narrative, and its prompt tells it to quote figures exactly as given. This
removes the most damaging class of hallucination in financial reports:
invented numbers.

### 4. Citations are first-class

Every piece of evidence gets a stable id (`W1…` web, `K1…` knowledge base,
`M1` market data). The prompts require inline citations. The Synthesizer
cross-checks the citations in the narrative against the evidence, so the
report's source list contains only ids that exist.

### 5. Bounded, guard-railed agent loop

The supervisor may use an LLM to choose the next step, but only from a set of
valid options computed deterministically from the state. An iteration cap and
LangGraph's recursion limit bound the loop. See [agents.md](agents.md#routing).

### 6. Async end to end

FastAPI routes, the LangGraph nodes, the Tavily client and the Alpha Vantage
client are all `async`. Independent work runs concurrently with
`asyncio.gather`: web search and knowledge-base retrieval, several search
queries, and several tickers. Pinecone's synchronous SDK runs in worker
threads (`asyncio.to_thread`) so it never blocks the event loop.

## Request lifecycle: `POST /api/v1/research`

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI
    participant S as ResearchService
    participant G as LangGraph
    participant Sup as Supervisor
    participant R as Researcher
    participant D as Data analyst
    participant Y as Synthesizer

    C->>A: POST /api/v1/research {query}
    A->>S: run(request)
    S->>G: ainvoke(initial_state)
    G->>Sup: plan (LLM -> ResearchPlan)
    Sup-->>G: next_agent = researcher
    G->>R: Tavily search ‖ Pinecone retrieval -> LLM findings
    R-->>G: web_results, kb_results, research
    G->>Sup: route
    Sup-->>G: next_agent = data_analyst
    G->>D: Alpha Vantage -> indicators
    D-->>G: market_data
    G->>Sup: route
    Sup-->>G: next_agent = synthesizer
    G->>Y: LLM narrative + data tables -> Markdown
    Y-->>G: report
    G->>Sup: route
    Sup-->>G: finish
    G-->>S: final state
    S->>S: store report
    S-->>A: ResearchResponse
    A-->>C: 200 {report, trace, warnings}
```

## Error model

All intentional errors derive from `FinanceAgentError`, which carries an HTTP
status and a stable `code`. A single exception handler turns them into the
same envelope everywhere:

```json
{
  "error": { "code": "symbol_not_found", "message": "No market data found for 'XYZ'", "details": {"symbol": "XYZ"} },
  "request_id": "6f1c0d2e9a8b4c7d"
}
```

| Exception | HTTP | Code |
|---|---|---|
| `ValidationFailedError` | 422 | `validation_failed` |
| `DocumentProcessingError` | 422 | `document_processing_error` |
| `NotFoundError` / `SymbolNotFoundError` | 404 | `not_found` / `symbol_not_found` |
| `RateLimitError` | 429 | `rate_limited` |
| `ExternalServiceError` | 502 | `external_service_error` |
| `LLMResponseError` | 502 | `llm_response_error` |
| `ConfigurationError` / `ServiceUnavailableError` | 503 | `configuration_error` / `service_unavailable` |

## Observability

* **Request ids.** Each request gets an id (or reuses an incoming
  `X-Request-ID`), which appears in every log line and in the
  `X-Request-ID` response header.
* **Structured logs.** Set `APP_LOG_FORMAT=json` for one JSON object per line.
* **Execution trace.** Every response contains the agent trace (agent, action,
  detail, duration), and the streaming endpoint emits each step live.
* **LangSmith.** Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to trace
  every LLM call and graph step. Runs are tagged with the report id.
