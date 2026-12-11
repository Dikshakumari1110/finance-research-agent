# Configuration

All settings come from environment variables or a `.env` file in the working
directory, loaded by pydantic-settings. They are grouped by prefix. Run
`finance-agent doctor` to see the effective configuration.

```bash
cp .env.example .env
```

## Minimum setups

| Goal | Required variables |
|---|---|
| Research with web + market data | `OPENAI_API_KEY`, `TAVILY_API_KEY`, `ALPHA_VANTAGE_API_KEY` |
| + persistent knowledge base | `PINECONE_API_KEY` |
| Try the knowledge base without Pinecone | `RAG_VECTOR_STORE=memory` (not persistent) |
| Use Claude instead of OpenAI | `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`, `pip install ".[anthropic]"`. For embeddings without OpenAI, also `EMBEDDING_PROVIDER=pinecone` + `PINECONE_API_KEY` |

## Application — `APP_*`

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development`, `test`, `production` |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8000` | Bind address for `finance-agent serve` |
| `APP_LOG_LEVEL` | `INFO` | Standard logging level |
| `APP_LOG_FORMAT` | `text` | `text` or `json` (one JSON object per line) |
| `APP_API_KEY` | – | If set, `/api/v1/*` requires `X-API-Key` |
| `APP_CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `APP_REPORT_STORE_MAX_ITEMS` | `200` | Reports kept in memory (LRU) |

## LLM — `LLM_*`

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `LLM_MODEL` | provider default | `gpt-6.1-terra` (OpenAI) / `claude-sonnet-5-5` (Anthropic) |
| `LLM_TEMPERATURE` | unset | Leave unset for reasoning models that only accept the default |
| `LLM_MAX_TOKENS` | `8192` | Output token budget per call |
| `LLM_TIMEOUT_SECONDS` | `120` | Per-request timeout |
| `LLM_MAX_RETRIES` | `3` | SDK-level retries |
| `LLM_BASE_URL` | – | Custom endpoint (OpenAI-compatible gateway, proxy) |
| `OPENAI_API_KEY` | – | Also used for OpenAI embeddings |
| `ANTHROPIC_API_KEY` | – | Requires the `anthropic` extra |

Structured outputs use each provider's native JSON-schema mode (OpenAI
`response_format`, Anthropic `output_config`).

## Embeddings — `EMBEDDING_*`

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `openai` | `openai` or `pinecone` (Pinecone Inference) |
| `EMBEDDING_MODEL` | provider default | `text-embedding-3-small` / `llama-text-embed-v2` |
| `EMBEDDING_DIMENSIONS` | provider default | 1536 / 1024. **Must match the Pinecone index.** |
| `EMBEDDING_BATCH_SIZE` | `64` | Texts per embedding request |

## Pinecone — `PINECONE_*`

| Variable | Default | Description |
|---|---|---|
| `PINECONE_API_KEY` | – | |
| `PINECONE_INDEX_NAME` | `finance-research` | Created on first use if missing |
| `PINECONE_NAMESPACE` | `default` | Isolate tenants or environments |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Serverless location |
| `PINECONE_METRIC` | `cosine` | `cosine`, `dotproduct`, `euclidean` |
| `PINECONE_AUTO_CREATE_INDEX` | `true` | Set `false` to require a pre-created index |

## RAG — `RAG_*`

| Variable | Default | Description |
|---|---|---|
| `RAG_VECTOR_STORE` | `pinecone` | `pinecone` or `memory` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1200` / `200` | Characters. Overlap must be smaller than the chunk size. |
| `RAG_CONTEXTUALIZE_CHUNKS` | `true` | LLM-generated situating context per chunk |
| `RAG_CONTEXTUALIZE_CONCURRENCY` | `4` | Parallel enrichment calls |
| `RAG_TOP_K` | `6` | Passages returned per query |
| `RAG_FETCH_K` | `24` | Candidates before MMR or reranking |
| `RAG_MIN_SCORE` | `0.25` | Similarity threshold |
| `RAG_MMR_LAMBDA` | `0.7` | 1.0 = relevance only, lower = more diversity |
| `RAG_RERANK_ENABLED` | `false` | Cross-encoder reranking via Pinecone Inference |
| `RAG_RERANK_MODEL` | `bge-reranker-v2-m3` | |
| `RAG_MAX_UPLOAD_MB` | `25` | Upload size limit |

## Tavily — `TAVILY_*`

| Variable | Default | Description |
|---|---|---|
| `TAVILY_API_KEY` | – | |
| `TAVILY_SEARCH_DEPTH` | `advanced` | `basic`, `advanced`, `fast`, `ultra-fast` |
| `TAVILY_TOPIC` | `finance` | `general`, `news`, `finance` |
| `TAVILY_MAX_RESULTS` | `5` | Results per query |
| `TAVILY_MAX_QUERIES` | `4` | Queries per research run |
| `TAVILY_TIMEOUT_SECONDS` | `30` | |

## Alpha Vantage — `ALPHA_VANTAGE_*`

| Variable | Default | Description |
|---|---|---|
| `ALPHA_VANTAGE_API_KEY` | – | |
| `ALPHA_VANTAGE_MIN_REQUEST_INTERVAL_SECONDS` | `1.2` | Spacing between calls (the free tier throttles bursts) |
| `ALPHA_VANTAGE_CACHE_TTL_SECONDS` | `900` | Response cache; `0` disables it |
| `ALPHA_VANTAGE_INCLUDE_NEWS_SENTIMENT` | `false` | Adds one request per ticker |
| `ALPHA_VANTAGE_TIMEOUT_SECONDS` | `20` | |
| `ALPHA_VANTAGE_MAX_RETRIES` | `3` | Network and 5xx errors only |

> **Free-tier budget.** A free Alpha Vantage key allows about 25 requests per
> day. Each ticker costs 2 requests (prices + overview), or 3 with news
> sentiment, so a two-company comparison uses 4–6 requests. Caching avoids
> repeat calls within the TTL.

## Agents — `AGENT_*`

| Variable | Default | Description |
|---|---|---|
| `AGENT_ROUTING_STRATEGY` | `llm` | `llm` (LLM chooses among valid steps) or `deterministic` |
| `AGENT_MAX_ITERATIONS` | `8` | Supervisor turns before synthesis is forced |
| `AGENT_MAX_TICKERS` | `5` | Upper bound on tickers per request |
| `AGENT_RECURSION_LIMIT` | `40` | LangGraph's hard step limit |

## LangSmith (optional)

LangChain and LangGraph read these directly:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=finance-research-agent
```
