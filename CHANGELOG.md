# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-11

### Added

- **Multi-agent workflow** on LangGraph: a supervisor with LLM planning and
  guard-railed conditional routing, coordinating Researcher, Data analyst and
  Synthesizer agents.
- **Researcher**: concurrent Tavily web research and knowledge-base retrieval,
  URL de-duplication, citation ids, structured findings.
- **Data analyst**: Alpha Vantage prices, fundamentals and optional news
  sentiment. Deterministic indicators (returns, SMA, RSI, volatility,
  drawdown, trend).
- **Synthesizer**: cited narrative and data-rendered Markdown tables. It
  refuses to write from memory when no evidence was gathered.
- **RAG pipeline**: PDF/Markdown/text loading with page tracking,
  section-aware chunking, LLM contextual chunk enrichment, idempotent Pinecone
  upserts, ticker/doc-type filtering, MMR diversity, optional cross-encoder
  reranking, and an in-memory store for local development.
- **FastAPI service**: blocking and Server-Sent-Events research endpoints,
  report retrieval (JSON / Markdown), document upload/search/delete, market
  snapshots, liveness/readiness probes, optional API-key auth, request ids,
  a consistent error envelope.
- **CLI** (`finance-agent`): `serve`, `research`, `ingest`, `search`,
  `market`, `doctor`.
- **Providers**: OpenAI or Anthropic chat models with native JSON-schema
  structured outputs. OpenAI or Pinecone Inference embeddings.
- **Quality**: offline tests (unit, integration, provider contracts),
  `mypy --strict`, ruff, GitHub Actions CI on Python 3.11–3.13, multi-stage
  Docker image.
