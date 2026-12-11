# Testing

The suite runs **entirely offline**. It needs no API keys and makes no
network calls, and it finishes in a few seconds.

```bash
make test        # pytest
make coverage    # with coverage report (htmlcov/index.html)
make check       # ruff + mypy --strict + pytest (what CI runs)
```

## Strategy

| Layer | Approach | Location |
|---|---|---|
| Pure logic (indicators, ranking, chunking, formatting, routing guardrails) | Plain unit tests, parametrised edge cases | `tests/unit/` |
| HTTP clients (Alpha Vantage, Tavily) | Real client code against a mocked HTTP layer (`respx`), including retries, caching and error payloads | `tests/unit/test_alpha_vantage.py`, `test_tavily.py` |
| Pinecone | A fake SDK object that checks index creation, batching, prefix listing and deletion | `tests/unit/test_vector_store.py` |
| Agents | Each node in isolation with scripted LLM output, including every degraded path | `tests/unit/test_supervisor.py`, `test_agents.py` |
| Workflow | The compiled LangGraph run end to end with fakes: routing order, toggles, iteration limit, streaming | `tests/integration/test_graph.py` |
| API | FastAPI `TestClient`: every endpoint, SSE, uploads, error envelope, API-key auth | `tests/integration/test_api.py` |
| CLI | Typer `CliRunner` with an injected container | `tests/integration/test_cli.py` |
| **LLM provider contracts** | The **real** `ChatOpenAI` and `ChatAnthropic` clients against a local stub HTTP server, through the whole workflow | `tests/integration/test_llm_providers.py` |

## Test doubles (`tests/fakes.py`)

* `ScriptedChatModel`: a real LangChain `BaseChatModel` whose
  `with_structured_output(schema)` returns a scripted instance, a callable or
  an exception for each schema. It records every call, so tests can assert,
  for example, that *no* LLM call was made when there was no evidence.
* `KeywordEmbeddings`: hashing-trick bag-of-words vectors. Texts that share
  words are close in vector space, so retrieval tests are meaningful.
* `FakeSearchClient`: deterministic web hits, including a hit shared across
  queries to exercise de-duplication. It can be configured to fail.
* `FakeMarketDataProvider`: synthetic, deterministic price series and
  fundamentals for two fictional tickers (`ACME`, `INIT`). It can simulate
  rate limits and partial failures.
* `make_pdf()`: builds a small valid multi-page PDF in memory, to test page
  tracking.

## Provider contract tests

Fakes cannot catch a change in how a provider SDK formats requests. The
contract tests run a small OpenAI- and Anthropic-compatible HTTP server
(`tests/stub_llm_server.py`) on localhost and point the real clients at it
with `LLM_BASE_URL`. They check that:

* the whole workflow completes through the real clients;
* structured output uses native JSON-schema mode (`response_format` for
  OpenAI, `output_config` for Anthropic, and no forced tool calling);
* no `UserWarning` is raised, since warnings are turned into errors.

## Isolation

An autouse fixture removes every `APP_*`, `LLM_*`, `PINECONE_*` (and similar)
variable from the environment and runs each test in a temporary directory.
Your real `.env` and keys can never leak into a test.

## Testing against live APIs

To try the real integrations, configure `.env` and use the CLI:

```bash
finance-agent doctor
finance-agent market MSFT
finance-agent ingest data/sample_documents --doc-type analyst_note
finance-agent search "supplier concentration risk"
finance-agent research "Compare Microsoft and Alphabet on cloud growth" -o reports/msft-googl.md
```
