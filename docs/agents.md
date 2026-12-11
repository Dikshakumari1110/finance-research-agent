# Agents & orchestration

The workflow is a LangGraph `StateGraph` with a **hub-and-spoke supervisor**
topology. One supervisor node plans the work and routes it. Three worker
nodes each have a single responsibility, and every worker hands control back
to the supervisor.

```mermaid
flowchart TD
    START((START)) --> SUP
    SUP{{"Supervisor<br/>plan · route"}}
    SUP -- "next_agent = researcher" --> RES["Researcher<br/>Tavily + Pinecone RAG"]
    SUP -- "next_agent = data_analyst" --> DATA["Data analyst<br/>Alpha Vantage + indicators"]
    SUP -- "next_agent = synthesizer" --> SYN["Synthesizer<br/>cited report"]
    SUP -- "finish" --> END((END))
    RES --> SUP
    DATA --> SUP
    SYN --> SUP
```

Source: `src/finance_agent/agents/`.

## Shared state

`ResearchState` (`agents/state.py`) is a `TypedDict`. Each node returns a
*partial* update. Three keys use the `operator.add` reducer, so every node can
append to them without overwriting:

| Key | Written by | Purpose |
|---|---|---|
| `query`, `requested_tickers`, `include_*` | input | The user's request and toggles |
| `plan`, `tickers` | supervisor | Structured plan and resolved tickers |
| `next_agent`, `iteration` | supervisor | Routing decision and loop counter |
| `completed_agents` ➕ | workers | Which workers have run |
| `web_results`, `kb_results`, `research` | researcher | Evidence and findings |
| `market_data` | data analyst | `MarketSnapshot` per ticker |
| `report` | synthesizer | Final `FinancialReport` |
| `trace` ➕, `warnings` ➕ | every node | Execution trace and degradations |

## Supervisor

**First turn: planning.** The LLM turns the request into a `ResearchPlan`:
objective, tickers, company names, report type, 2–4 focused search queries,
and which evidence is needed (`needs_market_data`, `needs_web_research`,
`needs_knowledge_base`). The plan is then normalised. Explicitly requested
tickers take priority, invalid symbols the LLM produced are dropped, tickers
are capped at `AGENT_MAX_TICKERS`, and market data is switched off when no
ticker applies. If the LLM call fails, a heuristic plan is used: regex ticker
extraction with a stop-list of finance acronyms such as `CEO`, `EPS` and `GDP`.

### Routing

Routing has two layers:

1. **Guardrails** (`allowed_next_steps`, pure function). These compute the
   *valid* next steps from the state:
   * a report exists → `finish`;
   * `iteration ≥ AGENT_MAX_ITERATIONS` → `synthesizer` (forced wrap-up);
   * otherwise each required worker that has not run yet is valid. A worker
     counts as required when the plan and the request toggles call for it;
   * nothing pending → `synthesizer`.
2. **Policy.** When more than one step is valid, the next step is chosen by:
   * `AGENT_ROUTING_STRATEGY=llm`: the LLM chooses among the valid steps
     (`RoutingDecision` structured output, with a one-line rationale);
   * `AGENT_ROUTING_STRATEGY=deterministic`: a fixed priority order
     (data analyst → researcher → synthesizer).

   An LLM answer outside the valid set, or a failed LLM call, falls back to
   the priority order. The override is recorded in the trace.

The LLM is consulted **only when there is a genuine choice**, which keeps
latency and cost down. The graph's conditional edge reads
`state["next_agent"]`:

```python
workflow.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    {"researcher": "researcher", "data_analyst": "data_analyst",
     "synthesizer": "synthesizer", "finish": END},
)
```

## Researcher

1. Builds up to `TAVILY_MAX_QUERIES` queries: the plan's research questions
   first, then a per-company fallback. Duplicates are removed
   case-insensitively.
2. Runs **all web searches and the knowledge-base retrieval concurrently**.
3. De-duplicates web hits by URL (keeping the highest score) and numbers the
   evidence `W1…` and `K1…`.
4. Calls the LLM for `ResearchFindings`: a summary, key findings each with
   source ids, overall tone, catalysts, risks and information gaps.

Degraded paths:

| Situation | Behaviour |
|---|---|
| No Tavily key / vector store | Skipped, with a warning |
| One query fails (e.g. quota) | Other queries still count; warning |
| No evidence at all | No LLM call; findings list the information gap |
| LLM fails | Extractive findings from the top web results; warning |

## Data analyst

Deterministic, with no LLM call. For each ticker (concurrently),
`MarketDataService` fetches:

* `TIME_SERIES_DAILY` (compact, about 100 sessions) → `compute_price_metrics`:
  1D/1W/1M/3M returns, SMA 20/50, Wilder RSI(14), annualised volatility, max
  drawdown, period high/low, 20-day average volume, and a trend label;
* `OVERVIEW` → valuation, profitability, growth, beta, 52-week range;
* `NEWS_SENTIMENT` (optional) → relevance-weighted sentiment score and label.

Partial failures, such as fundamentals being unavailable, become snapshot
warnings. An unknown ticker becomes an agent warning and the run continues.

## Synthesizer

1. Collects sources: web, knowledge-base passages, and `M1` for market data.
2. **No evidence at all?** It writes an "insufficient evidence" report
   *without* calling the LLM, rather than letting the model answer from
   memory.
3. Otherwise it asks the LLM for a `ReportNarrative`: title, executive summary,
   takeaways, one analysis per ticker, market context, risks and outlook, all
   with inline citations.
4. Builds the `FinancialReport`. It keeps only the sources actually cited and
   renders Markdown with tables generated from `market_data`.
5. If the LLM fails, it produces a data-only report with a warning.

## Adding a new agent

1. Write a class with an `async def run(self, state) -> dict` method that
   returns a partial state update, including `completed_agents` and `trace`.
2. Add its name to `AgentName` and register it in `build_research_graph`, with
   an edge back to the supervisor and an entry in the conditional-edge map.
3. Teach `allowed_next_steps` when the new agent is required, and add it to
   `_PRIORITY`.
4. Add it to `RoutingDecision.next_agent`'s `Literal` so the LLM may choose it.
5. Add unit tests for the node and a graph test for the new path.
