# RAG pipeline

The knowledge base lets the Researcher draw on documents the web cannot see:
annual and quarterly reports, earnings-call transcripts, internal research
notes. Source: `src/finance_agent/rag/`.

## Ingestion

```mermaid
flowchart LR
    F["File / text<br/>PDF · MD · TXT"] --> L["Load & clean<br/>page offsets"]
    L --> C["Chunk<br/>recursive splitter<br/>+ section headings"]
    C --> E["Contextual enrichment<br/>LLM: 1–2 situating sentences"]
    E --> V["Embed<br/>header + context + chunk"]
    V --> D["Delete old chunks<br/>for document_id"]
    D --> U[("Upsert to Pinecone<br/>id = doc#0007")]
```

### 1. Loading (`loaders.py`)

* **PDF** via `pypdf`, page by page. The character offset where each page
  starts is recorded, so each chunk can later be cited with its page number.
* **Markdown / text** with UTF-8 → UTF-8-BOM → Latin-1 decoding fallback.
* Cleaning: repairs words hyphenated across line breaks, collapses whitespace,
  strips NUL bytes. Scanned PDFs without a text layer are rejected with a
  clear message.

### 2. Chunking (`chunking.py`)

LangChain's `RecursiveCharacterTextSplitter` splits on paragraph → line →
sentence → clause → word boundaries, with overlap (`RAG_CHUNK_SIZE`,
`RAG_CHUNK_OVERLAP`). Each chunk then gets the **section heading that
governs it**. Three heading styles are detected:

* Markdown headings (`## Risk Factors`)
* SEC item headings (`Item 1A. Risk Factors`, `Item 7. Management's Discussion…`)
* Upper-case headings of two or more words (`LIQUIDITY AND CAPITAL RESOURCES`)

The heading used is the last one before the chunk's midpoint, so a chunk that
straddles a boundary goes to the section most of its text belongs to.

### 3. Contextual enrichment (`contextualizer.py`)

A chunk such as *"Segment revenue increased 14% year over year"* never names
the company, the segment or the period, so a query like *"Acme robotics
revenue growth 2026"* may miss it. Before embedding, the LLM reads the
document (head and tail if it is long) together with the chunk, and writes
one or two sentences that situate the chunk. This is the *contextual
retrieval* technique.

* Concurrency is bounded (`RAG_CONTEXTUALIZE_CONCURRENCY`).
* The step is best-effort: a failure leaves that chunk's context empty, and
  ingestion continues.
* Disable it with `RAG_CONTEXTUALIZE_CHUNKS=false` for faster, cheaper ingestion.

### 4. Embedding text

What gets embedded is **not** the raw chunk:

```text
Document: Acme FY2026 note | Company: ACME | Type: analyst note | Section: Risk Factors
Context: Describes Acme Corporation's dependence on a single controller supplier in FY2026.

The company depends on a single contract manufacturer for its robot controllers...
```

The metadata header and the generated context move the vector towards the
queries users actually ask. The original chunk text is stored separately in
metadata and is what the LLM and the user see.

### 5. Idempotent upsert

* `document_id` defaults to a hash of the content, so uploading the same file
  twice produces the same id.
* Vector ids are `{document_id}#{chunk_index:04d}`. Before writing, every
  vector with the document's prefix is deleted, so a revised document never
  leaves orphan chunks behind.
* Metadata stored per vector: `document_id`, `chunk_index`, `text`, `context`,
  `title`, `source`, `doc_type`, plus `ticker`, `section`, `page` and
  `published_date` when they are known.

### Pinecone index

The index is created lazily on first use when `PINECONE_AUTO_CREATE_INDEX=true`.
It is a serverless (managed) index declared with the SDK's schema API, whose
dense vector field uses the reserved `_values` name so the vectors API
(`upsert` / `query` / `list` / `delete`) applies:

```python
pc.indexes.create(
    name="finance-research",
    schema={"fields": {"_values": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}},
    deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
)
```

> The index dimension must match the embedding model:
> `text-embedding-3-small` = 1536, `llama-text-embed-v2` = 1024 by default.
> If you switch models, use a new index name.

## Retrieval

```mermaid
flowchart LR
    Q["Query"] --> QC["Contextualise<br/>prefix tickers"]
    QC --> QE["Embed"]
    QE --> S["Vector search<br/>fetch_k · metadata filter"]
    S -->|"no hits with<br/>ticker filter"| S2["Retry without<br/>ticker filter"]
    S --> T["Score threshold<br/>min_score"]
    S2 --> T
    T --> RR{"Reranking<br/>enabled?"}
    RR -- yes --> X["Cross-encoder rerank<br/>bge-reranker-v2-m3"]
    RR -- no --> M["MMR diversity<br/>λ = mmr_lambda"]
    X --> K["top_k passages"]
    M --> K
```

* **Query contextualisation.** Chunks carry a `Company:` header, so the query
  gets the same treatment (`Companies: NVDA, AMD\n<question>`). This aligns
  the query embedding with the document embeddings.
* **Metadata filtering.** Filters on `ticker` and `doc_type` use Pinecone's
  filter syntax (`{"ticker": {"$in": [...]}}`). If a ticker filter finds
  nothing, for example because documents were ingested without a ticker, the
  search is retried without it.
* **Over-fetch, then refine.** `RAG_FETCH_K` candidates are fetched,
  thresholded by `RAG_MIN_SCORE`, then refined:
  * **Reranking** (`RAG_RERANK_ENABLED=true`): a Pinecone-hosted
    cross-encoder reads the query and each passage together. It orders the
    final handful noticeably better than vector similarity. If the reranking
    call fails, the vector order is kept.
  * **MMR** (default): Maximal Marginal Relevance trades relevance against
    redundancy, so the context window does not fill with near-duplicates
    (for example, the same risk factor repeated in a 10-K and a 10-Q).
    `RAG_MMR_LAMBDA=1.0` disables it.
* **Multi-query merge.** The Researcher retrieves for every planned question
  concurrently and merges the results. The best score wins per chunk.

## Local development without Pinecone

`RAG_VECTOR_STORE=memory` swaps in `InMemoryVectorStore`, which does exact
cosine search with the same filter syntax. It is handy for local work and is
what the tests use. Data is lost on restart.

## Tuning cheat-sheet

| Symptom | Try |
|---|---|
| Relevant passages missing | Lower `RAG_MIN_SCORE`; raise `RAG_FETCH_K`; keep contextual enrichment on |
| Near-duplicate passages | Lower `RAG_MMR_LAMBDA` (e.g. 0.5) or enable reranking |
| Ingestion slow or expensive | `RAG_CONTEXTUALIZE_CHUNKS=false`, or raise `RAG_CONTEXTUALIZE_CONCURRENCY` |
| Chunks cut tables or lists | Raise `RAG_CHUNK_SIZE` (e.g. 1800) |
| Wrong company's passages | Pass `tickers` explicitly; ingest documents with `ticker` set |
