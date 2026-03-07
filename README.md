# Sales Conversational AI Copilot

## Summary
Sales Conversational AI Copilot is a CLI-first RAG system for ingesting sales call transcripts, storing structured + vectorized data, and answering questions or generating summaries from that data.

The app supports:
- Transcript ingestion (`ingest <file_path>`)
- Call inventory listing (`list calls`)
- QA over ingested calls (`<question>`)
- Call and query-based summarization (`summarise <summary query>`)

It is intentionally modular and interview-friendly: plain Python, layered architecture, no LangChain/LangGraph dependencies.

## Features
- Intent classification using embeddings + FAISS with fallback to `ask`.
- Transcript parsing from `[MM:SS] Speaker: Dialogue` format.
- Dialogue-turn chunking with configurable min/max turn windows.
- Metadata enrichment per segment:
  - call type
  - inferred speaker role
  - topic tags
  - sentiment
- SQLite persistence for calls/segments and embedding-to-segment mapping.
- FAISS vector indexing with cosine-style similarity (L2-normalized + inner product).
- Retrieval pipeline:
  - vector candidate fetch
  - optional CrossEncoder reranking
  - source-preserving context assembly
- LLM-backed QA with citation format: `[call_id | timestamp | speaker]`.
- LLM-backed summarization with structured output expectations.
- Safe LLM-to-SQL query planning for summary queries through strict schema/operation validation.

## Models Used and Their Purpose
- `sentence-transformers/all-MiniLM-L6-v2`
Purpose: default local embedding model for:
  - transcript segments during ingestion
  - user queries during retrieval
  - command text during intent classification

- `cross-encoder/ms-marco-MiniLM-L-6-v2`
Purpose: rerank retrieved segment candidates by query relevance after FAISS search.
Behavior: lazily loaded; retrieval falls back to FAISS ranking if loading fails.

- LLM provider models (configurable):
  - `llama3:latest` via Ollama (default)
  - `gpt-4o-mini` via OpenAI
Purpose:
  - QA answer generation from retrieved context
  - call summarization
  - structured summary-query planning (JSON plan generation)

## How To Run
### 1. Prerequisites
- Python 3.10
- `pip`
- Optional:
  - Ollama running locally (`http://localhost:11434`) for default LLM mode
  - OpenAI API key for OpenAI mode

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
Copy `.env.example` and export values in your shell (or set them in your environment).

Minimal default (Ollama):
```bash
export LLM_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=llama3:latest
```

### 4. Start CLI
```bash
python cli.py
```
or
```bash
python -m sales_copilot.cli
```

### 5. Example commands
```text
> ingest file from /absolute/path/to/1_demo_call.txt
> list last call
> ask what pricing did we propose?
> summaries last call
```

## Environment Variables
Defined in `.env.example` and `sales_copilot/config.py`:

- `LLM_PROVIDER`
  - `ollama` (default) or `openai`
- `OLLAMA_BASE_URL`
  - default: `http://localhost:11434`
- `OLLAMA_MODEL`
  - default: `llama3:latest`
- `OPENAI_API_KEY`
  - required when `LLM_PROVIDER=openai`
- `OPENAI_CHAT_MODEL`
  - default: `gpt-4o-mini`
- `EMBEDDING_PROVIDER`
  - currently defaults to local embedding flow in code
- `OPENAI_EMBEDDING_MODEL`
  - config scaffold present; OpenAI embedding path is not yet wired in embedder factory

## Design Details
### Layered architecture
- `cli.py`: command loop and UX.
- `routers/`: intent classification + command routing + handlers.
- `services/`: business logic for QA and summarization.
- `retrieval/`: query-time retrieval/reranking logic.
- `ingestion/`: parser/chunker/embed metadata formatting.
- `storage/`: SQLite + FAISS persistence and lookup utilities.
- `clients/`: LLM provider clients and provider factory.
- `prompts/`: prompt templates for QA, summary, and query planning.

### End-to-end ingestion flow
1. `ingest` intent extracts file path.
2. Transcript parser builds utterances.
3. Chunker groups turns into bounded dialogue chunks.
4. Metadata enricher builds enriched embedding input text.
5. Embeddings are generated and written to FAISS.
6. Calls + segments + embedding map are persisted in SQLite.

### End-to-end QA flow
1. Query is embedded.
2. FAISS returns top candidates.
3. Segment IDs are resolved via `embedding_map`.
4. Segments are reranked via CrossEncoder (if available).
5. Top context is injected into prompt template.
6. LLM generates final answer with citations.

### End-to-end summary flow
1. If input is a known `call_id`, summarize directly.
2. Otherwise generate a constrained JSON query plan via LLM.
3. Validate plan against strict schema + read-only rules.
4. Build parameterized `SELECT`.
5. Resolve matching call IDs and summarize each call.

## LLD Patterns Used
- Factory Pattern
  - `get_llm_client(settings)` for provider-specific LLM clients.
  - `IntentRouter._get_intent(...)` for intent handler creation.

- Interface + Concrete Implementations
  - `LLMClientInterface` with `OllamaLLMClient` and `OpenAILLMClient`.
  - `IntentInterface` with `ListIntent`, `IngestIntent`, `SummariseIntent`, `AskIntent`.

- Adapter/Wrapper
  - `VectorStore` wraps FAISS operations and persistence.
  - `Database` wraps SQLite operations and schema initialization.

- Pipeline/Orchestration
  - Ingestion and retrieval flows are structured as stepwise pipelines.

- Data Transfer Objects
  - `Call`, `Segment`, `Chunk`, `Utterance`, `QueryPlan`, `SQLStatement` dataclasses.

## Tradeoffs
- Simplicity over maximal robustness:
  - Uses straightforward regex parsing/chunking and heuristics.
  - Easier to understand and extend quickly.

- Local embedding default:
  - Works out of the box with fewer cloud dependencies.
  - Less flexible than a fully wired provider-pluggable embedding stack.

- FAISS + SQLite split:
  - Fast semantic search + simple relational metadata storage.
  - Requires maintaining explicit embedding-to-segment mapping consistency.

- LLM-powered query planning:
  - Flexible natural language summary query handling.
  - Needs strong validation to mitigate malformed/unsafe outputs.

- CLI-only surface:
  - Fast iteration and low complexity.
  - No web/API access layer yet.

## Improvements
- Wire `EMBEDDING_PROVIDER=openai` end-to-end in `get_default_embedder`.
- Add comprehensive tests (`ingestion`, `retrieval`, `router`, `query-plan validation`).
- Add ingestion idempotency/duplicate handling and upsert strategy per file hash.
- Add better transcript format validation and explicit parse error reporting.
- Add observability:
  - structured logging
  - retrieval debug traces (scores, fallback paths)
- Improve retrieval:
  - hybrid lexical + semantic
  - metadata pre-filtering actually applied before vector search
- Add migrations/versioning for SQLite schema changes.
- Add API layer (FastAPI) while retaining CLI.
- Add packaging and lockfile strategy for reproducible installs.
- Add security hardening around prompt-injection resistant context handling.
