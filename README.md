# AI Foundry Document Ingestion Pipeline

A production-grade, serverless document ingestion pipeline built on **Azure AI Foundry** and **Azure Functions**, paired with a sample **LangGraph agent** that queries the knowledge base.

Upload any document (PDF, DOCX, XLSX, PPTX, Markdown, or plain text) to blob storage -- within 30 seconds it's automatically parsed, chunked, PII-redacted, embedded, and indexed into **Azure AI Search**. Then use the included **Doc Search Agent** to ask questions and get grounded answers with citations.

### Why This Exists

Azure AI Search has built-in indexers and skillsets, but they come with limitations: rigid scheduling, limited file-type support, no control over chunking strategy, and no straightforward way to plug in custom PII redaction before indexing. This pipeline replaces all of that with a simple, transparent, code-first approach where you control every stage in Python.

---

## End-to-End Flow

```
  INGEST (Pipeline)                                                    QUERY (Agent)
  =================                                                    ==============

  Upload document        6-Stage Pipeline            AI Search          Doc Search Agent
  to blob storage    ->  Read, Parse, Chunk,    ->   custom-kb-index    (LangGraph)
                         PII Redact, Embed,          keyword + vector
  PDF, DOCX, XLSX,       Index                       + semantic rerank   extract_query
  PPTX, MD, TXT                                                    ->   retrieve (hybrid search)
                                                                         generate (LLM + citations)
                                                                    ->   Grounded answer with [1][2] refs
```

**Two halves of one system:**
- The **ingestion pipeline** (left) writes PII-redacted, chunked, embedded documents into AI Search
- The **doc search agent** (right) reads from that same index using hybrid search and generates answers

---

## What's Included

| Component | What It Does | Technology |
|-----------|-------------|------------|
| **ai-foundry-processing/** | Ingestion pipeline (production) -- parse, chunk, PII redact, embed, index | Azure Functions, Content Understanding, Azure Language PII, text-embedding-3-small |
| **custom-processing/** | Ingestion pipeline (bulk/cheap) -- same 6 stages, open-source parsers | Azure Functions, PyMuPDF, Presidio, spaCy |
| **doc-search-agent/** | Query agent -- hybrid search + LLM answer generation with citations | LangGraph, LangChain, FastAPI, Azure AI Search SDK |

---

## Doc Search Agent

The `doc-search-agent/` is a sample **LangGraph agent** that connects to the same `custom-kb-index` the pipeline populates and answers questions using hybrid search + LLM.

### What the Agent Does

1. **Takes a natural language question** via REST API (`POST /query`)
2. **Generates a query embedding** using the same `text-embedding-3-small` model the pipeline used at index time
3. **Performs hybrid search** on `custom-kb-index` combining:
   - Keyword search (BM25) for exact term matching
   - Vector search (1536-dim cosine similarity) for semantic understanding
   - Semantic reranking for relevance re-scoring
4. **Retrieves the top 5 most relevant chunks** with all metadata (title, source, file name, PII status)
5. **Sends the chunks to Azure OpenAI** with a grounding prompt
6. **Returns a cited answer** with inline references like `[1]`, `[2]` mapping back to source documents

### Agent Graph (LangGraph)

```
extract_query  -->  retrieve  -->  generate  -->  END
     |                  |               |
     |                  |               +-- Azure OpenAI (gpt-4.1)
     |                  |                   Produces answer with [1][2] citations
     |                  |
     |                  +-- Azure AI Search (custom-kb-index)
     |                      Hybrid: keyword + vector + semantic reranking
     |
     +-- Extracts the user's question from the message history
```

### How to Connect the Agent to AI Search

The agent needs two sets of credentials in its `.env`:

**Azure OpenAI** (for query embedding + answer generation):
```
AZURE_OPENAI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com
AZURE_OPENAI_API_KEY=<your-key>
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4.1              # or any chat model
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small  # MUST match pipeline
```

**Azure AI Search** (the index the pipeline populates):
```
AZURE_SEARCH_ENDPOINT=https://<your-search-service>.search.windows.net
AZURE_SEARCH_API_KEY=<your-search-key>             # query key is sufficient
AZURE_SEARCH_INDEX_NAME=custom-kb-index
AZURE_SEARCH_SEMANTIC_CONFIG_NAME=custom-kb-semantic-config
```

The embedding deployment **must** be `text-embedding-3-small` to match what the ingestion pipeline uses. Mismatched models will produce incorrect vector similarity scores.

### Run the Agent

```bash
cd doc-search-agent
cp .env.example .env
# Fill in your Azure OpenAI and AI Search credentials

pip install -r requirements.txt
uvicorn src.server:app --reload --port 8000
```

### Test the Agent

```bash
# Health check -- verify it's connected
curl http://localhost:8000/health

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the cloud migration strategy?"}'
```

**Example response:**
```json
{
  "answer": "The cloud migration strategy uses a phased approach [1] targeting Azure services including App Services, Azure SQL, and Event Hubs [2]. The migration is expected to complete within 3 months with a 40% cost reduction [3].\n\nSources:\n[1] architecture-review.md\n[2] architecture-review.md\n[3] architecture-review.md",
  "sources": [
    {
      "content": "This document outlines the cloud migration strategy...",
      "score": 9.5,
      "reranker_score": 2.19,
      "document_title": "architecture-review.md",
      "file_name": "architecture-review.md",
      "pii_redacted": true
    }
  ]
}
```

### Run Options

| Method | Command | When to Use |
|--------|---------|-------------|
| **FastAPI** | `uvicorn src.server:app --reload` | Development, testing |
| **LangGraph CLI** | `langgraph dev` | LangGraph Studio integration |
| **Docker** | `docker build -t doc-search-agent . && docker run -p 8000:8000 --env-file .env doc-search-agent` | Production, CI/CD |

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check -- returns agent name, index name, endpoint |
| `POST` | `/query` | Send `{"query": "your question"}`, get grounded answer + sources |

---

## Ingestion Pipeline

### 6-Stage Pipeline

| Stage | What Happens | AI Foundry Path | Custom Path |
|-------|-------------|----------------|-------------|
| **1. Read** | Download document from ADLS Gen2 | Same | Same |
| **2. Parse** | Extract text, tables, images into markdown | Content Understanding (single API call) | PyMuPDF, python-docx, openpyxl, python-pptx |
| **3. Chunk** | Split into 1024-token overlapping segments | Same (tiktoken cl100k_base) | Same |
| **4. PII Redact** | Detect & replace names, SSN, email, phone, IP | Azure Language PII (50+ entity types) | Presidio + spaCy (local, zero API calls) |
| **5. Embed** | Generate 1536-dim vectors | Same (text-embedding-3-small) | Same |
| **6. Index** | Push to AI Search (idempotent upsert) | Same (merge_or_upload, batch=100) | Same |

### Quick Start (Pipeline)

```bash
cd ai-foundry-processing
cp .env.example .env
# Edit .env -- fill in your Azure resource names and SEARCH_ADMIN_KEY

chmod +x deploy.sh
./deploy.sh
```

The deploy script creates the Function App, enables Managed Identity, assigns RBAC roles, pushes settings, and publishes code.

### Verify (Pipeline)

```bash
# Upload a test document
echo "John Smith (SSN: 123-45-6789) reviewed the architecture." > /tmp/test.md

az storage blob upload \
  --account-name <your-storage-account> \
  --container-name raw-documents \
  --name test-docs/test.md \
  --file /tmp/test.md --auth-mode login

# Wait ~30 seconds, then query AI Search
curl -s "https://<your-search-service>.search.windows.net/indexes/custom-kb-index/docs/search?api-version=2024-07-01" \
  -H "Content-Type: application/json" -H "api-key: <your-search-key>" \
  -d '{"search": "architecture", "top": 5, "select": "chunk_content,pii_redacted,file_name"}'

# Expected: PII redacted ("John Smith" -> "[NAME REDACTED]"), document searchable
```

### Two Processing Paths

| | AI Foundry Processing | Custom Processing |
|---|---|---|
| **When to use** | Production (best quality) | Bulk loading (cheapest) |
| **Monthly cost** | ~$110-190 | ~$6-35 |
| **Cost driver** | Content Understanding + Language PII API calls | Embeddings only (parsing & PII are free/local) |

### Trigger Modes

| Mode | How | When to Use |
|------|-----|-------------|
| **`BLOB`** (default) | Function polls blob container directly | Development. No extra infrastructure. |
| **`EVENTGRID_QUEUE`** | Event Grid -> Queue -> Function | Production. Best retry semantics. |
| **`EVENTGRID_DIRECT`** | Event Grid fires directly to Function | Lowest latency. |

---

## AI Search Index Schema

Both the pipeline (write) and the agent (read) use this schema:

| Field | Type | Pipeline Writes | Agent Reads |
|-------|------|----------------|-------------|
| `id` | String (key) | Deterministic: base64(`file_path_chunkIndex`) | -- |
| `chunk_content` | String | PII-redacted text | Yes (sent to LLM) |
| `content_vector` | Vector (1536d) | text-embedding-3-small embedding | Yes (hybrid search) |
| `document_title` | String | File name | Yes (citation label) |
| `source_url` | String | Blob URL | Yes (in sources) |
| `source_type` | String | `sharepoint` / `wiki` / `unknown` | Yes (in sources) |
| `file_name` | String | Original file name | Yes (citation label) |
| `chunk_index` | Int32 | Position in document | Yes (in sources) |
| `total_chunks` | Int32 | Total chunks for document | Yes (in sources) |
| `page_number` | Int32 | Source page (PDF/PPTX) | Yes (in sources) |
| `last_modified` | DateTimeOffset | Source last-modified | -- |
| `ingested_at` | DateTimeOffset | Indexing timestamp | -- |
| `pii_redacted` | Boolean | `true` if PII was found | Yes (in sources) |

**Search capabilities:** keyword (BM25) + vector (HNSW cosine) + semantic reranking via `custom-kb-semantic-config`

---

## Project Structure

```
ai-doc-intelligence-pipeline/
  README.md                              # This file
  .gitignore

  ai-foundry-processing/                 # Ingestion path 1: AI Foundry Services (production)
    deploy.sh / deploy.ps1               # One-command deploy
    .env.example                         # Template
    function_app.py                      # 4 triggers (EventGrid, Queue, Blob, HTTP health)
    host.json                            # Timeout + queue/blob config
    requirements.txt                     # azure-ai-*, openai, langchain, tiktoken
    modules/
      pipeline.py                        # FoundryDocPipeline (6 stages)
      adls_reader.py                     # Stage 1: Read
      foundry_parser.py                  # Stage 2: Content Understanding
      chunker.py                         # Stage 3: tiktoken + langchain
      foundry_pii_scanner.py             # Stage 4: Azure Language PII
      embedder.py                        # Stage 5: text-embedding-3-small
      search_pusher.py                   # Stage 6: Push to AI Search
      parsers/                           # Fallback parsers
    README.md

  custom-processing/                     # Ingestion path 2: Custom Libraries (bulk/cheap)
    (same structure as ai-foundry-processing)
    README.md

  doc-search-agent/                      # Sample LangGraph agent
    src/
      graph.py                           # extract_query -> retrieve -> generate -> END
      server.py                          # FastAPI: GET /health, POST /query
      utils/search.py                    # Hybrid search client (keyword + vector + semantic)
    .env.example                         # Azure OpenAI + AI Search credentials
    requirements.txt                     # langchain, langgraph, fastapi, azure-search-documents
    langgraph.json                       # LangGraph CLI config
    Dockerfile                           # Container: uvicorn on port 8000
    README.md
```

---

## Documentation

| Document | What's In It |
|----------|-------------|
| **[ai-foundry-processing/README.md](ai-foundry-processing/README.md)** | Full pipeline architecture, Content Understanding details, RBAC, deployment reference |
| **[custom-processing/README.md](custom-processing/README.md)** | Custom path setup, Presidio/spaCy details, cost breakdown |
| **[doc-search-agent/README.md](doc-search-agent/README.md)** | Agent setup, hybrid search details, API reference, run options |
