# Doc Search Agent

A LangGraph agent that queries the `custom-kb-index` populated by the ingestion pipeline and generates grounded answers with inline citations.

```
  Ingestion Pipeline                    Azure AI Search                    Doc Search Agent
  ====================                  ===============                    ================

  ai-foundry-processing                                                    extract_query
  custom-processing          ----->     custom-kb-index     ----->         retrieve (hybrid search)
                             push       (keyword + vector                  generate (LLM + citations)
  Upload doc -> 6 stages     chunks     + semantic rerank)                 Answer with [1] [2] refs
```

The pipeline **writes** to the index. This agent **reads** from it.

---

## How It Works

Three-node LangGraph agent with a linear flow:

| Node | What It Does |
|------|-------------|
| **extract_query** | Pulls the latest user message as the search query |
| **retrieve** | Hybrid search on `custom-kb-index`: keyword (BM25) + vector (cosine, 1536d) + semantic reranking |
| **generate** | Sends retrieved chunks to Azure OpenAI, produces an answer with inline citations `[1]`, `[2]` |

```
extract_query  -->  retrieve  -->  generate  -->  END
```

### Hybrid Search Details

The `retrieve` node performs a single Azure AI Search call that combines:

1. **Keyword search** (BM25) on `chunk_content` using `en.microsoft` analyzer
2. **Vector search** (HNSW cosine similarity) on `content_vector` using the same `text-embedding-3-small` embeddings the pipeline used at index time
3. **Semantic reranking** via `custom-kb-semantic-config` for relevance re-scoring

This is the same hybrid search pattern Azure AI Search recommends for RAG.

---

## Quick Start

### 1. Configure

```bash
cd doc-search-agent
cp .env.example .env
# Edit .env — fill in your Azure OpenAI and AI Search credentials
```

**Required env vars:**

| Variable | What It Is |
|----------|-----------|
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | Chat model deployment (e.g., `gpt-4.1`) |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Must match pipeline: `text-embedding-3-small` |
| `AZURE_SEARCH_ENDPOINT` | AI Search endpoint URL |
| `AZURE_SEARCH_API_KEY` | AI Search query key (read-only is sufficient) |
| `AZURE_SEARCH_INDEX_NAME` | Default: `custom-kb-index` |

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Run

**Option A: FastAPI (recommended for development)**
```bash
uvicorn src.server:app --reload --port 8000
```

**Option B: LangGraph CLI**
```bash
langgraph dev
```

**Option C: Docker**
```bash
docker build -t doc-search-agent .
docker run -p 8000:8000 --env-file .env doc-search-agent
```

### 4. Test

```bash
# Health check
curl http://localhost:8000/health

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the cloud migration strategy?"}'
```

**Expected response:**
```json
{
  "answer": "The cloud migration strategy uses a phased approach [1] targeting Azure services with App Services, Azure SQL, and Event Hubs [2]...\n\nSources:\n[1] architecture-review.md\n[2] architecture-review.md",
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

---

## Index Schema Reference

The agent reads these fields from `custom-kb-index`:

| Field | Type | Used By Agent |
|-------|------|--------------|
| `chunk_content` | String | Yes — sent to LLM as context |
| `content_vector` | Vector (1536d) | Yes — hybrid search |
| `document_title` | String | Yes — citation labels |
| `file_name` | String | Yes — citation labels |
| `source_url` | String | Yes — returned in sources |
| `source_type` | String | Yes — returned in sources |
| `chunk_index` | Int32 | Yes — returned in sources |
| `total_chunks` | Int32 | Yes — returned in sources |
| `page_number` | Int32 | Yes — returned in sources |
| `pii_redacted` | Boolean | Yes — returned in sources |
| `score` | Float | Yes — search relevance score |
| `reranker_score` | Float | Yes — semantic reranker score |

---

## Project Structure

```
doc-search-agent/
  src/
    __init__.py
    graph.py              # LangGraph: extract_query -> retrieve -> generate -> END
    server.py             # FastAPI: GET /health, POST /query
    utils/
      __init__.py
      search.py           # Azure AI Search hybrid search client
  .env.example            # Template (copy to .env)
  requirements.txt        # Python dependencies
  langgraph.json          # LangGraph CLI config
  Dockerfile              # Container build
  README.md               # This file
```
