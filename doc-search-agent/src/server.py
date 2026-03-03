"""FastAPI server exposing the Doc Search Agent.

Endpoints:
    GET  /health   -- liveness check
    POST /query    -- send a question, get a grounded answer from custom-kb-index
"""

import os
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    logger.info(
        f"Doc Search Agent started — index={os.environ.get('AZURE_SEARCH_INDEX_NAME')} "
        f"endpoint={os.environ.get('AZURE_SEARCH_ENDPOINT')}"
    )
    yield


app = FastAPI(
    title="Doc Search Agent",
    description="LangGraph agent that queries custom-kb-index (Azure AI Search) and generates grounded answers with citations.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = []


@app.get("/health")
def health():
    return {
        "status": "ok",
        "agent": "doc-search-agent",
        "index": os.environ.get("AZURE_SEARCH_INDEX_NAME", ""),
        "endpoint": os.environ.get("AZURE_SEARCH_ENDPOINT", ""),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    from .graph import graph

    result = graph.invoke({
        "messages": [HumanMessage(content=req.query)],
        "query": "",
        "documents": [],
        "answer": "",
    })
    return QueryResponse(
        answer=result["answer"],
        sources=result["documents"],
    )
