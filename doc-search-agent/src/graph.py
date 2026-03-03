"""Doc Search Agent — LangGraph agent that retrieves from Azure AI Search and answers.

Graph:  extract_query  ->  retrieve  ->  generate  ->  END

Reads from `custom-kb-index` populated by the ingestion pipeline
(ai-foundry-processing or custom-processing). Performs hybrid search
(keyword + vector + semantic reranking) and generates grounded answers
with inline citations.
"""

import logging
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv

load_dotenv()  # load .env before any Azure SDK call

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI

from .utils.search import get_search_client

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    """Minimal state — messages, retrieved docs, final answer."""
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    documents: list[dict]
    answer: str


# ---------------------------------------------------------------------------
# Node 1 — Extract query
# ---------------------------------------------------------------------------
def extract_query(state: AgentState) -> AgentState:
    """Pull the latest user message as the search query."""
    user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    state["query"] = user_msgs[-1].content if user_msgs else ""
    logger.info(f"[extract_query] query={state['query'][:100]}")
    return state


# ---------------------------------------------------------------------------
# Node 2 — Retrieve from Azure AI Search (custom-kb-index)
# ---------------------------------------------------------------------------
def retrieve(state: AgentState) -> AgentState:
    """Hybrid search: keyword + vector + semantic ranking on custom-kb-index."""
    try:
        client = get_search_client()
        state["documents"] = client.search(state["query"], top_k=5)
        logger.info(f"[retrieve] {len(state['documents'])} documents retrieved")
    except Exception as e:
        logger.error(f"[retrieve] Search failed: {e}")
        state["documents"] = []
    return state


# ---------------------------------------------------------------------------
# Node 3 — Generate answer grounded in retrieved documents
# ---------------------------------------------------------------------------
def generate(state: AgentState) -> AgentState:
    """Call Azure OpenAI to produce a citation-backed answer."""
    llm = AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        temperature=0.2,
    )

    # Build context from retrieved docs
    if state["documents"]:
        context_parts = []
        source_lines = []
        for i, d in enumerate(state["documents"]):
            context_parts.append(f"[{i+1}] {d['content']}")
            title = d.get("document_title") or d.get("file_name") or "unknown"
            source_lines.append(f"[{i+1}] {title}")
        context = "\n\n".join(context_parts)
        sources = "\n".join(source_lines)
    else:
        context = "No documents found."
        sources = ""

    prompt = f"""You are a helpful assistant that answers questions using the provided documents.
Include inline citations like [1], [2] to reference the source documents.
If the documents don't contain relevant information, say so clearly.

Question: {state['query']}

Documents:
{context}

Answer:"""

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        answer = resp.content
        if sources:
            answer += f"\n\nSources:\n{sources}"
        state["answer"] = answer
        state["messages"] = [AIMessage(content=answer)]
        logger.info(f"[generate] answer length={len(answer)}")
    except Exception as e:
        logger.error(f"[generate] LLM failed: {e}")
        fallback = "Sorry, I couldn't generate an answer right now."
        state["answer"] = fallback
        state["messages"] = [AIMessage(content=fallback)]

    return state


# ---------------------------------------------------------------------------
# Graph:  extract_query -> retrieve -> generate -> END
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(AgentState)

    g.add_node("extract_query", extract_query)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)

    g.set_entry_point("extract_query")
    g.add_edge("extract_query", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)

    return g.compile()


graph = build_graph()
