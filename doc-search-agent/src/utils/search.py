"""Azure AI Search client — hybrid search (keyword + vector + semantic).

Queries the `custom-kb-index` populated by the ingestion pipeline.

Index schema (custom-kb-index):
    id              Edm.String      (key, deterministic: base64 of file_path + chunk_index)
    chunk_content   Edm.String      searchable, en.microsoft analyzer
    content_vector  Collection(Edm.Single)  1536d, HNSW cosine, retrievable
    document_title  Edm.String      searchable, filterable
    source_url      Edm.String      filterable
    source_type     Edm.String      filterable, facetable ("sharepoint" | "wiki" | "unknown")
    file_name       Edm.String      filterable
    chunk_index     Edm.Int32       filterable
    total_chunks    Edm.Int32
    page_number     Edm.Int32       filterable
    last_modified   Edm.DateTimeOffset
    ingested_at     Edm.DateTimeOffset
    pii_redacted    Edm.Boolean     filterable
"""

import logging
import os

from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from langchain_openai import AzureOpenAIEmbeddings

logger = logging.getLogger(__name__)

_client = None


def get_search_client():
    """Singleton — reuses the same client across invocations."""
    global _client
    if _client is None:
        _client = AzureSearchClient()
    return _client


class AzureSearchClient:
    """Thin wrapper around azure-search-documents for hybrid search.

    Combines keyword (BM25), vector (HNSW cosine), and semantic reranking
    against the same index populated by the ingestion pipeline.
    """

    def __init__(self):
        self.search_client = SearchClient(
            endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
            index_name=os.environ["AZURE_SEARCH_INDEX_NAME"],
            credential=AzureKeyCredential(os.environ["AZURE_SEARCH_API_KEY"]),
        )
        # Embedding model MUST match the ingestion pipeline (text-embedding-3-small, 1536d)
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_deployment=os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        )
        self.semantic_config = os.environ.get(
            "AZURE_SEARCH_SEMANTIC_CONFIG_NAME", "custom-kb-semantic-config"
        )
        self.vector_field = os.environ.get("AZURE_SEARCH_EMBEDDING_FIELD", "content_vector")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Hybrid search: keyword + vector + semantic ranking.

        Returns documents with all retrievable fields from custom-kb-index.
        """
        if not query or not query.strip():
            return []

        # Generate query embedding (same model used at index time)
        query_vector = self.embeddings.embed_query(query)

        vector_query = VectorizedQuery(
            vector=query_vector,
            k=top_k,
            fields=self.vector_field,
        )

        results = self.search_client.search(
            search_text=query,
            vector_queries=[vector_query],
            top=top_k,
            query_type="semantic" if self.semantic_config else "simple",
            semantic_configuration_name=self.semantic_config or None,
        )

        docs = []
        for r in results:
            docs.append({
                "content": r.get("chunk_content", ""),
                "score": r.get("@search.score", 0.0),
                "reranker_score": r.get("@search.reranker_score", None),
                "document_title": r.get("document_title", ""),
                "source_url": r.get("source_url", ""),
                "source_type": r.get("source_type", ""),
                "file_name": r.get("file_name", ""),
                "chunk_index": r.get("chunk_index", 0),
                "total_chunks": r.get("total_chunks", 0),
                "page_number": r.get("page_number", 0),
                "pii_redacted": r.get("pii_redacted", False),
            })

        logger.info(
            f"[Search] query='{query[:80]}' hits={len(docs)} "
            f"index={os.environ.get('AZURE_SEARCH_INDEX_NAME')}"
        )
        return docs
