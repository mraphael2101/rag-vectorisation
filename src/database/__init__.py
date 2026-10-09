"""Database package providing Weaviate client management, schema definitions, and retrieval."""

from src.database.client import (
    WeaviateClientManager,
    create_weaviate_client,
    get_weaviate_client,
    is_weaviate_alive,
)
from src.database.collection import CollectionManager
from src.database.retriever import BaseRetriever, Retriever, WeaviateRetriever
from src.database.strategies import (
    BM25SearchStrategy,
    BaseSearchStrategy,
    FetchAllStrategy,
    HybridSearchStrategy,
    NearTextSearchStrategy,
    VectorSearchStrategy,
    convert_weaviate_object,
)

__all__ = [
    "BM25SearchStrategy",
    "BaseRetriever",
    "BaseSearchStrategy",
    "CollectionManager",
    "FetchAllStrategy",
    "HybridSearchStrategy",
    "NearTextSearchStrategy",
    "Retriever",
    "VectorSearchStrategy",
    "WeaviateClientManager",
    "WeaviateRetriever",
    "convert_weaviate_object",
    "create_weaviate_client",
    "get_weaviate_client",
    "is_weaviate_alive",
]
