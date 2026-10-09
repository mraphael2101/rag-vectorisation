"""Compatibility module forwarding to src.database.retriever and src.core.models."""

from src.core.models import RetrievedDocument, SearchStrategyType
from src.database.retriever import BaseRetriever, Retriever, WeaviateRetriever
from src.database.strategies import (
    BM25SearchStrategy,
    BaseSearchStrategy,
    FetchAllStrategy,
    HybridSearchStrategy,
    NearTextSearchStrategy,
    VectorSearchStrategy,
)

__all__ = [
    "BM25SearchStrategy",
    "BaseRetriever",
    "BaseSearchStrategy",
    "FetchAllStrategy",
    "HybridSearchStrategy",
    "NearTextSearchStrategy",
    "RetrievedDocument",
    "Retriever",
    "SearchStrategyType",
    "VectorSearchStrategy",
    "WeaviateRetriever",
]
