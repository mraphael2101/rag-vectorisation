"""Retriever module for vector database querying.

Defines the abstract retrieval contract (`BaseRetriever`) and the concrete
Weaviate implementation (`WeaviateRetriever`) that utilizes the search strategies.
"""

from abc import ABC, abstractmethod
import logging
from typing import Any, Callable, Optional
from weaviate.client import WeaviateClient
from weaviate.collections import Collection

from src.core.models import RetrievedDocument, SearchStrategyType
from src.database.strategies import (
    BM25SearchStrategy,
    BaseSearchStrategy,
    FetchAllStrategy,
    HybridSearchStrategy,
    NearTextSearchStrategy,
    VectorSearchStrategy,
)

logger = logging.getLogger(__name__)


class BaseRetriever(ABC):
    """Abstract interface for knowledge retrieval."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        limit: int = 3,
        search_type: str = "hybrid",
        embedding_generator: Optional[Callable[[str], list[float]]] = None,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        """Retrieves relevant domain documents for a given query."""


class WeaviateRetriever(BaseRetriever):
    """Concrete retriever executing search strategies against a Weaviate collection."""

    def __init__(self, client: WeaviateClient, collection_name: str) -> None:
        """Initializes the retriever.

        Args:
            client: Active WeaviateClient instance.
            collection_name: Name of the collection to search.
        """
        self.client = client
        self.collection_name = collection_name
        self._collection: Optional[Collection] = None

        # Strategy registry
        vector_strategy = VectorSearchStrategy()
        self._strategies: dict[str, BaseSearchStrategy] = {
            SearchStrategyType.BM25.value: BM25SearchStrategy(),
            SearchStrategyType.VECTOR.value: vector_strategy,
            "vector": vector_strategy,
            SearchStrategyType.NEAR_TEXT.value: NearTextSearchStrategy(),
            SearchStrategyType.HYBRID.value: HybridSearchStrategy(),
            SearchStrategyType.FETCH_ALL.value: FetchAllStrategy(),
        }

    @property
    def collection(self) -> Collection:
        """Gets or caches the collection handle."""
        if self._collection is None:
            self._collection = self.client.collections.get(self.collection_name)
        return self._collection

    def register_strategy(self, name: str, strategy: BaseSearchStrategy) -> None:
        """Allows dynamic registration of custom search strategies."""
        self._strategies[name.lower()] = strategy

    def get_strategy(self, name: str) -> BaseSearchStrategy:
        """Retrieves strategy by name, defaulting to HybridSearchStrategy."""
        return self._strategies.get(name.lower(), self._strategies[SearchStrategyType.HYBRID.value])

    def list_documents(self, limit: int = 10) -> list[RetrievedDocument]:
        """Lists objects stored in the collection without filtering."""
        strategy = self._strategies[SearchStrategyType.FETCH_ALL.value]
        return strategy.search(self.collection, query="", limit=limit)

    def search_bm25(
        self,
        query: str,
        limit: int = 3,
        properties: Optional[list[str]] = None,
    ) -> list[RetrievedDocument]:
        """Executes BM25 keyword search."""
        strategy = self._strategies[SearchStrategyType.BM25.value]
        return strategy.search(self.collection, query=query, limit=limit, properties=properties)

    def search_vector(
        self,
        vector: list[float],
        limit: int = 3,
    ) -> list[RetrievedDocument]:
        """Executes dense vector similarity search."""
        strategy = self._strategies[SearchStrategyType.VECTOR.value]
        return strategy.search(self.collection, query="", limit=limit, vector=vector)

    def search_near_text(
        self,
        query: str,
        limit: int = 3,
    ) -> list[RetrievedDocument]:
        """Executes near_text search via server-side vectorizer."""
        strategy = self._strategies[SearchStrategyType.NEAR_TEXT.value]
        return strategy.search(self.collection, query=query, limit=limit)

    def search_hybrid(
        self,
        query: str,
        vector: Optional[list[float]] = None,
        alpha: float = 0.5,
        limit: int = 3,
    ) -> list[RetrievedDocument]:
        """Executes hybrid search (BM25 + vector)."""
        strategy = self._strategies[SearchStrategyType.HYBRID.value]
        return strategy.search(self.collection, query=query, limit=limit, vector=vector, alpha=alpha)

    def retrieve(
        self,
        query: str,
        limit: int = 3,
        search_type: str = "hybrid",
        embedding_generator: Optional[Callable[[str], list[float]]] = None,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        """Unified dispatch for document retrieval.

        Args:
            query: The question or search text.
            limit: Number of results to return.
            search_type: Strategy identifier ('hybrid', 'bm25', 'vector', 'near_text').
            embedding_generator: Optional callable to generate embeddings on demand.
            **kwargs: Extra arguments passed to search strategy.

        Returns:
            List of matching RetrievedDocument objects.
        """
        normalized_type = search_type.lower()
        logger.info("Executing retrieval for '%s' using strategy: '%s'", query, normalized_type)

        if normalized_type == SearchStrategyType.BM25.value:
            return self.search_bm25(query=query, limit=limit, properties=kwargs.get("properties"))

        if normalized_type == SearchStrategyType.VECTOR.value:
            vector = kwargs.get("vector")
            if not vector and embedding_generator:
                vector = embedding_generator(query)
            if not vector:
                logger.warning("No vector available for vector search. Falling back to BM25.")
                return self.search_bm25(query=query, limit=limit)
            return self.search_vector(vector=vector, limit=limit)

        if normalized_type == SearchStrategyType.NEAR_TEXT.value:
            return self.search_near_text(query=query, limit=limit)

        # Default: Hybrid
        vector = kwargs.get("vector")
        if vector is None and embedding_generator is not None:
            try:
                vector = embedding_generator(query)
            except Exception as exc:
                logger.warning("Failed to generate query embedding for hybrid search: %s", exc)

        alpha = float(kwargs.get("alpha", 0.5))
        return self.search_hybrid(query=query, vector=vector, alpha=alpha, limit=limit)


# Backward-compatible alias
Retriever = WeaviateRetriever
