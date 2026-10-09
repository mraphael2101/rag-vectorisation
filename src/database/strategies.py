"""Search strategies for Weaviate retrieval.

Implements the Strategy Pattern for executing different query algorithms:
- BM25 (Sparse keyword / inverted index retrieval)
- NearVector (Dense semantic similarity search)
- NearText (Server-side module-assisted vector search)
- Hybrid (Reciprocal Rank Fusion of BM25 + dense vectors)
- FetchAll (Sequential listing)
"""

from abc import ABC, abstractmethod
import logging
from typing import Any, Optional
from weaviate.classes.query import MetadataQuery
from weaviate.collections import Collection

from src.core.exceptions import RetrievalError
from src.core.models import RetrievedDocument, SearchStrategyType

logger = logging.getLogger(__name__)


def convert_weaviate_object(obj: Any, strategy_name: str) -> RetrievedDocument:
    """Extracts properties and relevance metadata from a raw Weaviate object.

    Args:
        obj: Raw Weaviate query result object.
        strategy_name: Name of the executed retrieval strategy.

    Returns:
        Clean, strongly-typed RetrievedDocument instance.
    """
    props = getattr(obj, "properties", {}) or {}
    metadata = getattr(obj, "metadata", None)

    score = getattr(metadata, "score", None) if metadata else None
    distance = getattr(metadata, "distance", None) if metadata else None

    return RetrievedDocument(
        title=str(props.get("title", "")),
        content=str(props.get("content", "")),
        category=str(props.get("category", "")),
        uuid=str(getattr(obj, "uuid", "")),
        score=score,
        distance=distance,
        search_strategy=strategy_name,
    )


class BaseSearchStrategy(ABC):
    """Abstract base class defining the search strategy contract."""

    @property
    @abstractmethod
    def strategy_type(self) -> SearchStrategyType:
        """Returns the search strategy identifier."""

    @abstractmethod
    def search(
        self,
        collection: Collection,
        query: str,
        limit: int = 3,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        """Executes a search operation against the Weaviate collection.

        Args:
            collection: The active Weaviate Collection handle.
            query: The search query string.
            limit: Maximum number of objects to return.
            **kwargs: Strategy-specific parameters (e.g., vector, alpha, properties).

        Returns:
            List of matching RetrievedDocument objects.
        """


class BM25SearchStrategy(BaseSearchStrategy):
    """Sparse keyword search strategy using BM25 token relevance scoring."""

    @property
    def strategy_type(self) -> SearchStrategyType:
        return SearchStrategyType.BM25

    def search(
        self,
        collection: Collection,
        query: str,
        limit: int = 3,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        query_properties = kwargs.get("properties") or ["title", "content", "category"]
        logger.info("Executing BM25 keyword search: '%s' (limit: %d)", query, limit)
        try:
            results = collection.query.bm25(
                query=query,
                query_properties=query_properties,
                limit=limit,
                return_metadata=MetadataQuery(score=True, explain_score=True),
            )
            return [convert_weaviate_object(obj, self.strategy_type.value) for obj in results.objects]
        except Exception as exc:
            logger.error("BM25 query failed for '%s': %s", query, exc)
            raise RetrievalError(f"BM25 query failed: {exc}") from exc


class VectorSearchStrategy(BaseSearchStrategy):
    """Dense semantic vector similarity search strategy."""

    @property
    def strategy_type(self) -> SearchStrategyType:
        return SearchStrategyType.VECTOR

    def search(
        self,
        collection: Collection,
        query: str,
        limit: int = 3,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        vector = kwargs.get("vector")
        if not vector:
            raise RetrievalError("Vector search requires a 'vector' parameter (list of floats).")

        logger.info("Executing vector similarity search (dim: %d, limit: %d)", len(vector), limit)
        try:
            results = collection.query.near_vector(
                near_vector=vector,
                limit=limit,
                return_metadata=MetadataQuery(distance=True, certainty=True),
            )
            return [convert_weaviate_object(obj, self.strategy_type.value) for obj in results.objects]
        except Exception as exc:
            logger.error("Vector query failed: %s", exc)
            raise RetrievalError(f"Vector search failed: {exc}") from exc


class NearTextSearchStrategy(BaseSearchStrategy):
    """Semantic search relying on Weaviate's configured text vectorizer module."""

    @property
    def strategy_type(self) -> SearchStrategyType:
        return SearchStrategyType.NEAR_TEXT

    def search(
        self,
        collection: Collection,
        query: str,
        limit: int = 3,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        logger.info("Executing near_text semantic search: '%s' (limit: %d)", query, limit)
        try:
            results = collection.query.near_text(
                query=query,
                limit=limit,
                return_metadata=MetadataQuery(distance=True, certainty=True),
            )
            return [convert_weaviate_object(obj, self.strategy_type.value) for obj in results.objects]
        except Exception as exc:
            logger.warning("Near text search failed (vectorizer module may not be active): %s. Falling back to BM25.", exc)
            fallback = BM25SearchStrategy()
            return fallback.search(collection=collection, query=query, limit=limit, **kwargs)


class HybridSearchStrategy(BaseSearchStrategy):
    """Hybrid search strategy combining BM25 keyword matching and vector similarity."""

    @property
    def strategy_type(self) -> SearchStrategyType:
        return SearchStrategyType.HYBRID

    def search(
        self,
        collection: Collection,
        query: str,
        limit: int = 3,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        vector = kwargs.get("vector")
        alpha = float(kwargs.get("alpha", 0.5))

        logger.info("Executing hybrid search (alpha=%.2f, limit=%d) for '%s'", alpha, limit, query)
        try:
            results = collection.query.hybrid(
                query=query,
                vector=vector,
                alpha=alpha,
                limit=limit,
                return_metadata=MetadataQuery(score=True, explain_score=True),
            )
            return [convert_weaviate_object(obj, self.strategy_type.value) for obj in results.objects]
        except Exception as exc:
            logger.warning(
                "Hybrid search failed (%s). Falling back to BM25 keyword search.",
                exc,
            )
            fallback = BM25SearchStrategy()
            return fallback.search(collection=collection, query=query, limit=limit, **kwargs)


class FetchAllStrategy(BaseSearchStrategy):
    """Retrieves objects without query filtering."""

    @property
    def strategy_type(self) -> SearchStrategyType:
        return SearchStrategyType.FETCH_ALL

    def search(
        self,
        collection: Collection,
        query: str = "",
        limit: int = 10,
        **kwargs: Any,
    ) -> list[RetrievedDocument]:
        logger.debug("Fetching up to %d objects from collection...", limit)
        try:
            results = collection.query.fetch_objects(
                limit=limit,
                return_metadata=MetadataQuery(creation_time=True),
            )
            return [convert_weaviate_object(obj, self.strategy_type.value) for obj in results.objects]
        except Exception as exc:
            logger.error("Fetch objects failed: %s", exc)
            raise RetrievalError(f"Fetch all failed: {exc}") from exc
