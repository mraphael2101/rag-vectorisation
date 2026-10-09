"""Unit tests for individual search strategy implementations (Strategy Pattern)."""

from unittest.mock import MagicMock
import pytest

from src.core.exceptions import RetrievalError
from src.core.models import SearchStrategyType
from src.database.strategies import (
    BM25SearchStrategy,
    FetchAllStrategy,
    HybridSearchStrategy,
    NearTextSearchStrategy,
    VectorSearchStrategy,
    convert_weaviate_object,
)
from tests.conftest import make_mock_weaviate_object


def test_convert_weaviate_object():
    """Tests raw Weaviate object conversion to domain RetrievedDocument."""
    raw_obj = make_mock_weaviate_object(
        title="Doc Title",
        content="Doc Content",
        category="Engineering",
        score=0.91,
        distance=0.09,
        uuid_str="uid-100",
    )
    retrieved = convert_weaviate_object(raw_obj, "bm25")
    assert retrieved.title == "Doc Title"
    assert retrieved.content == "Doc Content"
    assert retrieved.category == "Engineering"
    assert retrieved.uuid == "uid-100"
    assert retrieved.score == 0.91
    assert retrieved.distance == 0.09
    assert retrieved.search_strategy == "bm25"


def test_search_strategies_types():
    """Tests strategy_type properties across all strategy classes."""
    assert BM25SearchStrategy().strategy_type == SearchStrategyType.BM25
    assert VectorSearchStrategy().strategy_type == SearchStrategyType.VECTOR
    assert HybridSearchStrategy().strategy_type == SearchStrategyType.HYBRID
    assert NearTextSearchStrategy().strategy_type == SearchStrategyType.NEAR_TEXT
    assert FetchAllStrategy().strategy_type == SearchStrategyType.FETCH_ALL


def test_vector_strategy_missing_vector_raises_error():
    """Tests that VectorSearchStrategy raises RetrievalError when vector is absent."""
    strategy = VectorSearchStrategy()
    mock_collection = MagicMock()
    with pytest.raises(RetrievalError):
        strategy.search(mock_collection, query="test query", limit=3, vector=None)


def test_hybrid_strategy_fallback_to_bm25():
    """Tests that HybridSearchStrategy falls back to BM25 when hybrid query fails."""
    strategy = HybridSearchStrategy()
    mock_collection = MagicMock()
    mock_collection.query.hybrid.side_effect = Exception("Hybrid not supported without module")

    mock_bm25_return = MagicMock()
    mock_bm25_return.objects = [
        make_mock_weaviate_object("Fallback Doc", "Content", "Test"),
    ]
    mock_collection.query.bm25.return_value = mock_bm25_return

    results = strategy.search(mock_collection, query="test fallback", limit=2)
    assert len(results) == 1
    assert results[0].title == "Fallback Doc"
    mock_collection.query.bm25.assert_called_once()
