"""Unit tests for WeaviateRetriever search dispatch and query operations."""

from unittest.mock import MagicMock
import pytest

from src.core.models import RetrievedDocument, SearchStrategyType
from src.database.retriever import Retriever, WeaviateRetriever
from tests.conftest import make_mock_weaviate_object


def test_search_bm25():
    """Tests BM25 keyword search execution via WeaviateRetriever."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_return = MagicMock()
    mock_return.objects = [
        make_mock_weaviate_object("RAG Overview", "RAG is an AI pattern", "Architecture", score=0.95),
    ]
    mock_collection.query.bm25.return_value = mock_return
    mock_client.collections.get.return_value = mock_collection

    retriever = WeaviateRetriever(mock_client, "TechnicalArticle")
    results = retriever.search_bm25(query="RAG pattern", limit=3)

    assert len(results) == 1
    doc = results[0]
    assert doc.title == "RAG Overview"
    assert doc.search_strategy == "bm25"
    assert doc.score == 0.95
    mock_collection.query.bm25.assert_called_once()


def test_search_vector():
    """Tests dense vector search execution."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_return = MagicMock()
    mock_return.objects = [
        make_mock_weaviate_object("Dense Embeddings", "Embeddings convert text", "ML"),
    ]
    mock_collection.query.near_vector.return_value = mock_return
    mock_client.collections.get.return_value = mock_collection

    retriever = WeaviateRetriever(mock_client, "TechnicalArticle")
    vector = [0.1, 0.2, 0.3]
    results = retriever.search_vector(vector=vector, limit=2)

    assert len(results) == 1
    doc = results[0]
    assert doc.title == "Dense Embeddings"
    assert doc.search_strategy == "near_vector"
    mock_collection.query.near_vector.assert_called_once()


def test_search_hybrid():
    """Tests hybrid search execution."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_return = MagicMock()
    mock_return.objects = [
        make_mock_weaviate_object("Hybrid Search", "Combines BM25 and vector", "Search"),
    ]
    mock_collection.query.hybrid.return_value = mock_return
    mock_client.collections.get.return_value = mock_collection

    retriever = WeaviateRetriever(mock_client, "TechnicalArticle")
    results = retriever.search_hybrid(query="hybrid search", limit=3)

    assert len(results) == 1
    doc = results[0]
    assert doc.title == "Hybrid Search"
    assert doc.search_strategy == "hybrid"
    mock_collection.query.hybrid.assert_called_once()


def test_unified_retrieve_dispatch():
    """Tests that retrieve() correctly routes by search_type."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_return = MagicMock()
    mock_return.objects = [
        make_mock_weaviate_object("BM25 Match", "Keyword match", "General"),
    ]
    mock_collection.query.bm25.return_value = mock_return
    mock_client.collections.get.return_value = mock_collection

    retriever = WeaviateRetriever(mock_client, "TechnicalArticle")
    bm25_results = retriever.retrieve(query="test", limit=2, search_type="bm25")
    assert len(bm25_results) == 1
    mock_collection.query.bm25.assert_called_once()


def test_backward_compatible_retriever_alias():
    """Validates Retriever alias points to WeaviateRetriever."""
    assert Retriever is WeaviateRetriever
