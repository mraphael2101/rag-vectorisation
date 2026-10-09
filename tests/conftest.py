"""Shared pytest fixtures and utilities for RAG Fundamentals test suites."""

from typing import Any
from unittest.mock import MagicMock
import pytest

from src.core.models import Document, RetrievedDocument


@pytest.fixture
def sample_document() -> Document:
    """Provides a sample Document model instance."""
    return Document(
        title="Weaviate Architecture",
        content="Weaviate combines inverted indexes and HNSW vector graphs.",
        category="Database",
        uuid="test-uuid-001",
        vector=[0.1, 0.2, 0.3],
        metadata={"author": "Team", "version": "1.0"},
    )


@pytest.fixture
def sample_retrieved_documents() -> list[RetrievedDocument]:
    """Provides sample RetrievedDocument objects for testing prompt construction and RAG flows."""
    return [
        RetrievedDocument(
            title="Weaviate Architecture",
            content="Weaviate combines inverted indexes and HNSW vector graphs.",
            category="Database",
            uuid="doc-uuid-1",
            score=0.92,
            distance=0.08,
            search_strategy="hybrid",
        ),
        RetrievedDocument(
            title="Hybrid Search",
            content="Reciprocal Rank Fusion merges BM25 and vector scores.",
            category="Search",
            uuid="doc-uuid-2",
            score=0.85,
            distance=0.15,
            search_strategy="hybrid",
        ),
    ]


def make_mock_weaviate_object(
    title: str = "Test Title",
    content: str = "Test Content",
    category: str = "Test Category",
    score: float = 0.95,
    distance: float = 0.05,
    uuid_str: str = "123e4567-e89b-12d3-a456-426614174000",
) -> MagicMock:
    """Helper to create a mock Weaviate query result object."""
    mock_obj = MagicMock()
    mock_obj.properties = {"title": title, "content": content, "category": category}
    mock_obj.uuid = uuid_str
    mock_meta = MagicMock()
    mock_meta.score = score
    mock_meta.distance = distance
    mock_obj.metadata = mock_meta
    return mock_obj
