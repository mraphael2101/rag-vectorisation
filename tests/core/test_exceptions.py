"""Unit tests for the domain exception taxonomy."""

import pytest

from src.core.exceptions import (
    CollectionError,
    ConfigurationError,
    DatabaseConnectionError,
    DocumentIngestionError,
    LLMClientError,
    RAGException,
    RetrievalError,
)


def test_exception_hierarchy():
    """Validates that all domain exceptions inherit from RAGException."""
    domain_exceptions = [
        ConfigurationError("Config missing"),
        DatabaseConnectionError("Cannot connect to Weaviate"),
        CollectionError("Failed to create collection"),
        DocumentIngestionError("Batch insert failed"),
        RetrievalError("Search query failed"),
        LLMClientError("Azure endpoint returned 500"),
    ]

    for exc in domain_exceptions:
        assert isinstance(exc, RAGException)
        assert isinstance(exc, Exception)
        assert str(exc) != ""


def test_exception_raising():
    """Tests that domain exceptions can be caught via base RAGException."""
    with pytest.raises(RAGException) as exc_info:
        raise RetrievalError("Vector search failure")
    assert "Vector search failure" in str(exc_info.value)
