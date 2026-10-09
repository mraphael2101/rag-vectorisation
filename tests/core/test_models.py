"""Unit tests for domain entities, dataclasses, and serialization."""

import pytest

from src.core.models import Document, RAGResponse, RetrievedDocument, SearchStrategyType


def test_search_strategy_type_enum():
    """Validates SearchStrategyType enum values."""
    assert SearchStrategyType.BM25.value == "bm25"
    assert SearchStrategyType.VECTOR.value == "near_vector"
    assert SearchStrategyType.NEAR_TEXT.value == "near_text"
    assert SearchStrategyType.HYBRID.value == "hybrid"
    assert SearchStrategyType.FETCH_ALL.value == "fetch_all"


def test_document_model_serialization():
    """Tests Document creation, properties dictionary conversion, and from_dict."""
    doc = Document(
        title="Vector Search",
        content="Embeddings in continuous vector space",
        category="AI",
        uuid="abc-123",
        vector=[0.1, 0.2, 0.3],
        metadata={"author": "Researcher", "year": 2024},
    )
    props = doc.to_properties()
    assert props["title"] == "Vector Search"
    assert props["content"] == "Embeddings in continuous vector space"
    assert props["category"] == "AI"
    assert props["author"] == "Researcher"
    assert props["year"] == 2024

    from_dict_doc = Document.from_dict({
        "title": "Dict Title",
        "content": "Dict Content",
        "category": "Engineering",
        "uuid": "xyz-789",
        "extra_prop": "ExtraValue",
    })
    assert from_dict_doc.title == "Dict Title"
    assert from_dict_doc.category == "Engineering"
    assert from_dict_doc.metadata["extra_prop"] == "ExtraValue"


def test_retrieved_document_model():
    """Tests RetrievedDocument instantiation, serialization, and optional attributes."""
    doc = RetrievedDocument(
        title="Hybrid Search Mechanics",
        content="Reciprocal Rank Fusion merges BM25 and vector scores.",
        category="Search",
        uuid="doc-999",
        score=0.925,
        distance=0.075,
        search_strategy="hybrid",
    )
    assert doc.title == "Hybrid Search Mechanics"
    assert doc.score == 0.925
    assert doc.distance == 0.075

    data_dict = doc.to_dict()
    assert data_dict["uuid"] == "doc-999"
    assert data_dict["search_strategy"] == "hybrid"
    assert data_dict["score"] == 0.925


def test_rag_response_model():
    """Tests RAGResponse model initialization and defaults."""
    resp = RAGResponse(
        question="What is RAG?",
        answer="RAG is Retrieval-Augmented Generation.",
        retrieved_documents=[],
        formatted_prompt="Formatted prompt text",
        system_prompt="System instructions",
        search_strategy="hybrid",
        execution_time_seconds=0.45,
    )
    assert resp.question == "What is RAG?"
    assert resp.answer == "RAG is Retrieval-Augmented Generation."
    assert resp.execution_time_seconds == 0.45
    assert resp.retrieved_documents == []
