"""Unit tests for RAGService coordination and answer flow."""

from unittest.mock import MagicMock
import pytest

from src.core.models import RAGResponse, RetrievedDocument
from src.rag.service import RAGResponse as LegacyRAGResponse, RAGService


def test_format_context_delegation():
    """Tests RAGService.format_context delegating to prompt builder."""
    mock_retriever = MagicMock()
    mock_llm = MagicMock()
    service = RAGService(mock_retriever, mock_llm)

    context = service.format_context([])
    assert context == "No relevant documents found."


def test_rag_service_answer_flow():
    """Tests the full RAGService.answer execution flow."""
    mock_retriever = MagicMock()
    mock_llm = MagicMock()

    mock_docs = [
        RetrievedDocument(
            title="Weaviate DB",
            content="Weaviate is an open-source vector database.",
            category="Database",
            uuid="uuid-1",
            score=0.88,
        )
    ]
    mock_retriever.retrieve.return_value = mock_docs
    mock_llm.generate_chat_completion.return_value = "Weaviate stores vector representations."
    mock_llm.is_configured.return_value = False

    service = RAGService(mock_retriever, mock_llm)
    result: RAGResponse = service.answer(
        question="What is Weaviate?",
        top_k=2,
        search_type="hybrid",
    )

    assert result.question == "What is Weaviate?"
    assert result.answer == "Weaviate stores vector representations."
    assert len(result.retrieved_documents) == 1
    assert result.search_strategy == "hybrid"
    assert result.execution_time_seconds >= 0.0

    mock_retriever.retrieve.assert_called_once_with(
        query="What is Weaviate?",
        limit=2,
        search_type="hybrid",
        embedding_generator=None,
    )
    mock_llm.generate_chat_completion.assert_called_once()
