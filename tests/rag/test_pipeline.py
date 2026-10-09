"""Unit tests for RAGApplication facade and end-to-end pipeline execution."""

from unittest.mock import MagicMock, patch
import pytest

from src.core.config import AppSettings
from src.core.models import RAGResponse, RetrievedDocument
from src.llm.base import BaseLLMClient
from src.llm.mock import MockLLMClient
from src.rag.pipeline import RAGApplication


def test_rag_application_initialization():
    """Tests RAGApplication object-oriented pipeline initialization."""
    mock_llm = MockLLMClient(response_text="Custom mock response")
    app = RAGApplication(llm_client=mock_llm)
    assert isinstance(app.llm_client, BaseLLMClient)
    assert app.settings.weaviate.collection_name == "TechnicalArticle"


def test_rag_application_run_pipeline_end_to_end():
    """Tests RAGApplication.run_pipeline complete execution with mocked Weaviate and LLM."""
    mock_llm = MockLLMClient(response_text="RAG combines retrieval with generative models.")
    app = RAGApplication(llm_client=mock_llm)

    with patch.object(app.client_manager, "connect") as mock_connect, \
         patch.object(app.client_manager, "get_version", return_value="1.27.0"), \
         patch("src.rag.pipeline.CollectionManager") as mock_col_mgr_cls, \
         patch("src.rag.pipeline.DocumentIngestor") as mock_ingestor_cls, \
         patch("src.rag.pipeline.WeaviateRetriever") as mock_retriever_cls:

        mock_client = MagicMock()
        mock_connect.return_value = mock_client

        mock_col_mgr = MagicMock()
        mock_col = MagicMock()
        mock_col.name = "TechnicalArticle"
        mock_col_mgr.create_article_collection.return_value = mock_col
        mock_col_mgr.get_document_count.return_value = 5
        mock_col_mgr_cls.return_value = mock_col_mgr

        mock_ingestor = MagicMock()
        mock_ingestor.populate_if_empty.return_value = 0
        mock_ingestor_cls.return_value = mock_ingestor

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            RetrievedDocument(
                title="RAG Overview",
                content="Retrieval-Augmented Generation",
                category="AI",
                uuid="u-1",
                score=0.95,
                search_strategy="hybrid",
            )
        ]
        mock_retriever_cls.return_value = mock_retriever

        result = app.run_pipeline(
            question="What is RAG?",
            search_type="hybrid",
            top_k=2,
            force_recreate=False,
        )

        assert isinstance(result, RAGResponse)
        assert result.question == "What is RAG?"
        assert result.answer == "RAG combines retrieval with generative models."
        assert len(result.retrieved_documents) == 1
        assert result.search_strategy == "hybrid"
