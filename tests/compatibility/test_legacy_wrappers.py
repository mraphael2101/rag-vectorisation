"""Unit tests verifying that all top-level module wrappers remain 100% backward-compatible."""

import pytest

from src.azure_ai_client import AzureAIClient
from src.collection_manager import CollectionManager
from src.config import AppSettings, AzureAISettings, WeaviateSettings, setup_logging
from src.data_loader import DataLoader, load_documents_from_file
from src.rag_service import RAGResponse, RAGService
from src.retriever import RetrievedDocument, Retriever
from src.weaviate_client import (
    WeaviateClientManager,
    create_weaviate_client,
    get_weaviate_client,
    is_weaviate_alive,
)


def test_legacy_config_exports():
    """Validates that src.config re-exports domain settings correctly."""
    settings = AppSettings()
    assert settings.weaviate.collection_name == "TechnicalArticle"
    assert setup_logging is not None


def test_legacy_database_exports():
    """Validates that src.collection_manager and src.weaviate_client re-export expected classes."""
    assert CollectionManager is not None
    assert WeaviateClientManager is not None
    assert create_weaviate_client is not None
    assert get_weaviate_client is not None
    assert is_weaviate_alive is not None


def test_legacy_retriever_and_loader_exports():
    """Validates that src.retriever and src.data_loader re-export expected classes."""
    assert Retriever is not None
    assert RetrievedDocument is not None
    assert DataLoader is not None
    assert load_documents_from_file is not None


def test_legacy_rag_and_llm_exports():
    """Validates that src.azure_ai_client and src.rag_service re-export expected classes."""
    assert AzureAIClient is not None
    assert RAGService is not None
    assert RAGResponse is not None
