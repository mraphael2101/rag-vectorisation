"""Core package containing models, configuration, and exception definitions."""

from src.core.config import AppSettings, AzureAISettings, WeaviateSettings, settings, setup_logging
from src.core.exceptions import (
    CollectionError,
    ConfigurationError,
    DatabaseConnectionError,
    DocumentIngestionError,
    LLMClientError,
    RAGException,
    RetrievalError,
)
from src.core.models import (
    Document,
    RAGResponse,
    RetrievedDocument,
    SearchStrategyType,
)

__all__ = [
    "AppSettings",
    "AzureAISettings",
    "CollectionError",
    "ConfigurationError",
    "DatabaseConnectionError",
    "Document",
    "DocumentIngestionError",
    "LLMClientError",
    "RAGException",
    "RAGResponse",
    "RetrievalError",
    "RetrievedDocument",
    "SearchStrategyType",
    "WeaviateSettings",
    "settings",
    "setup_logging",
]
