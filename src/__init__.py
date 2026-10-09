"""RAG Fundamentals Package.

An educational, object-oriented framework demonstrating Retrieval-Augmented Generation (RAG)
using Weaviate as the vector database and private Azure-hosted LLMs.
"""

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
from src.database.client import WeaviateClientManager, create_weaviate_client, get_weaviate_client, is_weaviate_alive
from src.database.collection import CollectionManager
from src.database.retriever import BaseRetriever, Retriever, WeaviateRetriever
from src.database.strategies import (
    BM25SearchStrategy,
    BaseSearchStrategy,
    FetchAllStrategy,
    HybridSearchStrategy,
    NearTextSearchStrategy,
    VectorSearchStrategy,
)
from src.llm.azure import AzureAIClient
from src.llm.base import BaseEmbeddingClient, BaseLLMClient
from src.llm.factory import LLMClientFactory
from src.llm.mock import MockEmbeddingClient, MockLLMClient
from src.loaders.base import BaseDocumentLoader
from src.loaders.ingestion import DataLoader, DocumentIngestor
from src.loaders.json_loader import JSONDocumentLoader, load_documents_from_file
from src.rag.pipeline import RAGApplication
from src.rag.prompt import DEFAULT_SYSTEM_PROMPT, ContextFormatter, PromptBuilder
from src.rag.service import RAGService

__version__ = "0.2.0"

__all__ = [
    # Core & Models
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
    # Database
    "BM25SearchStrategy",
    "BaseRetriever",
    "BaseSearchStrategy",
    "CollectionManager",
    "FetchAllStrategy",
    "HybridSearchStrategy",
    "NearTextSearchStrategy",
    "Retriever",
    "VectorSearchStrategy",
    "WeaviateClientManager",
    "WeaviateRetriever",
    "create_weaviate_client",
    "get_weaviate_client",
    "is_weaviate_alive",
    # LLM
    "AzureAIClient",
    "BaseEmbeddingClient",
    "BaseLLMClient",
    "LLMClientFactory",
    "MockEmbeddingClient",
    "MockLLMClient",
    # Loaders
    "BaseDocumentLoader",
    "DataLoader",
    "DocumentIngestor",
    "JSONDocumentLoader",
    "load_documents_from_file",
    # RAG
    "ContextFormatter",
    "DEFAULT_SYSTEM_PROMPT",
    "PromptBuilder",
    "RAGApplication",
    "RAGService",
]
