"""Domain exception hierarchy for RAG Fundamentals.

Provides a unified exception model enabling structured error classification,
logging, and graceful failure handling across all system layers.
"""


class RAGException(Exception):
    """Base exception for all domain-specific errors in the RAG pipeline."""


class ConfigurationError(RAGException):
    """Raised when environment or runtime configuration is invalid or missing."""


class DatabaseConnectionError(RAGException):
    """Raised when connection to Weaviate fails or the cluster is not healthy."""


class CollectionError(RAGException):
    """Raised when collection schema creation, lookup, or deletion fails."""


class DocumentIngestionError(RAGException):
    """Raised when document loading, parsing, or batch indexing fails."""


class RetrievalError(RAGException):
    """Raised when search execution against the vector database fails."""


class LLMClientError(RAGException):
    """Raised when LLM completion or embedding generation fails."""
