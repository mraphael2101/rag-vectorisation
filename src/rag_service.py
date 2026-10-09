"""Compatibility module forwarding to src.rag."""

from src.core.models import RAGResponse, RetrievedDocument
from src.rag.prompt import DEFAULT_SYSTEM_PROMPT, ContextFormatter, PromptBuilder
from src.rag.service import RAGService

__all__ = [
    "ContextFormatter",
    "DEFAULT_SYSTEM_PROMPT",
    "PromptBuilder",
    "RAGResponse",
    "RAGService",
    "RetrievedDocument",
]
