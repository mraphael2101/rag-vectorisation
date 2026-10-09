"""Compatibility module forwarding to src.llm.azure."""

from src.llm.azure import AzureAIClient
from src.llm.base import BaseEmbeddingClient, BaseLLMClient

__all__ = ["AzureAIClient", "BaseEmbeddingClient", "BaseLLMClient"]
