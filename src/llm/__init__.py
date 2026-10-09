"""LLM package providing decoupled interfaces, Azure OpenAI implementations, and mocks."""

from src.llm.azure import AzureAIClient
from src.llm.base import BaseEmbeddingClient, BaseLLMClient
from src.llm.factory import LLMClientFactory
from src.llm.mock import MockEmbeddingClient, MockLLMClient

__all__ = [
    "AzureAIClient",
    "BaseEmbeddingClient",
    "BaseLLMClient",
    "LLMClientFactory",
    "MockEmbeddingClient",
    "MockLLMClient",
]
