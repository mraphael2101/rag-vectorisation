"""Mock LLM and Embedding client implementations for unit testing and offline development."""

from typing import Optional, Sequence
from src.llm.base import BaseEmbeddingClient, BaseLLMClient


class MockLLMClient(BaseLLMClient):
    """Deterministic mock LLM client for testing RAG flows without external API calls."""

    def __init__(self, response_text: str = "This is a deterministic mock answer grounded in context.") -> None:
        self.response_text = response_text
        self.call_history: list[dict] = []

    def is_configured(self) -> bool:
        return True

    def generate_chat_completion(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> str:
        self.call_history.append({
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
        return self.response_text


class MockEmbeddingClient(BaseEmbeddingClient):
    """Deterministic mock embedding client returning fixed-dimension vectors."""

    def __init__(self, vector_dimension: int = 1536) -> None:
        self.vector_dimension = vector_dimension
        self.call_history: list[str] = []

    def is_configured(self) -> bool:
        return True

    def generate_embedding(self, text: str) -> list[float]:
        self.call_history.append(text)
        # Generate deterministic pseudo-vector based on string length and hashing
        val = (len(text) % 100) / 100.0
        return [val] * self.vector_dimension
