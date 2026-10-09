"""Abstract base classes for Large Language Model and Embedding clients.

Defines standard interfaces for decoupled, polymorphic LLM generation
and vector embedding operations.
"""

from abc import ABC, abstractmethod
from typing import Sequence


class BaseLLMClient(ABC):
    """Abstract interface for text/chat generation clients."""

    @abstractmethod
    def generate_chat_completion(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> str:
        """Generates a text completion from a sequence of chat messages.

        Args:
            messages: List of message dicts (e.g., [{'role': 'user', 'content': '...'}]).
            temperature: Sampling temperature (0.0 deterministic to 1.0 creative).
            max_tokens: Maximum tokens in generated completion.

        Returns:
            The generated response string.
        """

    @abstractmethod
    def is_configured(self) -> bool:
        """Returns True if the client is configured with active credentials."""


class BaseEmbeddingClient(ABC):
    """Abstract interface for vector embedding generation."""

    @abstractmethod
    def generate_embedding(self, text: str) -> list[float]:
        """Generates a dense numerical vector embedding for the given text.

        Args:
            text: Input string to embed.

        Returns:
            List of floats representing the embedding vector.
        """

    @abstractmethod
    def is_configured(self) -> bool:
        """Returns True if the embedding provider is configured."""
