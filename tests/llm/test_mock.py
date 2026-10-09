"""Unit tests for MockLLMClient and MockEmbeddingClient."""

import pytest

from src.llm.base import BaseEmbeddingClient, BaseLLMClient
from src.llm.mock import MockEmbeddingClient, MockLLMClient


def test_mock_llm_client():
    """Tests MockLLMClient execution, configuration flag, and call tracking."""
    client = MockLLMClient(response_text="Custom mock response")
    assert isinstance(client, BaseLLMClient)
    assert client.is_configured() is True
    assert len(client.call_history) == 0

    messages = [{"role": "user", "content": "Explain embeddings"}]
    response = client.generate_chat_completion(messages=messages, temperature=0.5)

    assert response == "Custom mock response"
    assert len(client.call_history) == 1
    assert client.call_history[0]["messages"] == messages
    assert client.call_history[0]["temperature"] == 0.5


def test_mock_embedding_client():
    """Tests MockEmbeddingClient vector generation and dimensions."""
    client = MockEmbeddingClient(vector_dimension=1536)
    assert isinstance(client, BaseEmbeddingClient)

    vec = client.generate_embedding("Test phrase")
    assert len(vec) == 1536
    assert all(isinstance(x, float) for x in vec)

    # Determinism / hash test
    vec2 = client.generate_embedding("Test phrase")
    assert vec == vec2
