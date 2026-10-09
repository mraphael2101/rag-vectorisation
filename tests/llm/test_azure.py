"""Unit tests for AzureAIClient and authentication flows."""

from unittest.mock import MagicMock
import pytest

from src.core.config import AzureAISettings
from src.llm.azure import AzureAIClient


def test_azure_client_unconfigured_fallback():
    """Tests simulation message when Azure credentials are unconfigured."""
    unconfigured_config = AzureAISettings(
        endpoint="https://your-resource-name.openai.azure.com/",
        api_key="your-azure-api-key-here",
    )
    client = AzureAIClient(config=unconfigured_config)
    assert not client.is_configured()

    response = client.generate_chat_completion(
        messages=[{"role": "user", "content": "What is RAG?"}]
    )
    assert "[MOCK RESPONSE" in response
    assert "Simulated answer" in response


def test_azure_client_unconfigured_embedding_fallback():
    """Tests unconfigured embedding generation returns 1536-dim vector."""
    unconfigured_config = AzureAISettings(
        endpoint="https://your-resource-name.openai.azure.com/",
        api_key="your-azure-api-key-here",
    )
    client = AzureAIClient(config=unconfigured_config)
    vec = client.generate_embedding("Test unconfigured text")
    assert len(vec) == 1536
    assert isinstance(vec[0], float)


def test_azure_client_chat_completion_with_custom_client():
    """Tests chat completion when custom/mock AzureOpenAI client is injected."""
    mock_openai = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "RAG combines retrieval with LLM generation."
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_openai.chat.completions.create.return_value = mock_response

    configured_config = AzureAISettings(
        endpoint="https://my-resource.openai.azure.com/",
        api_key="real-key-123",
    )
    client = AzureAIClient(config=configured_config, custom_client=mock_openai)
    assert client.is_configured()

    answer = client.generate_chat_completion(
        messages=[{"role": "user", "content": "What is RAG?"}],
        temperature=0.2,
    )
    assert answer == "RAG combines retrieval with LLM generation."
    mock_openai.chat.completions.create.assert_called_once()


def test_azure_client_generate_embedding_with_custom_client():
    """Tests embeddings generation with injected client."""
    mock_openai = MagicMock()
    mock_item = MagicMock()
    mock_item.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_response = MagicMock()
    mock_response.data = [mock_item]
    mock_openai.embeddings.create.return_value = mock_response

    configured_config = AzureAISettings(
        endpoint="https://my-resource.openai.azure.com/",
        api_key="real-key-123",
        embedding_deployment="text-embedding-3-small",
    )
    client = AzureAIClient(config=configured_config, custom_client=mock_openai)
    vec = client.generate_embedding("Test text")
    assert vec == [0.1, 0.2, 0.3, 0.4]
    mock_openai.embeddings.create.assert_called_once()
