"""Unit tests for LLMClientFactory instantiation patterns."""

import pytest

from src.core.config import AzureAISettings
from src.llm.azure import AzureAIClient
from src.llm.base import BaseEmbeddingClient, BaseLLMClient
from src.llm.factory import LLMClientFactory
from src.llm.mock import MockEmbeddingClient, MockLLMClient


def test_factory_create_mock_clients():
    """Tests LLMClientFactory with force_mock=True."""
    mock_llm = LLMClientFactory.create_llm_client(force_mock=True)
    assert isinstance(mock_llm, BaseLLMClient)
    assert isinstance(mock_llm, MockLLMClient)
    assert mock_llm.is_configured() is True

    mock_emb = LLMClientFactory.create_embedding_client(force_mock=True)
    assert isinstance(mock_emb, BaseEmbeddingClient)
    assert isinstance(mock_emb, MockEmbeddingClient)


def test_factory_create_standard_clients():
    """Tests LLMClientFactory instantiating AzureAIClient from configuration."""
    cfg = AzureAISettings(
        endpoint="https://example.openai.azure.com/",
        api_key="test-key",
    )
    llm = LLMClientFactory.create_llm_client(config=cfg, force_mock=False)
    assert isinstance(llm, AzureAIClient)

    emb = LLMClientFactory.create_embedding_client(config=cfg, force_mock=False)
    assert isinstance(emb, AzureAIClient)
