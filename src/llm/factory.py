"""Factory for instantiating LLM and Embedding clients."""

import logging
from typing import Optional

from src.core.config import AzureAISettings, settings
from src.llm.azure import AzureAIClient
from src.llm.base import BaseEmbeddingClient, BaseLLMClient
from src.llm.mock import MockEmbeddingClient, MockLLMClient

logger = logging.getLogger(__name__)


class LLMClientFactory:
    """Factory creating LLM and embedding client instances according to application configuration."""

    @staticmethod
    def create_llm_client(
        config: Optional[AzureAISettings] = None,
        force_mock: bool = False,
    ) -> BaseLLMClient:
        """Instantiates an LLM client.

        Args:
            config: Azure AI configuration. Defaults to settings.azure.
            force_mock: If True, returns a MockLLMClient for testing.

        Returns:
            Configured BaseLLMClient instance.
        """
        if force_mock:
            logger.info("Factory producing MockLLMClient (force_mock=True)")
            return MockLLMClient()

        cfg = config or settings.azure
        return AzureAIClient(config=cfg)

    @staticmethod
    def create_embedding_client(
        config: Optional[AzureAISettings] = None,
        force_mock: bool = False,
    ) -> BaseEmbeddingClient:
        """Instantiates an Embedding client.

        Args:
            config: Azure AI configuration. Defaults to settings.azure.
            force_mock: If True, returns a MockEmbeddingClient.

        Returns:
            Configured BaseEmbeddingClient instance.
        """
        if force_mock:
            logger.info("Factory producing MockEmbeddingClient (force_mock=True)")
            return MockEmbeddingClient()

        cfg = config or settings.azure
        return AzureAIClient(config=cfg)
