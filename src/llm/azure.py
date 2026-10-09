"""Azure OpenAI and private inference endpoint client implementation.

Provides a robust, decoupled client supporting both API Key and Microsoft Entra ID
(Azure AD) token-based authentication for private Azure LLM instances.
"""

import logging
from typing import Optional, Sequence
import openai
from openai import AzureOpenAI

from src.core.config import AzureAISettings, settings
from src.core.exceptions import LLMClientError
from src.llm.base import BaseEmbeddingClient, BaseLLMClient

logger = logging.getLogger(__name__)


class AzureAIClient(BaseLLMClient, BaseEmbeddingClient):
    """Client for private Azure OpenAI chat and embedding deployments."""

    def __init__(
        self,
        config: Optional[AzureAISettings] = None,
        custom_client: Optional[AzureOpenAI] = None,
    ) -> None:
        """Initializes the Azure AI client.

        Args:
            config: Configuration settings. Defaults to application settings.
            custom_client: Optional pre-configured AzureOpenAI client (e.g. for testing/mocking).
        """
        self.config = config or settings.azure
        self._custom_client = custom_client
        self._client: Optional[AzureOpenAI] = None

    @property
    def client(self) -> AzureOpenAI:
        """Instantiates or returns the cached AzureOpenAI client."""
        if self._custom_client is not None:
            return self._custom_client

        if self._client is not None:
            return self._client

        if not self.config.endpoint:
            raise LLMClientError(
                "AZURE_OPENAI_ENDPOINT is not configured. Please set it in your .env file."
            )

        logger.info(
            "Initializing AzureOpenAI client (Endpoint: %s, Auth: %s, Deployment: %s)",
            self.config.endpoint,
            self.config.auth_type,
            self.config.deployment_name,
        )

        try:
            if self.config.auth_type in ("azure_ad", "entra_id", "token"):
                from azure.identity import DefaultAzureCredential, get_bearer_token_provider

                logger.info("Using Microsoft Entra ID token provider for authentication...")
                credential = DefaultAzureCredential()
                token_provider = get_bearer_token_provider(
                    credential,
                    "https://cognitiveservices.azure.com/.default",
                )
                self._client = AzureOpenAI(
                    azure_endpoint=self.config.endpoint,
                    azure_ad_token_provider=token_provider,
                    api_version=self.config.api_version,
                )
            else:
                # Default: API Key authentication
                if not self.config.api_key:
                    logger.warning("No AZURE_OPENAI_API_KEY provided. Client will fallback to simulation unless mocked.")
                self._client = AzureOpenAI(
                    azure_endpoint=self.config.endpoint,
                    api_key=self.config.api_key,
                    api_version=self.config.api_version,
                )

            return self._client
        except Exception as exc:
            logger.error("Failed to initialize AzureOpenAI client: %s", exc)
            raise LLMClientError(f"Azure client initialization failed: {exc}") from exc

    def is_configured(self) -> bool:
        """Returns True if valid non-placeholder Azure settings are present."""
        return self.config.is_configured

    def generate_chat_completion(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> str:
        """Sends a chat completion request to the private Azure LLM deployment.

        Args:
            messages: List of message dicts (e.g., [{'role': 'system', 'content': '...'}]).
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in generated completion.

        Returns:
            The text response from the LLM.

        Raises:
            LLMClientError: If the remote API call fails.
        """
        if not self.is_configured():
            logger.warning(
                "Azure OpenAI is not configured with live credentials. "
                "Returning simulation fallback message."
            )
            return (
                "[MOCK RESPONSE - Live Azure endpoint not configured]\n"
                "To connect to your private Azure LLM, configure AZURE_OPENAI_ENDPOINT and "
                "AZURE_OPENAI_API_KEY in your .env file.\n\n"
                "Simulated answer: Based on the retrieved context, RAG retrieves relevant domain documents "
                "from Weaviate and augments the LLM prompt to ground model responses."
            )

        logger.info(
            "Sending chat completion to Azure LLM (deployment: %s, temperature: %.2f)...",
            self.config.deployment_name,
            temperature,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.config.deployment_name,
                messages=list(messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            logger.info("Received response from Azure LLM (%d chars)", len(content))
            return content
        except Exception as exc:
            logger.error("Azure LLM chat completion request failed: %s", exc)
            raise LLMClientError(f"Azure chat completion failed: {exc}") from exc

    def generate_embedding(self, text: str) -> list[float]:
        """Generates a dense vector embedding using Azure OpenAI embeddings.

        Args:
            text: Text to vectorize.

        Returns:
            Float vector embedding.
        """
        embedding_model = self.config.embedding_deployment or "text-embedding-3-small"
        if not self.is_configured():
            logger.debug("Azure not configured. Returning zero vector for embedding simulation.")
            return [0.0] * 1536

        logger.debug("Generating embedding for text using model '%s'...", embedding_model)
        try:
            clean_text = text.replace("\n", " ").strip()
            response = self.client.embeddings.create(
                input=[clean_text],
                model=embedding_model,
            )
            return response.data[0].embedding
        except Exception as exc:
            logger.error("Failed to generate embedding from Azure: %s", exc)
            raise LLMClientError(f"Azure embedding generation failed: {exc}") from exc
