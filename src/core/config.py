"""Configuration management module for RAG Fundamentals.

Loads environment variables and exposes strongly-typed settings objects
for Weaviate, Azure AI, and pipeline behavior.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Automatically load environment variables from .env file in project root if present
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=_env_path)


@dataclass
class WeaviateSettings:
    """Connection parameters for the local or remote Weaviate instance."""
    host: str = field(default_factory=lambda: os.getenv("WEAVIATE_HOST", "localhost"))
    http_port: int = field(default_factory=lambda: int(os.getenv("WEAVIATE_HTTP_PORT", "8080")))
    grpc_port: int = field(default_factory=lambda: int(os.getenv("WEAVIATE_GRPC_PORT", "50051")))
    api_key: str | None = field(default_factory=lambda: os.getenv("WEAVIATE_API_KEY") or None)
    collection_name: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_COLLECTION_NAME", "TechnicalArticle")
    )


@dataclass
class AzureAISettings:
    """Settings and credentials for the Azure-hosted private LLM / inference endpoint."""
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", "").strip())
    api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", "").strip())
    deployment_name: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini").strip()
    )
    api_version: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01").strip()
    )
    embedding_deployment: str | None = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small").strip() or None
    )
    auth_type: str = field(
        default_factory=lambda: os.getenv("AZURE_AUTH_TYPE", "api_key").lower().strip()
    )

    @property
    def is_configured(self) -> bool:
        """Checks if minimum configuration for Azure OpenAI is present."""
        if not self.endpoint or self.endpoint.startswith("https://your-resource-name"):
            return False
        if self.auth_type == "api_key" and (not self.api_key or self.api_key == "your-azure-api-key-here"):
            return False
        return True


@dataclass
class AppSettings:
    """Main application configuration aggregating all sub-settings."""
    weaviate: WeaviateSettings = field(default_factory=WeaviateSettings)
    azure: AzureAISettings = field(default_factory=AzureAISettings)
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K_RETRIEVAL", "3")))
    default_search_type: str = field(default_factory=lambda: os.getenv("DEFAULT_SEARCH_TYPE", "hybrid"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    sample_data_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "data" / "sample_documents.json"
    )


def setup_logging(level: str = "INFO") -> None:
    """Configures structured, clean logging for the application."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


# Singleton settings instance for convenience
settings = AppSettings()
