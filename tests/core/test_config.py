"""Unit tests for configuration dataclasses and logging initialization."""

from unittest.mock import patch
import pytest

from src.core.config import AppSettings, AzureAISettings, WeaviateSettings, setup_logging


def test_default_settings():
    """Validates default settings when no environment variables are set."""
    settings = AppSettings()
    assert settings.weaviate.host == "localhost"
    assert settings.weaviate.http_port == 8080
    assert settings.weaviate.grpc_port == 50051
    assert settings.weaviate.collection_name == "TechnicalArticle"
    assert settings.top_k == 3
    assert settings.default_search_type == "hybrid"


def test_azure_is_configured():
    """Tests AzureAISettings.is_configured detection logic."""
    unconfigured = AzureAISettings(
        endpoint="https://your-resource-name.openai.azure.com/",
        api_key="your-azure-api-key-here",
    )
    assert not unconfigured.is_configured

    empty = AzureAISettings(endpoint="", api_key="")
    assert not empty.is_configured

    configured_key = AzureAISettings(
        endpoint="https://my-prod-openai.openai.azure.com/",
        api_key="secret-key-12345",
        auth_type="api_key",
    )
    assert configured_key.is_configured

    configured_ad = AzureAISettings(
        endpoint="https://my-prod-openai.openai.azure.com/",
        auth_type="azure_ad",
    )
    assert configured_ad.is_configured


def test_custom_weaviate_settings():
    """Tests custom parameter instantiation for WeaviateSettings."""
    custom_ws = WeaviateSettings(
        host="10.0.0.5",
        http_port=8081,
        grpc_port=50052,
        collection_name="CustomCollection",
    )
    assert custom_ws.host == "10.0.0.5"
    assert custom_ws.http_port == 8081
    assert custom_ws.grpc_port == 50052
    assert custom_ws.collection_name == "CustomCollection"


def test_setup_logging():
    """Tests logging setup without exception across different log levels."""
    setup_logging("DEBUG")
    setup_logging("INFO")
    setup_logging("WARNING")
