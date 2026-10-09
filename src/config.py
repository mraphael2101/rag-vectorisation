"""Compatibility module forwarding to src.core.config."""

from src.core.config import (
    AppSettings,
    AzureAISettings,
    WeaviateSettings,
    settings,
    setup_logging,
)

__all__ = [
    "AppSettings",
    "AzureAISettings",
    "WeaviateSettings",
    "settings",
    "setup_logging",
]
