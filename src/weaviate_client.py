"""Compatibility module forwarding to src.database.client."""

from src.database.client import (
    WeaviateClientManager,
    create_weaviate_client,
    get_weaviate_client,
    is_weaviate_alive,
)

__all__ = [
    "WeaviateClientManager",
    "create_weaviate_client",
    "get_weaviate_client",
    "is_weaviate_alive",
]
