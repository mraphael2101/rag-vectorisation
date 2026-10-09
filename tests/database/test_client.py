"""Unit tests for WeaviateClientManager and connection helper functions."""

from unittest.mock import MagicMock, patch
import pytest

from src.core.config import WeaviateSettings
from src.core.exceptions import DatabaseConnectionError
from src.database.client import (
    WeaviateClientManager,
    create_weaviate_client,
    get_weaviate_client,
    is_weaviate_alive,
)


def test_weaviate_client_manager_lifecycle():
    """Tests WeaviateClientManager connect, close, and context manager protocol."""
    manager = WeaviateClientManager(
        WeaviateSettings(host="127.0.0.1", http_port=8080, grpc_port=50051)
    )

    with patch("weaviate.connect_to_local") as mock_connect:
        mock_client = MagicMock()
        mock_client.is_connected.return_value = True
        mock_client.is_ready.return_value = True
        mock_client.get_meta.return_value = {"version": "1.27.0"}
        mock_connect.return_value = mock_client

        with manager as client:
            assert client == mock_client
            assert manager.is_healthy() is True
            assert manager.get_version() == "1.27.0"

        mock_client.close.assert_called_once()


def test_weaviate_client_manager_connection_error():
    """Tests raising DatabaseConnectionError when connection fails."""
    manager = WeaviateClientManager()

    with patch("weaviate.connect_to_local", side_effect=Exception("Connection refused")):
        with pytest.raises(DatabaseConnectionError):
            manager.connect()


def test_weaviate_helpers():
    """Tests convenience helper functions: create_weaviate_client, get_weaviate_client, is_weaviate_alive."""
    with patch("weaviate.connect_to_local") as mock_connect:
        mock_client = MagicMock()
        mock_client.is_connected.return_value = True
        mock_client.is_ready.return_value = True
        mock_connect.return_value = mock_client

        # create_weaviate_client
        client = create_weaviate_client()
        assert client == mock_client

        # get_weaviate_client context manager
        with get_weaviate_client() as ctx_client:
            assert ctx_client == mock_client

        # is_weaviate_alive
        assert is_weaviate_alive() is True
