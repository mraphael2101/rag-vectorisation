"""Unit tests for CollectionManager schema operations."""

from unittest.mock import MagicMock
import pytest

from src.core.exceptions import CollectionError
from src.database.collection import CollectionManager


def test_collection_exists():
    """Tests checking if a collection exists."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True

    manager = CollectionManager(mock_client)
    assert manager.exists("TestCollection") is True
    mock_client.collections.exists.assert_called_once_with("TestCollection")


def test_collection_exists_error_raises_collection_error():
    """Tests exception wrapping in exists()."""
    mock_client = MagicMock()
    mock_client.collections.exists.side_effect = Exception("Cluster error")

    manager = CollectionManager(mock_client)
    with pytest.raises(CollectionError):
        manager.exists("TestCollection")


def test_create_collection_when_new():
    """Tests creating a collection when it doesn't already exist."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = False
    mock_collection = MagicMock()
    mock_client.collections.create.return_value = mock_collection

    manager = CollectionManager(mock_client)
    col = manager.create_article_collection("TechnicalArticle")

    assert col == mock_collection
    mock_client.collections.create.assert_called_once()
    call_kwargs = mock_client.collections.create.call_args.kwargs
    assert call_kwargs["name"] == "TechnicalArticle"
    assert len(call_kwargs["properties"]) == 3


def test_create_collection_when_exists_no_recreate():
    """Tests reusing an existing collection when force_recreate is False."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_collection = MagicMock()
    mock_client.collections.get.return_value = mock_collection

    manager = CollectionManager(mock_client)
    col = manager.create_article_collection("TechnicalArticle", force_recreate=False)

    assert col == mock_collection
    mock_client.collections.create.assert_not_called()
    mock_client.collections.get.assert_called_once_with("TechnicalArticle")


def test_create_collection_force_recreate():
    """Tests dropping and recreating a collection when force_recreate is True."""
    mock_client = MagicMock()
    mock_client.collections.exists.side_effect = [True, True]
    mock_collection = MagicMock()
    mock_client.collections.create.return_value = mock_collection

    manager = CollectionManager(mock_client)
    col = manager.create_article_collection("TechnicalArticle", force_recreate=True)

    assert col == mock_collection
    mock_client.collections.delete.assert_called_once_with("TechnicalArticle")
    mock_client.collections.create.assert_called_once()


def test_delete_collection():
    """Tests deleting an existing collection."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True

    manager = CollectionManager(mock_client)
    result = manager.delete_collection("OldCollection")
    assert result is True
    mock_client.collections.delete.assert_called_once_with("OldCollection")


def test_delete_collection_when_not_exists():
    """Tests deleting a non-existent collection returns False."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = False

    manager = CollectionManager(mock_client)
    result = manager.delete_collection("NonExistent")
    assert result is False
    mock_client.collections.delete.assert_not_called()


def test_get_document_count():
    """Tests document counting on collection."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_collection = MagicMock()
    mock_aggregate = MagicMock()
    mock_aggregate.total_count = 42
    mock_collection.aggregate.over_all.return_value = mock_aggregate
    mock_client.collections.get.return_value = mock_collection

    manager = CollectionManager(mock_client)
    count = manager.get_document_count("TechnicalArticle")
    assert count == 42
