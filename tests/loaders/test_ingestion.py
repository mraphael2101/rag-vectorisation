"""Unit tests for DocumentIngestor and batch ingestion operations."""

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from src.core.exceptions import DocumentIngestionError
from src.core.models import Document
from src.loaders.ingestion import DataLoader, DocumentIngestor


def test_insert_documents():
    """Tests batch inserting documents via DocumentIngestor."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_insert_result = MagicMock()
    mock_insert_result.has_errors = False
    mock_collection.data.insert_many.return_value = mock_insert_result
    mock_client.collections.get.return_value = mock_collection

    ingestor = DocumentIngestor(mock_client)
    docs = [
        Document(title="Title 1", content="Body 1", category="Cat 1"),
        Document(title="Title 2", content="Body 2", category="Cat 2"),
    ]

    inserted = ingestor.insert_documents("TechnicalArticle", docs)
    assert inserted == 2
    mock_collection.data.insert_many.assert_called_once()


def test_insert_documents_with_dicts_and_embeddings():
    """Tests batch insertion with raw dicts and embedding generator callback."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_insert_result = MagicMock()
    mock_insert_result.has_errors = False
    mock_collection.data.insert_many.return_value = mock_insert_result
    mock_client.collections.get.return_value = mock_collection

    ingestor = DocumentIngestor(mock_client)
    docs = [
        {"title": "Dict Doc", "content": "Dict Content", "category": "Tech"}
    ]
    mock_embedding_gen = MagicMock(return_value=[0.1, 0.2, 0.3])

    inserted = ingestor.insert_documents(
        "TechnicalArticle",
        docs,
        embedding_generator=mock_embedding_gen,
    )
    assert inserted == 1
    mock_embedding_gen.assert_called_once_with("Dict Doc\n\nDict Content")
    mock_collection.data.insert_many.assert_called_once()


def test_insert_documents_error_raises_document_ingestion_error():
    """Tests error handling during batch insert."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_collection.data.insert_many.side_effect = Exception("Write failure")
    mock_client.collections.get.return_value = mock_collection

    ingestor = DocumentIngestor(mock_client)
    with pytest.raises(DocumentIngestionError):
        ingestor.insert_documents("TechnicalArticle", [{"title": "T", "content": "C", "category": "K"}])


def test_populate_if_empty_when_already_populated():
    """Tests populate_if_empty skips insertion when documents already exist."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_collection = MagicMock()
    mock_aggregate = MagicMock()
    mock_aggregate.total_count = 5
    mock_collection.aggregate.over_all.return_value = mock_aggregate
    mock_client.collections.get.return_value = mock_collection

    ingestor = DocumentIngestor(mock_client)
    inserted = ingestor.populate_if_empty("TechnicalArticle", "dummy_path.json")
    assert inserted == 0


def test_data_loader_backward_compatible_alias():
    """Validates DataLoader alias matches DocumentIngestor."""
    assert DataLoader is DocumentIngestor
