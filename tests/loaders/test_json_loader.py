"""Unit tests for JSONDocumentLoader and disk document reading."""

import json
from pathlib import Path
import pytest

from src.core.models import Document
from src.loaders.base import BaseDocumentLoader
from src.loaders.json_loader import JSONDocumentLoader, load_documents_from_file


def test_load_documents_from_file(tmp_path: Path):
    """Tests loading and validating JSON documents from disk."""
    sample_data = [
        {"title": "Doc 1", "content": "Content 1", "category": "Tech"},
        {"title": "Doc 2", "content": "Content 2", "category": "AI"},
    ]
    file_path = tmp_path / "sample.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(sample_data, f)

    loaded = load_documents_from_file(file_path)
    assert len(loaded) == 2
    assert loaded[0]["title"] == "Doc 1"


def test_load_documents_file_not_found():
    """Tests FileNotFoundError when file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        load_documents_from_file("/non/existent/path.json")


def test_load_documents_invalid_format(tmp_path: Path):
    """Tests ValueError when JSON is not an array."""
    file_path = tmp_path / "invalid.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump({"title": "Not a list"}, f)

    with pytest.raises(ValueError):
        load_documents_from_file(file_path)


def test_json_document_loader_class(tmp_path: Path):
    """Tests JSONDocumentLoader implementing BaseDocumentLoader returning domain Document objects."""
    sample_file = tmp_path / "test_docs.json"
    sample_file.write_text(
        '[{"title": "Doc A", "content": "Text A", "category": "Cat A"}]',
        encoding="utf-8",
    )
    loader: BaseDocumentLoader = JSONDocumentLoader(sample_file)
    docs = loader.load()
    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].title == "Doc A"
    assert docs[0].content == "Text A"
    assert docs[0].category == "Cat A"
