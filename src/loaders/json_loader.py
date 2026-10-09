"""JSON file document loader implementation.

Reads JSON arrays of documents from disk, validates schema, and converts
raw items into strongly-typed `Document` domain entities.
"""

import json
import logging
from pathlib import Path
from typing import Any

from src.core.exceptions import DocumentIngestionError
from src.core.models import Document
from src.loaders.base import BaseDocumentLoader

logger = logging.getLogger(__name__)


def load_documents_from_file(file_path: str | Path) -> list[dict[str, Any]]:
    """Loads a JSON array of documents from disk with structural validation.

    Args:
        file_path: Path to the JSON dataset file.

    Returns:
        List of raw document dictionaries.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If JSON is invalid or not a list.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sample dataset file not found at: {path}")

    logger.debug("Reading dataset from %s", path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Dataset root must be a JSON array, got {type(data).__name__}")

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item at index {idx} is not a dictionary.")
        if "title" not in item or "content" not in item:
            raise ValueError(f"Item at index {idx} missing required 'title' or 'content' keys.")

    return data


class JSONDocumentLoader(BaseDocumentLoader):
    """Loads documents from a JSON file into Document domain objects."""

    def __init__(self, file_path: str | Path) -> None:
        """Initializes the loader with a file path."""
        self.file_path = Path(file_path)

    def load(self) -> list[Document]:
        """Loads and parses JSON items into Document domain objects.

        Returns:
            List of parsed Document objects.

        Raises:
            DocumentIngestionError: If parsing or file access fails.
        """
        try:
            raw_docs = load_documents_from_file(self.file_path)
            documents = [Document.from_dict(d) for d in raw_docs]
            logger.info("Loaded %d documents from '%s'", len(documents), self.file_path.name)
            return documents
        except Exception as exc:
            if isinstance(exc, (FileNotFoundError, ValueError)):
                raise
            logger.error("Failed to load documents from '%s': %s", self.file_path, exc)
            raise DocumentIngestionError(f"Error loading documents from {self.file_path}: {exc}") from exc
