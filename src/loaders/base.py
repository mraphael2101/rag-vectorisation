"""Abstract base class for document loaders."""

from abc import ABC, abstractmethod
from pathlib import Path
from src.core.models import Document


class BaseDocumentLoader(ABC):
    """Abstract interface for loading documents from various data sources."""

    @abstractmethod
    def load(self) -> list[Document]:
        """Loads and returns a list of Document domain objects."""
