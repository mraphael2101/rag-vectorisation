"""Document ingestion service for Weaviate.

Handles transforming domain `Document` instances into Weaviate `DataObject` records,
generating vector embeddings when requested, and managing idempotent collection population.
"""

import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import weaviate
from weaviate.classes.data import DataObject
from weaviate.client import WeaviateClient

from src.core.exceptions import DocumentIngestionError
from src.core.models import Document
from src.database.collection import CollectionManager
from src.loaders.json_loader import JSONDocumentLoader, load_documents_from_file

logger = logging.getLogger(__name__)


class DocumentIngestor:
    """Manages document batch ingestion and sample dataset loading in Weaviate."""

    def __init__(self, client: WeaviateClient) -> None:
        """Initializes the ingestion service with an active Weaviate client."""
        self.client = client
        self.collection_manager = CollectionManager(client)

    def insert_documents(
        self,
        collection_name: str,
        documents: Sequence[Document | dict[str, Any]],
        embedding_generator: Optional[Callable[[str], list[float]]] = None,
    ) -> int:
        """Inserts a batch of documents into the specified collection.

        Args:
            collection_name: Target collection name.
            documents: List of Document models or dictionaries.
            embedding_generator: Optional callable mapping text to a vector embedding.

        Returns:
            Number of successfully inserted documents.
        """
        collection = self.client.collections.get(collection_name)
        data_objects: list[DataObject] = []

        logger.info("Preparing %d documents for insertion into '%s'...", len(documents), collection_name)

        for item in documents:
            doc = item if isinstance(item, Document) else Document.from_dict(item)
            properties = doc.to_properties()

            vector: Optional[list[float]] = doc.vector
            if vector is None and embedding_generator is not None:
                text_to_embed = f"{doc.title}\n\n{doc.content}"
                try:
                    vector = embedding_generator(text_to_embed)
                except Exception as exc:
                    logger.warning("Failed to generate embedding for '%s': %s", doc.title, exc)

            data_objects.append(DataObject(properties=properties, vector=vector))

        try:
            insert_result = collection.data.insert_many(data_objects)
            if insert_result.has_errors:
                logger.error("Errors occurred during batch insertion: %s", insert_result.errors)
                inserted_count = len(documents) - len(insert_result.errors)
            else:
                inserted_count = len(documents)

            logger.info("Successfully inserted %d documents into '%s'.", inserted_count, collection_name)
            return inserted_count
        except Exception as exc:
            logger.error("Failed to insert documents into '%s': %s", collection_name, exc)
            raise DocumentIngestionError(f"Batch insertion failed for collection '{collection_name}': {exc}") from exc

    def populate_if_empty(
        self,
        collection_name: str,
        sample_file_path: str | Path,
        embedding_generator: Optional[Callable[[str], list[float]]] = None,
    ) -> int:
        """Checks if the collection contains data; if empty, loads and inserts sample data.

        Args:
            collection_name: Target collection name.
            sample_file_path: Path to the sample JSON dataset.
            embedding_generator: Optional embedding generator callable.

        Returns:
            Number of documents inserted (0 if already populated).
        """
        current_count = self.collection_manager.get_document_count(collection_name)
        if current_count > 0:
            logger.info(
                "Collection '%s' already contains %d documents. Skipping initial population.",
                collection_name,
                current_count,
            )
            return 0

        logger.info("Collection '%s' is empty. Loading sample data...", collection_name)
        loader = JSONDocumentLoader(sample_file_path)
        docs = loader.load()
        return self.insert_documents(
            collection_name=collection_name,
            documents=docs,
            embedding_generator=embedding_generator,
        )


# Backward-compatible alias
DataLoader = DocumentIngestor
