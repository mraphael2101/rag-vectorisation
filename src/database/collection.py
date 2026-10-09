"""Weaviate collection management module.

Handles collection creation, schema configuration, indexing properties,
and lifecycle operations using the Weaviate v4 Python API.
"""

import logging
from typing import Optional
from weaviate.classes.config import Configure, DataType, Property
from weaviate.client import WeaviateClient
from weaviate.collections import Collection

from src.core.exceptions import CollectionError

logger = logging.getLogger(__name__)


class CollectionManager:
    """Manages Weaviate collections, schema definitions, and index properties."""

    def __init__(self, client: WeaviateClient) -> None:
        """Initializes the collection manager with an active Weaviate client."""
        self.client = client

    def exists(self, collection_name: str) -> bool:
        """Checks if a collection exists in Weaviate.

        Args:
            collection_name: Name of the collection.

        Returns:
            True if collection exists, False otherwise.
        """
        try:
            return self.client.collections.exists(collection_name)
        except Exception as exc:
            logger.error("Error checking existence for collection '%s': %s", collection_name, exc)
            raise CollectionError(f"Failed to check existence for '{collection_name}': {exc}") from exc

    def get_collection(self, collection_name: str) -> Collection:
        """Retrieves an existing collection handle.

        Args:
            collection_name: Name of the collection.

        Returns:
            Collection handle.
        """
        return self.client.collections.get(collection_name)

    def list_collections(self) -> list[str]:
        """Lists all existing collection names in Weaviate."""
        try:
            collections_dict = self.client.collections.list_all(simple=True)
            return list(collections_dict.keys())
        except Exception as exc:
            logger.error("Failed to list collections: %s", exc)
            raise CollectionError(f"Failed to list collections: {exc}") from exc

    def delete_collection(self, collection_name: str) -> bool:
        """Deletes a collection and all its indexed objects.

        Args:
            collection_name: Name of the collection to delete.

        Returns:
            True if deleted or did not exist.
        """
        try:
            if self.exists(collection_name):
                self.client.collections.delete(collection_name)
                logger.info("Deleted collection '%s'", collection_name)
                return True
            logger.info("Collection '%s' does not exist; skipping deletion.", collection_name)
            return False
        except Exception as exc:
            logger.error("Failed to delete collection '%s': %s", collection_name, exc)
            raise CollectionError(f"Failed to delete collection '{collection_name}': {exc}") from exc

    def create_article_collection(
        self,
        collection_name: str,
        force_recreate: bool = False,
        use_azure_vectorizer: bool = False,
        azure_resource_name: Optional[str] = None,
        azure_deployment_id: Optional[str] = None,
    ) -> Collection:
        """Creates or retrieves a collection configured for technical articles/documents.

        Defines the schema properties:
        - `title` (text): The title of the article or document snippet
        - `content` (text): The body/content of the document
        - `category` (text): Category tag for classification and filtering

        Args:
            collection_name: Name of the collection (e.g. 'TechnicalArticle').
            force_recreate: If True, drops existing collection before recreating.
            use_azure_vectorizer: If True, configures Weaviate's text2vec-azure-openai module.
            azure_resource_name: Azure OpenAI resource name (required if use_azure_vectorizer=True).
            azure_deployment_id: Azure embedding model deployment (e.g. text-embedding-3-small).

        Returns:
            Collection handle ready for data ingestion and retrieval.
        """
        if self.exists(collection_name):
            if force_recreate:
                logger.info("Recreating collection '%s' (force_recreate=True)...", collection_name)
                self.delete_collection(collection_name)
            else:
                logger.info("Collection '%s' already exists. Reusing existing collection.", collection_name)
                return self.get_collection(collection_name)

        vectorizer_config = None
        if use_azure_vectorizer and azure_resource_name and azure_deployment_id:
            logger.info(
                "Configuring text2vec-azure-openai vectorizer (resource: %s, deployment: %s)",
                azure_resource_name,
                azure_deployment_id,
            )
            vectorizer_config = Configure.Vectorizer.text2vec_azure_openai(
                resource_name=azure_resource_name,
                deployment_id=azure_deployment_id,
                vectorize_collection_name=False,
            )
        else:
            logger.info("Configuring vectorizer: None (enables BM25 / client-side vector injection)")
            vectorizer_config = Configure.Vectorizer.none()

        properties = [
            Property(
                name="title",
                data_type=DataType.TEXT,
                description="The title of the technical article or document",
            ),
            Property(
                name="content",
                data_type=DataType.TEXT,
                description="The main text body and knowledge content",
            ),
            Property(
                name="category",
                data_type=DataType.TEXT,
                description="Category or topic classification",
            ),
        ]

        try:
            logger.info("Creating Weaviate collection '%s' with properties %s...", collection_name, [p.name for p in properties])
            collection = self.client.collections.create(
                name=collection_name,
                properties=properties,
                vectorizer_config=vectorizer_config,
                description="Collection of technical documents for RAG demonstration",
            )
            logger.info("Collection '%s' created successfully.", collection_name)
            return collection
        except Exception as exc:
            logger.error("Failed to create collection '%s': %s", collection_name, exc)
            raise CollectionError(f"Failed to create collection '{collection_name}': {exc}") from exc

    def get_document_count(self, collection_name: str) -> int:
        """Returns the total number of objects in the collection.

        Args:
            collection_name: Name of the collection.

        Returns:
            Number of objects stored in the collection.
        """
        try:
            if not self.exists(collection_name):
                return 0
            collection = self.get_collection(collection_name)
            aggregate_result = collection.aggregate.over_all(total_count=True)
            return aggregate_result.total_count or 0
        except Exception as exc:
            logger.warning("Could not retrieve document count for '%s': %s", collection_name, exc)
            return 0
