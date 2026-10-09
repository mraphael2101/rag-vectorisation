"""Weaviate connection and client lifecycle manager.

Provides an object-oriented manager for establishing, health-checking,
and closing connections to local or remote Weaviate instances using the
modern Weaviate Python v4 API.
"""

from contextlib import contextmanager
import logging
from typing import Generator, Optional
import weaviate
from weaviate.classes.init import Auth
from weaviate.client import WeaviateClient

from src.core.config import WeaviateSettings, settings
from src.core.exceptions import DatabaseConnectionError

logger = logging.getLogger(__name__)


class WeaviateClientManager:
    """Manages connection lifecycles and health monitoring for Weaviate."""

    def __init__(
        self,
        config: Optional[WeaviateSettings] = None,
        additional_headers: Optional[dict[str, str]] = None,
    ) -> None:
        """Initializes the connection manager.

        Args:
            config: Weaviate configuration. Defaults to application settings.
            additional_headers: Optional headers (e.g., Azure OpenAI API keys for vectorizers).
        """
        self.config = config or settings.weaviate
        self.additional_headers = additional_headers
        self._client: Optional[WeaviateClient] = None

    def connect(self) -> WeaviateClient:
        """Establishes connection to the Weaviate instance.

        Returns:
            Connected WeaviateClient instance.

        Raises:
            DatabaseConnectionError: If connection fails or node is unreachable.
        """
        if self._client is not None and self._client.is_connected():
            return self._client

        auth_credentials = (
            Auth.api_key(self.config.api_key) if self.config.api_key else None
        )

        logger.info(
            "Connecting to Weaviate at %s (HTTP: %d, gRPC: %d)...",
            self.config.host,
            self.config.http_port,
            self.config.grpc_port,
        )

        try:
            self._client = weaviate.connect_to_local(
                host=self.config.host,
                port=self.config.http_port,
                grpc_port=self.config.grpc_port,
                auth_credentials=auth_credentials,
                headers=self.additional_headers,
            )

            if not self._client.is_ready():
                logger.warning("Weaviate client connected, but node reported not ready.")

            version = self.get_version()
            logger.info("Successfully connected to Weaviate v%s", version)
            return self._client
        except Exception as exc:
            logger.error(
                "Failed to connect to Weaviate at %s:%d: %s",
                self.config.host,
                self.config.http_port,
                exc,
            )
            raise DatabaseConnectionError(
                f"Could not connect to Weaviate at {self.config.host}:{self.config.http_port}. "
                f"Ensure Docker container is running. Details: {exc}"
            ) from exc

    def close(self) -> None:
        """Closes active Weaviate client and underlying gRPC channels."""
        if self._client is not None:
            try:
                self._client.close()
                logger.debug("Weaviate client connection closed successfully.")
            except Exception as exc:
                logger.warning("Error while closing Weaviate client: %s", exc)
            finally:
                self._client = None

    def is_healthy(self) -> bool:
        """Checks whether Weaviate is reachable and reporting ready."""
        try:
            client = self.connect()
            return client.is_ready()
        except Exception:
            return False

    def get_version(self) -> str:
        """Fetches the Weaviate cluster version."""
        if self._client is not None:
            try:
                meta = self._client.get_meta()
                return str(meta.get("version", "unknown"))
            except Exception:
                return "unknown"
        return "disconnected"

    def __enter__(self) -> WeaviateClient:
        """Context manager entry point."""
        return self.connect()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit point."""
        self.close()


def create_weaviate_client(
    config: Optional[WeaviateSettings] = None,
    additional_headers: Optional[dict[str, str]] = None,
) -> WeaviateClient:
    """Convenience helper to instantiate and connect a Weaviate client."""
    manager = WeaviateClientManager(config=config, additional_headers=additional_headers)
    return manager.connect()


@contextmanager
def get_weaviate_client(
    config: Optional[WeaviateSettings] = None,
    additional_headers: Optional[dict[str, str]] = None,
) -> Generator[WeaviateClient, None, None]:
    """Context manager yielding a connected WeaviateClient with automatic cleanup."""
    manager = WeaviateClientManager(config=config, additional_headers=additional_headers)
    with manager as client:
        yield client


def is_weaviate_alive(config: Optional[WeaviateSettings] = None) -> bool:
    """Checks if the configured Weaviate instance is alive and reachable."""
    manager = WeaviateClientManager(config=config)
    return manager.is_healthy()
