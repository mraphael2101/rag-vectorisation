"""RAG Application Pipeline module.

Provides a unified object-oriented facade (`RAGApplication`) orchestrating
database connections, collection lifecycle, data loading, and interactive execution.
"""

import logging
from pathlib import Path
import sys
from typing import Optional

from src.core.config import AppSettings, settings, setup_logging
from src.core.models import RAGResponse
from src.database.client import WeaviateClientManager
from src.database.collection import CollectionManager
from src.database.retriever import WeaviateRetriever
from src.llm.azure import AzureAIClient
from src.llm.base import BaseLLMClient
from src.llm.factory import LLMClientFactory
from src.loaders.ingestion import DocumentIngestor
from src.rag.prompt import PromptBuilder
from src.rag.service import RAGService

logger = logging.getLogger(__name__)


class RAGApplication:
    """Object-oriented application orchestrator for RAG Fundamentals."""

    def __init__(
        self,
        app_settings: Optional[AppSettings] = None,
        llm_client: Optional[BaseLLMClient] = None,
    ) -> None:
        """Initializes the RAG application with configuration and dependencies.

        Args:
            app_settings: Application configuration. Defaults to settings singleton.
            llm_client: Optional custom/mock LLM client.
        """
        self.settings = app_settings or settings
        self.client_manager = WeaviateClientManager(self.settings.weaviate)
        self.llm_client = llm_client or LLMClientFactory.create_llm_client(self.settings.azure)
        self.prompt_builder = PromptBuilder()

    @staticmethod
    def print_banner() -> None:
        """Prints the system architecture overview."""
        banner = """
================================================================================
           RAG Fundamentals: Weaviate + Azure Private LLM Demo           
================================================================================
Architecture Flow:
  [User Question]
        |
        v
  [Weaviate Vector DB]  ---> Retrieves top matching knowledge objects
        |
        v
  [Prompt Augmentation] ---> Combines Question + Retrieved Context
        |
        v
  [Azure Private LLM]   ---> Generates grounded, hallucination-free answer
================================================================================
"""
        print(banner)

    def display_results(self, result: RAGResponse) -> None:
        """Displays retrieved context documents and the final LLM response to stdout."""
        print("\n" + "=" * 80)
        print("RETRIEVED WEAVIATE CONTEXT:")
        print("=" * 80)
        for i, doc in enumerate(result.retrieved_documents, start=1):
            score_str = f" | Score: {doc.score:.3f}" if doc.score is not None else ""
            dist_str = f" | Distance: {doc.distance:.3f}" if doc.distance is not None else ""
            print(f"[{i}] {doc.title} ({doc.category}){score_str}{dist_str}")
            print(f"    Excerpt: {doc.content[:160]}...")
            print("-" * 80)

        print("\n" + "=" * 80)
        print("FINAL GENERATED ANSWER:")
        print("=" * 80)
        print(result.answer.strip())
        print("=" * 80)
        print(f"[Done in {result.execution_time_seconds:.2f}s]\n")

    def run_pipeline(
        self,
        question: str,
        search_type: Optional[str] = None,
        top_k: Optional[int] = None,
        force_recreate: bool = False,
    ) -> RAGResponse:
        """Executes the end-to-end RAG learning demonstration.

        Steps:
        1. Connect to Weaviate
        2. Create / verify collection schema
        3. Check and ingest sample dataset
        4. Initialize Retriever and RAGService
        5. Execute retrieval, prompt augmentation, and Azure LLM synthesis
        6. Display formatted outputs

        Args:
            question: Question string to answer.
            search_type: Search strategy ('hybrid', 'bm25', 'vector', 'near_text').
            top_k: Number of documents to retrieve.
            force_recreate: Drop and recreate collection if True.

        Returns:
            RAGResponse instance.
        """
        setup_logging(self.settings.log_level)
        self.print_banner()

        search_strategy = search_type or self.settings.default_search_type
        k_limit = top_k or self.settings.top_k
        coll_name = self.settings.weaviate.collection_name

        print("[Step 1/6] Connecting to local Weaviate instance...")
        with self.client_manager as client:
            if not client.is_ready():
                print("❌ Weaviate is not reachable. Ensure Weaviate is running via: docker compose up -d")
                sys.exit(1)

            version = self.client_manager.get_version()
            print(f"✓ Connected to Weaviate v{version} at {self.settings.weaviate.host}:{self.settings.weaviate.http_port}")

            # Step 2: Collection Management
            print(f"\n[Step 2/6] Ensuring collection '{coll_name}' exists...")
            col_mgr = CollectionManager(client)
            collection = col_mgr.create_article_collection(
                collection_name=coll_name,
                force_recreate=force_recreate,
            )
            print(f"✓ Collection '{collection.name}' is ready.")

            # Step 3: Ingestion
            print("\n[Step 3/6] Checking and loading sample dataset...")
            ingestor = DocumentIngestor(client)
            embedding_gen = (
                self.llm_client.generate_embedding
                if isinstance(self.llm_client, AzureAIClient) and self.llm_client.is_configured()
                else None
            )
            inserted = ingestor.populate_if_empty(
                collection_name=coll_name,
                sample_file_path=self.settings.sample_data_path,
                embedding_generator=embedding_gen,
            )
            doc_count = col_mgr.get_document_count(coll_name)
            print(f"✓ Collection currently contains {doc_count} document(s) (New insertions: {inserted}).")

            # Step 4: Retriever & RAG Service Setup
            print(f"\n[Step 4/6] Retrieving top {k_limit} relevant documents using '{search_strategy}' search...")
            print(f"  Question: \"{question}\"")
            retriever = WeaviateRetriever(client, coll_name)
            rag_service = RAGService(
                retriever=retriever,
                llm_client=self.llm_client,
                prompt_builder=self.prompt_builder,
            )

            # Step 5: Answer synthesis
            print("\n[Step 5/6] Constructing prompt & querying private Azure LLM...")
            result = rag_service.answer(
                question=question,
                top_k=k_limit,
                search_type=search_strategy,
            )

            # Step 6: Presentation
            self.display_results(result)
            return result
