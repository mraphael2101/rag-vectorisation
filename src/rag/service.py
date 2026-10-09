"""RAG Service orchestrator.

Coordinates knowledge retrieval from Weaviate, prompt augmentation,
and private LLM synthesis.
"""

import logging
import time
from typing import Optional

from src.core.models import RAGResponse, RetrievedDocument
from src.database.retriever import BaseRetriever
from src.llm.base import BaseEmbeddingClient, BaseLLMClient
from src.rag.prompt import DEFAULT_SYSTEM_PROMPT, PromptBuilder

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates document retrieval and LLM answer generation."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm_client: BaseLLMClient,
        prompt_builder: Optional[PromptBuilder] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        """Initializes the RAG service.

        Args:
            retriever: Configured BaseRetriever instance.
            llm_client: LLM client for generating chat completions.
            prompt_builder: Optional custom PromptBuilder.
            system_prompt: System prompt instructing the model on context usage.
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.system_prompt = system_prompt
        self.prompt_builder = prompt_builder or PromptBuilder(system_prompt=system_prompt)

    def format_context(self, documents: list[RetrievedDocument]) -> str:
        """Structures retrieved documents into text format (delegates to prompt_builder)."""
        return self.prompt_builder.context_formatter.format(documents)

    def build_user_prompt(self, question: str, context: str) -> str:
        """Constructs the augmented prompt string."""
        return self.prompt_builder.build_user_prompt(question, context)

    def answer(
        self,
        question: str,
        top_k: int = 3,
        search_type: str = "hybrid",
        temperature: float = 0.2,
    ) -> RAGResponse:
        """Executes the complete RAG workflow.

        Flow:
            1. Accepts user question
            2. Retrieves top_k relevant documents from Weaviate
            3. Augments prompt with retrieved context
            4. Queries the private LLM
            5. Returns RAGResponse with grounded answer and attribution

        Args:
            question: User question string.
            top_k: Number of relevant documents to retrieve.
            search_type: Retrieval strategy ('hybrid', 'bm25', 'vector', 'near_text').
            temperature: LLM sampling temperature.

        Returns:
            RAGResponse instance.
        """
        start_time = time.perf_counter()
        logger.info("Executing RAG flow for question: '%s'", question)

        # Retrieve relevant documents
        embedding_generator = None
        if isinstance(self.llm_client, BaseEmbeddingClient) and self.llm_client.is_configured():
            embedding_generator = self.llm_client.generate_embedding

        retrieved_docs = self.retriever.retrieve(
            query=question,
            limit=top_k,
            search_type=search_type,
            embedding_generator=embedding_generator,
        )
        logger.info("Retrieved %d documents from Weaviate.", len(retrieved_docs))

        # Build prompt messages
        messages, user_prompt = self.prompt_builder.build_messages(
            question=question,
            documents=retrieved_docs,
        )

        # Query LLM
        answer_text = self.llm_client.generate_chat_completion(
            messages=messages,
            temperature=temperature,
        )

        elapsed = time.perf_counter() - start_time
        logger.info("RAG flow completed in %.2f seconds.", elapsed)

        return RAGResponse(
            question=question,
            answer=answer_text,
            retrieved_documents=retrieved_docs,
            formatted_prompt=user_prompt,
            system_prompt=self.prompt_builder.system_prompt,
            search_strategy=search_type,
            execution_time_seconds=elapsed,
        )
