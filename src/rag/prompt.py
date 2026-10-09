"""Prompt engineering and context formatting module for RAG pipelines.

Encapsulates prompt construction, document context structuring, and
system instruction templates.
"""

from dataclasses import dataclass
from typing import Sequence
from src.core.models import RetrievedDocument

DEFAULT_SYSTEM_PROMPT = """You are an accurate, helpful technical assistant.
Answer the user's question clearly and concisely based ONLY on the provided context information.
If the context does not contain enough information to answer the question, state that you do not have sufficient information from the provided documents.
Do not fabricate information.
When relevant, reference the titles of the documents from which you drew information."""


class ContextFormatter:
    """Formats retrieved vector search results into structured context text."""

    @staticmethod
    def format(documents: Sequence[RetrievedDocument]) -> str:
        """Converts retrieved documents into a labeled context block.

        Args:
            documents: List of retrieved domain documents.

        Returns:
            Formatted context string.
        """
        if not documents:
            return "No relevant documents found."

        context_parts = []
        for i, doc in enumerate(documents, start=1):
            score_info = f" (Score: {doc.score:.3f})" if doc.score is not None else ""
            dist_info = f" (Distance: {doc.distance:.3f})" if doc.distance is not None else ""
            header = f"[Document {i}]: {doc.title} [Category: {doc.category}]{score_info}{dist_info}"
            body = doc.content.strip()
            context_parts.append(f"{header}\n{body}")

        return "\n\n".join(context_parts)


@dataclass
class PromptBuilder:
    """Constructs prompt messages for LLM chat completions."""
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    context_formatter: ContextFormatter = ContextFormatter()

    def build_user_prompt(self, question: str, context: str) -> str:
        """Constructs the user message string with injected context."""
        return (
            "CONTEXT INFORMATION:\n"
            "---------------------\n"
            f"{context}\n"
            "---------------------\n\n"
            f"QUESTION: {question}\n\n"
            "FINAL ANSWER (based strictly on context):"
        )

    def build_messages(
        self,
        question: str,
        documents: Sequence[RetrievedDocument],
    ) -> tuple[list[dict[str, str]], str]:
        """Builds complete chat message payload and returns user prompt text.

        Returns:
            Tuple of (messages_list, formatted_user_prompt).
        """
        context_str = self.context_formatter.format(documents)
        user_prompt = self.build_user_prompt(question=question, context=context_str)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return messages, user_prompt
