"""Core domain models for the RAG Fundamentals application.

Defines strongly-typed data structures for documents, search results,
retrieval strategies, and RAG execution responses.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class SearchStrategyType(str, Enum):
    """Enumeration of supported document retrieval strategies."""
    BM25 = "bm25"
    VECTOR = "near_vector"
    NEAR_TEXT = "near_text"
    HYBRID = "hybrid"
    FETCH_ALL = "fetch_all"


@dataclass(frozen=True)
class Document:
    """Represents a domain knowledge document before or after indexing.

    Attributes:
        title: The title or headline of the document.
        content: The primary text payload and knowledge body.
        category: Subject classification or metadata tag.
        uuid: Optional unique identifier.
        vector: Optional dense vector embedding associated with the document.
        metadata: Optional dictionary of extra metadata properties.
    """
    title: str
    content: str
    category: str = "General"
    uuid: Optional[str] = None
    vector: Optional[list[float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_properties(self) -> dict[str, Any]:
        """Converts the document to a property dictionary for vector DB insertion."""
        return {
            "title": self.title,
            "content": self.content,
            "category": self.category,
            **self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        """Instantiates a Document from a dictionary."""
        return cls(
            title=str(data.get("title", "")),
            content=str(data.get("content", "")),
            category=str(data.get("category", "General")),
            uuid=data.get("uuid") or data.get("id"),
            vector=data.get("vector"),
            metadata={k: v for k, v in data.items() if k not in ("title", "content", "category", "uuid", "id", "vector")},
        )


@dataclass
class RetrievedDocument:
    """Represents a document retrieved from the vector database with relevance scores.

    Attributes:
        title: Title of the document.
        content: Text content of the document.
        category: Topic classification.
        uuid: Unique database identifier of the object.
        score: Relevance score (e.g., BM25 score or hybrid RRF score).
        distance: Vector spatial distance (lower means closer semantic proximity).
        search_strategy: The retrieval strategy used to fetch the document.
    """
    title: str
    content: str
    category: str
    uuid: str
    score: Optional[float] = None
    distance: Optional[float] = None
    search_strategy: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        """Serializes the retrieved document to a dictionary."""
        return {
            "title": self.title,
            "content": self.content,
            "category": self.category,
            "uuid": self.uuid,
            "score": self.score,
            "distance": self.distance,
            "search_strategy": self.search_strategy,
        }


@dataclass
class RAGResponse:
    """Encapsulates the end-to-end outcome of a RAG query execution.

    Attributes:
        question: The original user question.
        answer: The final grounded answer synthesized by the LLM.
        retrieved_documents: List of retrieved documents used as context.
        formatted_prompt: The final user prompt constructed for the LLM.
        system_prompt: System prompt instructions governing LLM behavior.
        search_strategy: Strategy utilized for knowledge retrieval.
        execution_time_seconds: Total processing time in seconds.
    """
    question: str
    answer: str
    retrieved_documents: list[RetrievedDocument]
    formatted_prompt: str
    system_prompt: str
    search_strategy: str
    execution_time_seconds: float = 0.0
