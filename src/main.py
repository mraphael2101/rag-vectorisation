"""Main CLI entry point for RAG Fundamentals.

Runs the complete end-to-end demonstration using the object-oriented RAGApplication.
"""

from src.cli import create_parser, main
from src.core.config import settings, setup_logging
from src.rag.pipeline import RAGApplication


def run_pipeline(
    question: str,
    search_type: str = "hybrid",
    top_k: int = 3,
    force_recreate: bool = False,
) -> None:
    """Convenience wrapper delegating to RAGApplication."""
    app = RAGApplication()
    app.run_pipeline(
        question=question,
        search_type=search_type,
        top_k=top_k,
        force_recreate=force_recreate,
    )


if __name__ == "__main__":
    main()
