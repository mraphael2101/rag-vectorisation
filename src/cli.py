"""Command-line interface entry point for RAG Fundamentals."""

import argparse
import sys
from src.core.config import settings
from src.rag.pipeline import RAGApplication


def create_parser() -> argparse.ArgumentParser:
    """Configures the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="RAG Fundamentals CLI - Object-Oriented Weaviate + Azure Private LLM Demo"
    )
    parser.add_argument(
        "-q", "--question",
        type=str,
        default=None,
        help="Question to ask the RAG pipeline. If omitted, prompts interactively or uses default.",
    )
    parser.add_argument(
        "-s", "--search-type",
        type=str,
        choices=["hybrid", "bm25", "vector", "near_text"],
        default=settings.default_search_type,
        help="Search strategy for retrieval (default: hybrid).",
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=settings.top_k,
        help="Number of top documents to retrieve (default: 3).",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Force drop and recreate the collection before loading sample data.",
    )
    return parser


def main() -> None:
    """Parses CLI arguments and executes the RAG application pipeline."""
    parser = create_parser()
    args = parser.parse_args()

    # Determine question
    question = args.question
    if not question:
        default_question = "How does hybrid search in Weaviate combine keyword and vector retrieval?"
        if sys.stdin.isatty():
            try:
                user_input = input(f"\nEnter your question [Default: '{default_question}']: ").strip()
                question = user_input if user_input else default_question
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                sys.exit(0)
        else:
            question = default_question

    app = RAGApplication()
    app.run_pipeline(
        question=question,
        search_type=args.search_type,
        top_k=args.top_k,
        force_recreate=args.recreate_collection,
    )


if __name__ == "__main__":
    main()
