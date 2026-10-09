"""Unit tests for the CLI interface and argument parsing."""

from unittest.mock import MagicMock, patch
import pytest

from src.cli import create_parser, main


def test_cli_parser_defaults():
    """Validates CLI argument parser default values."""
    parser = create_parser()
    args = parser.parse_args([])
    assert args.question is None
    assert args.search_type == "hybrid"
    assert args.top_k == 3
    assert args.recreate_collection is False


def test_cli_parser_custom_arguments():
    """Validates CLI parsing of custom flags."""
    parser = create_parser()
    args = parser.parse_args([
        "-q", "What is vector indexing?",
        "-s", "bm25",
        "-k", "5",
        "--recreate-collection",
    ])
    assert args.question == "What is vector indexing?"
    assert args.search_type == "bm25"
    assert args.top_k == 5
    assert args.recreate_collection is True


@patch("src.cli.RAGApplication")
def test_cli_main_with_arguments(mock_rag_app_cls):
    """Tests CLI main function with explicit question argument."""
    mock_app_instance = MagicMock()
    mock_rag_app_cls.return_value = mock_app_instance

    with patch("sys.argv", ["cli.py", "-q", "Test question", "-s", "vector", "-k", "2"]):
        main()

    mock_app_instance.run_pipeline.assert_called_once_with(
        question="Test question",
        search_type="vector",
        top_k=2,
        force_recreate=False,
    )
