"""Unit tests for ContextFormatter and PromptBuilder."""

import pytest

from src.core.models import RetrievedDocument
from src.rag.prompt import ContextFormatter, PromptBuilder


def test_format_context_empty():
    """Tests formatting context when no documents are returned."""
    formatter = ContextFormatter()
    context = formatter.format([])
    assert context == "No relevant documents found."


def test_format_context_with_documents():
    """Tests formatting multiple retrieved documents."""
    docs = [
        RetrievedDocument(
            title="Doc One",
            content="Content for document one.",
            category="Cat1",
            uuid="uuid-1",
            score=0.92,
        ),
        RetrievedDocument(
            title="Doc Two",
            content="Content for document two.",
            category="Cat2",
            uuid="uuid-2",
            distance=0.15,
        ),
    ]

    formatter = ContextFormatter()
    context = formatter.format(docs)
    assert "[Document 1]: Doc One" in context
    assert "Content for document one." in context
    assert "[Document 2]: Doc Two" in context
    assert "Content for document two." in context


def test_build_user_prompt():
    """Tests building the user prompt with injected context."""
    builder = PromptBuilder()
    prompt = builder.build_user_prompt(
        question="How does RAG work?",
        context="RAG retrieves data and generates answers.",
    )
    assert "QUESTION: How does RAG work?" in prompt
    assert "CONTEXT INFORMATION:" in prompt
    assert "RAG retrieves data and generates answers." in prompt


def test_build_messages():
    """Tests building chat completion messages payload."""
    docs = [
        RetrievedDocument(
            title="Arch",
            content="Architecture details",
            category="Design",
            uuid="u-1",
            score=0.95,
        )
    ]
    builder = PromptBuilder()
    messages, user_prompt = builder.build_messages(
        question="What is the architecture?",
        documents=docs,
    )
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Arch" in user_prompt
    assert "Architecture details" in user_prompt
