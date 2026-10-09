# Project Architecture & Object-Oriented Design

A detailed reference for the object-oriented structure, domain packages, design patterns, and operational data flow in the RAG Fundamentals project.

---

## 1. Modular Package Architecture

The codebase is organized into high-cohesion, decoupled domain packages under `src/`:

```text
src/
├── core/                   # Domain entities, typed configuration, and exception taxonomy
│   ├── config.py           # Strongly-typed settings dataclasses (AppSettings, WeaviateSettings, AzureAISettings)
│   ├── exceptions.py       # Domain-specific hierarchy (RAGException, RetrievalError, DatabaseConnectionError, etc.)
│   └── models.py           # Domain models: Document, RetrievedDocument, RAGResponse, SearchStrategyType
│
├── database/               # Weaviate persistence and search abstraction layer
│   ├── client.py           # WeaviateClientManager (connection lifecycle & context management)
│   ├── collection.py       # CollectionManager (schema definitions, index properties, drop/recreate)
│   ├── retriever.py        # BaseRetriever (abstract interface) and WeaviateRetriever (concrete implementation)
│   └── strategies.py       # Search strategies: BM25, NearVector, NearText, Hybrid, FetchAll
│
├── llm/                    # Large Language Model & Embedding client layer
│   ├── base.py             # BaseLLMClient and BaseEmbeddingClient abstract interfaces
│   ├── azure.py            # AzureAIClient (supports API Key and Microsoft Entra ID authentication)
│   ├── mock.py             # MockLLMClient and MockEmbeddingClient for testing and offline execution
│   └── factory.py          # LLMClientFactory for dynamic provider instantiation
│
├── loaders/                # Document extraction, parsing, and vector DB ingestion
│   ├── base.py             # BaseDocumentLoader abstract interface
│   ├── json_loader.py      # JSONDocumentLoader for validated disk datasets
│   └── ingestion.py        # DocumentIngestor for batch insertion with vectorization
│
├── rag/                    # Retrieval-Augmented Generation orchestration
│   ├── prompt.py           # PromptBuilder and ContextFormatter for prompt engineering
│   ├── service.py          # RAGService coordinating retriever + prompt + LLM
│   └── pipeline.py         # RAGApplication facade coordinating end-to-end demo lifecycle
│
└── cli.py                  # CLI argument parsing and interactive prompt handler
```

---

## 2. Object-Oriented Design Patterns

### 1. Strategy Pattern (`src/database/strategies.py`)
Search query execution is encapsulated into distinct strategy objects adhering to `BaseSearchStrategy`:
- `BM25SearchStrategy`: Lexical token search on the inverted index.
- `VectorSearchStrategy`: Dense vector similarity nearest-neighbor search.
- `HybridSearchStrategy`: Reciprocal rank fusion balancing keyword and semantic relevance.
- `NearTextSearchStrategy`: Server-side vectorizer-assisted search.
- `FetchAllStrategy`: Sequential listing of indexed records.

The `WeaviateRetriever` maintains a strategy registry, allowing dynamic addition or swapping of retrieval algorithms without altering client code (Open/Closed Principle).

### 2. Abstract Factory & Polymorphism (`src/llm/`)
LLM interaction is separated into `BaseLLMClient` and `BaseEmbeddingClient` interfaces.
- `AzureAIClient` implements both interfaces for Azure OpenAI private deployments.
- `MockLLMClient` and `MockEmbeddingClient` allow deterministic testing and offline execution.
- `LLMClientFactory` encapsulates provider instantiation based on environment configuration.

### 3. Context Manager Pattern (`src/database/client.py`)
`WeaviateClientManager` implements Python's `__enter__` and `__exit__` dunder methods, guaranteeing deterministic closing of underlying HTTP/2 gRPC channels and resource cleanup even in error conditions:

```python
with WeaviateClientManager() as client:
    print(client.is_ready())
```

### 4. Dependency Injection (`src/rag/service.py`)
`RAGService` receives abstract dependencies (`BaseRetriever`, `BaseLLMClient`, and `PromptBuilder`) through its constructor rather than hardcoding concrete classes. This maximizes unit testability and modularity.

---

## 3. End-to-End Execution Sequence

```text
User Question
     │
     ▼
[RAGApplication.run_pipeline()]
     │
     ├─► 1. WeaviateClientManager.connect()
     │
     ├─► 2. CollectionManager.create_article_collection()
     │
     ├─► 3. DocumentIngestor.populate_if_empty()
     │
     ├─► 4. RAGService.answer(question)
     │       │
     │       ├─► WeaviateRetriever.retrieve()
     │       │     └─► HybridSearchStrategy.search()
     │       │
     │       ├─► PromptBuilder.build_messages()
     │       │     └─► ContextFormatter.format()
     │       │
     │       └─► BaseLLMClient.generate_chat_completion()
     │
      └─► 5. RAGApplication.display_results()
```

---

## 4. Modular Test Suite Architecture

The test suite in `tests/` mirrors the domain package hierarchy under `src/`, promoting high cohesion, maintainability, and clear test discovery:

```text
tests/
├── conftest.py                # Shared fixtures (Document models, mock Weaviate objects)
├── core/                      # Configuration, CLI, exception taxonomy, and domain models
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_exceptions.py
│   └── test_models.py
│
├── database/                  # Connection lifecycle, schema management, retrieval strategies
│   ├── test_client.py
│   ├── test_collection.py
│   ├── test_retriever.py
│   └── test_strategies.py
│
├── llm/                       # Azure AI client, mock clients, and factory patterns
│   ├── test_azure.py
│   ├── test_factory.py
│   └── test_mock.py
│
├── loaders/                   # Ingestion pipeline and JSON document loaders
│   ├── test_ingestion.py
│   └── test_json_loader.py
│
├── rag/                       # Prompt builder, RAG service, and application facade
│   ├── test_pipeline.py
│   ├── test_prompt.py
│   └── test_service.py
│
└── compatibility/             # Backward-compatibility layer verification
    └── test_legacy_wrappers.py
```
