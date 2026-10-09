# RAG Fundamentals with Weaviate and Azure Private LLM

An educational, clean, and object-oriented Python project demonstrating the core mechanics of **Retrieval-Augmented Generation (RAG)** using **Weaviate** running locally in Docker and a **private LLM hosted in Microsoft Azure**.

---

## Table of Contents

- [1. What is RAG?](#1-what-is-rag)
- [2. System Architecture](#2-system-architecture)
- [3. Object-Oriented Project Structure](#3-object-oriented-project-structure)
- [4. Core Concepts & OOP Design Patterns](#4-core-concepts--oop-design-patterns)
  - [Strategy Pattern for Retrieval](#strategy-pattern-for-retrieval)
  - [Abstract LLM & Embedding Interfaces](#abstract-llm--embedding-interfaces)
  - [Context Management & Lifecycle](#context-management--lifecycle)
  - [Prompt Engineering & Context Augmentation](#prompt-engineering--context-augmentation)
- [5. Getting Started](#5-getting-started)
  - [Prerequisites](#prerequisites)
  - [Step 1: Start Weaviate in Docker](#step-1-start-weaviate-in-docker)
  - [Step 2: Setup Python Virtual Environment](#step-2-setup-python-virtual-environment)
  - [Step 3: Configure Environment Variables](#step-3-configure-environment-variables)
- [6. Running the Application](#6-running-the-application)
  - [CLI Execution](#cli-execution)
  - [Programmatic Python API](#programmatic-python-api)
- [7. Documentation & Further Reading](#7-documentation--further-reading)
- [8. Running the Test Suite](#8-running-the-test-suite)

---

## 1. What is RAG?

Large Language Models (LLMs) are trained on massive general datasets, but face key enterprise constraints:
- **Knowledge Cutoffs:** Inability to access data created after model pre-training.
- **Private Domain Blindness:** Lack of internal business documents, codebases, or proprietary databases.
- **Hallucinations:** Plausible-sounding but inaccurate answers when domain context is absent.

**Retrieval-Augmented Generation (RAG)** addresses this by retrieving relevant domain documents from an external authoritative store (Weaviate) and injecting them into the LLM prompt context window before synthesis.

---

## 2. System Architecture

```text
                                +-----------------------------+
                                |      Sample Dataset         |
                                | (data/sample_documents.json)|
                                +--------------+--------------+
                                               |
                                               v (JSONDocumentLoader & Ingestion)
+-------------------+           +-----------------------------+
|   User Question   |           |    Local Weaviate (Docker)  |
|                   |           |  - HNSW Vector Index        |
| "How does hybrid  |           |  - BM25 Inverted Index      |
|  search work?"    |           +--------------+--------------+
+---------+---------+                          |
          |                                    | (WeaviateRetriever Top-K)
          |                                    v
          |                     +-----------------------------+
          +-------------------->|    Retrieved Context        |
                                | - Title, Body, Category     |
                                +--------------+--------------+
                                               |
                                               v (PromptBuilder & ContextFormatter)
                                +-----------------------------+
                                |      Augmented Prompt       |
                                | System: You are an assistant|
                                | Context: [Retrieved Docs]   |
                                | Question: [User Question]   |
                                +--------------+--------------+
                                               |
                                               v (Secure Azure AI Client)
                                +-----------------------------+
                                |  Azure Private LLM          |
                                |  (Azure OpenAI / Foundry)   |
                                +--------------+--------------+
                                               |
                                               v
                                +-----------------------------+
                                |   Final Grounded Answer     |
                                +-----------------------------+
```

---

## 3. Object-Oriented Project Structure

The project is structured into domain packages with high cohesion and explicit separation of concerns:

```text
rag-fundamentals/
├── data/
│   └── sample_documents.json          # Curated technical knowledge articles
├── docs/
│   ├── WEAVIATE_FUNDAMENTALS.md       # In-depth guide on Weaviate, HNSW, distance metrics, and hybrid search
│   └── ARCHITECTURE.md                # Detailed OOP design documentation and data flows
├── src/
│   ├── __init__.py                    # Public API exports
│   ├── cli.py                         # Command-line interface
│   ├── main.py                        # Executable module entry point
│   │
│   ├── core/                          # Domain models, exceptions, and configuration
│   │   ├── config.py                  # Typed AppSettings, WeaviateSettings, AzureAISettings
│   │   ├── exceptions.py              # Domain exception hierarchy (RAGException, RetrievalError, etc.)
│   │   └── models.py                  # Domain models: Document, RetrievedDocument, RAGResponse
│   │
│   ├── database/                      # Vector database client and retrieval strategies
│   │   ├── client.py                  # WeaviateClientManager (lifecycle & context manager)
│   │   ├── collection.py              # CollectionManager (schema creation & count)
│   │   ├── retriever.py               # BaseRetriever & WeaviateRetriever
│   │   └── strategies.py              # SearchStrategy pattern: BM25, Vector, Hybrid, NearText
│   │
│   ├── llm/                           # LLM and embedding abstraction layer
│   │   ├── base.py                    # BaseLLMClient & BaseEmbeddingClient interfaces
│   │   ├── azure.py                   # AzureAIClient (API Key & Entra ID support)
│   │   ├── mock.py                    # MockLLMClient & MockEmbeddingClient (offline fallback)
│   │   └── factory.py                 # LLMClientFactory (dynamic instantiation)
│   │
│   ├── loaders/                       # Document loading and database ingestion
│   │   ├── base.py                    # BaseDocumentLoader abstract interface
│   │   ├── json_loader.py             # JSONDocumentLoader
│   │   └── ingestion.py               # DocumentIngestor
│   │
│   └── rag/                           # RAG orchestration and prompt engineering
│       ├── prompt.py                  # PromptBuilder & ContextFormatter
│       ├── service.py                 # RAGService
│       └── pipeline.py                # RAGApplication facade
│
├── tests/                             # Packaged test suite mirroring src domain packages (62 tests)
│   ├── conftest.py                    # Shared test fixtures & mocks
│   ├── core/                          # Tests for models, config, CLI, and exceptions
│   ├── database/                      # Tests for client manager, collections, retriever, strategies
│   ├── llm/                           # Tests for Azure AI client, mock clients, and factory
│   ├── loaders/                       # Tests for JSON loaders and ingestion pipelines
│   ├── rag/                           # Tests for prompt builder, service, and application pipeline
│   └── compatibility/                 # Tests for backward-compatibility top-level module wrappers
├── docker-compose.yml                 # Local Weaviate container (REST: 8080, gRPC: 50051)
├── pyproject.toml                     # Python package metadata and tool configs
├── requirements.txt                   # Production and development dependencies
└── .env.example                       # Environment template
```

---

## 4. Core Concepts & OOP Design Patterns

### Strategy Pattern for Retrieval
Retrieval algorithms are encapsulated into interchangeable strategy classes implementing `BaseSearchStrategy`:
- `BM25SearchStrategy`: Sparse keyword search on the inverted index.
- `VectorSearchStrategy`: Dense semantic nearest-neighbor search.
- `HybridSearchStrategy`: Reciprocal rank fusion balancing keyword and semantic relevance.
- `NearTextSearchStrategy`: Server-side module vector search.

### Abstract LLM & Embedding Interfaces
Interaction with AI models is decoupled through abstract base classes (`BaseLLMClient`, `BaseEmbeddingClient`), allowing runtime swapping between Azure OpenAI, local models, or deterministic test mocks (`MockLLMClient`).

### Context Management & Lifecycle
The `WeaviateClientManager` implements Python's context manager protocol (`__enter__` / `__exit__`), guaranteeing that gRPC channels and socket connections are properly torn down after query execution.

### Prompt Engineering & Context Augmentation
The `PromptBuilder` and `ContextFormatter` structure retrieved knowledge into verifiable context blocks with explicit source attribution headers.

---

## 5. Getting Started

### Prerequisites
- Python 3.12+
- Docker and Docker Compose (to run Weaviate locally)

### Step 1: Start Weaviate in Docker
```bash
docker compose up -d
```
Verify health:
```bash
curl http://localhost:8080/v1/.well-known/ready
```

### Step 2: Setup Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Populate your Azure OpenAI credentials in `.env`:
```ini
WEAVIATE_HOST=localhost
WEAVIATE_HTTP_PORT=8080
WEAVIATE_GRPC_PORT=50051
WEAVIATE_COLLECTION_NAME=TechnicalArticle

AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_AUTH_TYPE=api_key
AZURE_OPENAI_API_KEY=your-actual-api-key
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-06-01
```
*(Note: If Azure credentials are not configured, the client automatically executes in offline simulation fallback mode).*

---

## 6. Running the Application

### CLI Execution
Run the complete end-to-end RAG workflow:
```bash
python main.py
```
Or specify custom questions, top-k limits, and search strategies:
```bash
python main.py -q "What is hybrid search in Weaviate?" -s hybrid -k 3
```

Available search strategies:
- `hybrid` (Default: combines BM25 keyword matching and dense vector search)
- `bm25` (Sparse lexical search)
- `vector` (Dense semantic similarity search)
- `near_text` (Server-side vectorizer query)

### Programmatic Python API
```python
from src.database.client import get_weaviate_client
from src.database.retriever import WeaviateRetriever
from src.llm.factory import LLMClientFactory
from src.rag.service import RAGService

with get_weaviate_client() as client:
    retriever = WeaviateRetriever(client, "TechnicalArticle")
    llm_client = LLMClientFactory.create_llm_client()
    rag_service = RAGService(retriever=retriever, llm_client=llm_client)

    response = rag_service.answer("Explain vector embeddings", top_k=2)
    print("Answer:", response.answer)
    for doc in response.retrieved_documents:
        print(f"Source: {doc.title} (Score: {doc.score})")
```

---

## 7. Documentation & Further Reading

For detailed architectural, theoretical, and operational deep-dives, consult the specialized documentation suite in the `docs/` directory:

- 📖 **[Weaviate Fundamentals Guide](docs/WEAVIATE_FUNDAMENTALS.md)**: Deep dive into inverted indexes, HNSW vector graphs, Cosine vs. Euclidean distance metrics, client vs. server vectorization, and Reciprocal Rank Fusion (RRF).
- 📐 **[Object-Oriented Architecture Reference](docs/ARCHITECTURE.md)**: Detailed breakdown of design patterns (Strategy, Factory, Context Manager), domain models, package architecture, and custom exception hierarchies.
- 🧠 **[RAG Concepts, Pipeline Design & Evaluation Guide](docs/RAG_CONCEPTS_AND_EVALUATION.md)**: In-depth exploration of document chunking strategies, embedding dimensions, context window budgeting, "Lost in the Middle" mitigation, hallucination guardrails, and quantitative evaluation via the **RAG Triad** (Context Relevance, Groundedness, Answer Relevance).
- ☁️ **[Azure AI & Enterprise Integration Guide](docs/AZURE_AI_INTEGRATION.md)**: Production guidance for Azure OpenAI, Microsoft Entra ID (Azure AD) Managed Identity / RBAC authentication, Private Endpoints, networking isolation, and rate-limit retry resilience.
- 🛠️ **[Operations, Performance Tuning & Troubleshooting Guide](docs/TROUBLESHOOTING_AND_OPERATIONS.md)**: Practical runbook for local Docker container lifecycle, gRPC vs. HTTP port diagnostics, HNSW memory footprint calculation, Azure HTTP error resolution matrix, and FAQs.

---

## 8. Running the Test Suite

Run the full pytest test suite covering all modules, models, loaders, and strategies:
```bash
pytest -v
```
All 62 tests across domain packages execute in under 2 seconds with zero external network dependencies.
