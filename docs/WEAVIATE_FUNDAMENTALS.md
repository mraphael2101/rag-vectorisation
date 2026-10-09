# Weaviate Fundamentals: Vector Databases & Hybrid Search

A comprehensive guide explaining the theoretical and architectural mechanics of **Weaviate**, vector indexing, similarity distance metrics, and hybrid search in Retrieval-Augmented Generation (RAG) systems.

---

## Table of Contents

- [1. Introduction: Why Vector Databases?](#1-introduction-why-vector-databases)
- [2. Dual-Index Architecture: Inverted Index vs. Vector Index](#2-dual-index-architecture-inverted-index-vs-vector-index)
- [3. Approximate Nearest Neighbor (ANN) & HNSW](#3-approximate-nearest-neighbor-ann--hnsw)
- [4. Vector Similarity Metrics](#4-vector-similarity-metrics)
- [5. Sparse vs. Dense Retrieval](#5-sparse-vs-dense-retrieval)
- [6. Hybrid Search Mechanics & Fusion Algorithms](#6-hybrid-search-mechanics--fusion-algorithms)
- [7. Weaviate v4 Schema, Properties & Vectorizer Modules](#7-weaviate-v4-schema-properties--vectorizer-modules)
- [8. Client-Side vs. Server-Side Vectorization](#8-client-side-vs-server-side-vectorization)
- [9. Weaviate Python Client v4: gRPC + REST Protocol](#9-weaviate-python-client-v4-grpc--rest-protocol)
- [10. Docker Deployment & Configuration](#10-docker-deployment--configuration)

---

## 1. Introduction: Why Vector Databases?

Traditional relational databases (PostgreSQL, MySQL) and search engines (Elasticsearch) index data using B-Trees or inverted indexes based on **exact lexical tokens**. While effective for keyword matching, they cannot inherently understand **semantic meaning, intent, or conceptual similarity**.

A **vector database** like Weaviate stores high-dimensional numerical vectors (embeddings) alongside structured properties and metadata. This allows querying data by conceptual proximity rather than literal keyword overlap.

```text
Lexical Query: "cardiac arrest treatment"
- Keyword Match: Finds documents containing words "cardiac", "arrest", "treatment".
- Semantic Vector Match: Also finds documents about "heart attack medical response",
  "defibrillation protocols", and "myocardial infarction therapies" without keyword overlap.
```

---

## 2. Dual-Index Architecture: Inverted Index vs. Vector Index

Weaviate employs a **dual-indexing architecture** that indexes every object simultaneously across two structures:

```text
                           Incoming Document
                                   |
                   +---------------+---------------+
                   |                               |
                   v                               v
         [ Inverted Index ]              [ Vector Index (HNSW) ]
         - BM25 Token Matching           - Dense High-Dimensional Vectors
         - Filter Indexes (exact match)  - Multi-layer Navigable Small World
         - Sub-millisecond filtering     - Approximate Nearest Neighbor (ANN)
```

1. **Inverted Index:** Maps tokens and property values to object IDs. Powers BM25 full-text search, regex matching, and SQL-like boolean filters (`category == "Architecture"`).
2. **Vector Index:** Organizes vector embeddings into geometric spatial graphs (HNSW) to compute nearest neighbors in sub-millisecond query times.

---

## 3. Approximate Nearest Neighbor (ANN) & HNSW

Finding the exact nearest neighbor across millions of high-dimensional vectors (e.g. 1536 dimensions) using brute-force pairwise calculation ($O(N \cdot D)$) is computationally prohibitive at scale.

Weaviate uses **Hierarchical Navigable Small World (HNSW)** graphs for **Approximate Nearest Neighbor (ANN)** search:

- **Multi-layer Graph Structure:** The top layers have sparse, long-range connections for fast geometric traversal (like express highways).
- **Zooming In:** As the search reaches the neighborhood of the query vector, it drops down to denser lower layers to pinpoint the nearest objects.
- **Logarithmic Time Complexity:** HNSW reduces search time from linear $O(N)$ to logarithmic $O(\log N)$, maintaining high recall (>95%) while returning results in single-digit milliseconds.

---

## 4. Vector Similarity Metrics

Weaviate supports multiple spatial distance metrics to compare query vectors ($\mathbf{u}$) and document vectors ($\mathbf{v}$):

### Cosine Distance (Default for OpenAI / Azure Embeddings)
Measures the angular difference between two normalized vectors regardless of their magnitude:
$$\text{Cosine Similarity} = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$
$$\text{Cosine Distance} = 1 - \text{Cosine Similarity}$$
- Range: $0.0$ (identical direction) to $2.0$ (opposite direction).
- Ideal for normalized textual embeddings where direction encodes topic and semantic nuance.

### Dot Product
Measures the unnormalized scalar product:
$$\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^D u_i v_i$$
- When vectors are unit-normalized ($\|\mathbf{u}\| = 1$), Dot Product equals Cosine Similarity.

### Euclidean Distance (L2 Distance)
Measures straight-line geometric distance in high-dimensional Euclidean space:
$$d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^D (u_i - v_i)^2}$$

---

## 5. Sparse vs. Dense Retrieval

| Attribute | Sparse Retrieval (BM25) | Dense Retrieval (Vectors) |
|---|---|---|
| **Underlying Math** | TF-IDF / BM25 probabilistic token frequency | Continuous dense representations in $\mathbb{R}^D$ |
| **Index Structure** | Inverted index posting lists | HNSW vector graphs |
| **Strengths** | Exact matches, acronyms, product SKUs, code symbols, rare terms | Synonyms, multilingual queries, conceptual similarity, intent |
| **Weaknesses** | Vocabulary mismatch, fails on paraphrasing | Out-of-vocabulary terms, specific identifiers, numbers |
| **Compute Cost** | Low memory, instant inverted list lookup | Memory intensive (graph RAM), requires GPU/CPU inference |

---

## 6. Hybrid Search Mechanics & Fusion Algorithms

**Hybrid Search** fuses sparse keyword retrieval (BM25) with dense vector retrieval into a single unified ranked result list.

$$\text{Final Result} = \text{Fuse}\Big(\text{BM25}(\text{Query}),\ \text{VectorSearch}(\text{Query})\Big)$$

### The $\alpha$ (Alpha) Balance Parameter
Weaviate uses the `alpha` parameter ($0.0 \le \alpha \le 1.0$) to weight the balance between keyword and semantic search:

- **$\alpha = 0.0$:** Pure BM25 keyword search.
- **$\alpha = 0.5$:** Balanced 50/50 hybrid search (recommended default for RAG).
- **$\alpha = 1.0$:** Pure dense vector similarity search.

```text
           alpha = 0.0                      alpha = 0.5                      alpha = 1.0
      [ Pure BM25 Keyword ] <=========> [ Balanced Hybrid ] <=========> [ Pure Dense Vector ]
      - Exact SKU matches               - High general precision         - Conceptual similarity
      - Rare technical terms            - Semantic fallback              - Broad thematic search
```

### Rank Fusion Algorithms
Weaviate supports two rank fusion techniques:
1. **Relative Score Fusion (Default in v4):** Normalizes BM25 and vector scores between 0 and 1 before computing a weighted sum based on $\alpha$.
2. **Reciprocal Rank Fusion (RRF):** Ranks items by their position in each list:
   $$RRF(d) = \sum_{m \in \{\text{BM25}, \text{Vector}\}} \frac{1}{k + \text{rank}_m(d)}$$
   where $k$ is a smoothing constant (typically 60).

---

## 7. Weaviate v4 Schema, Properties & Vectorizer Modules

In Weaviate v4, schemas are defined using **Collections**:

```python
from weaviate.classes.config import Configure, DataType, Property

collection = client.collections.create(
    name="TechnicalArticle",
    properties=[
        Property(name="title", data_type=DataType.TEXT, description="Article headline"),
        Property(name="content", data_type=DataType.TEXT, description="Main knowledge body"),
        Property(name="category", data_type=DataType.TEXT, description="Topic classification"),
    ],
    vectorizer_config=Configure.Vectorizer.none(),  # or Configure.Vectorizer.text2vec_azure_openai(...)
    description="Knowledge base for enterprise RAG",
)
```

### Data Types in Weaviate
- `DataType.TEXT`: Tokenized and indexed for full-text search and BM25.
- `DataType.INT` / `DataType.NUMBER`: Numerical attributes supporting range filtering (`> 100`).
- `DataType.BOOL`: Boolean flags for categorical filtering.
- `DataType.DATE`: ISO-8601 timestamps for time-range queries.

---

## 8. Client-Side vs. Server-Side Vectorization

Weaviate offers flexibility in how vector embeddings are generated:

### Option A: Client-Side Vectorization (`Configure.Vectorizer.none()`)
- **How it works:** The Python client generates embeddings (via `AzureAIClient` or local sentence-transformers) and attaches the vector explicitly when inserting data or running vector queries.
- **Benefits:**
  - Complete control over model versions and chunking strategies.
  - Zero coupling between Weaviate container and external cloud credentials.
  - Enables offline development with deterministic mock fallbacks.

### Option B: Server-Side Vectorization (`text2vec-azure-openai` / `text2vec-openai`)
- **How it works:** Weaviate automatically connects to Azure OpenAI during ingestion and query execution (`near_text`), vectorizing incoming text behind the scenes.
- **Benefits:**
  - Simplifies client application code.
  - Single API call for multi-modal ingestion.

---

## 9. Weaviate Python Client v4: gRPC + REST Protocol

The modern **Weaviate Python Client v4** (`weaviate-client>=4.9.0`) introduces a high-performance dual-protocol architecture:

```text
+-------------------------------------------------------+
|                 Python Application                    |
|             (weaviate.WeaviateClient)                 |
+---------------------------+---------------------------+
                            |
           +----------------+----------------+
           |                                 |
           v (Port 8080 - HTTP/REST)         v (Port 50051 - HTTP/2 gRPC)
+---------------------------+   +---------------------------+
|  REST / Metadata API      |   |  gRPC Vector / Batch API  |
|  - Schema & Collections   |   |  - High-throughput search |
|  - Cluster Health         |   |  - High-volume ingestion  |
|  - Shard Management       |   |  - Protobuf serialization |
+---------------------------+   +---------------------------+
           |                                 |
           +----------------+----------------+
                            |
                            v
+-------------------------------------------------------+
|                   Weaviate Server                     |
+-------------------------------------------------------+
```

- **gRPC (Port 50051):** Uses binary Protobuf serialization over HTTP/2 multiplexed streams. Delivers **60-80% lower latency** and significantly higher query throughput for vector operations compared to legacy REST.
- **REST (Port 8080):** Used for collection management, schema updates, and cluster telemetry.

---

## 10. Docker Deployment & Configuration

For local development, Weaviate runs inside Docker using `docker-compose.yml`:

```yaml
services:
  weaviate:
    image: cr.weaviate.io/semitechnologies/weaviate:1.27.0
    restart: on-failure:0
    ports:
      - "8080:8080"    # REST API
      - "50051:50051"  # gRPC API
    environment:
      QUERY_DEFAULTS_LIMIT: 25
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: 'true'
      PERSISTENCE_DATA_PATH: '/var/lib/weaviate'
      DEFAULT_VECTORIZER_MODULE: 'none'
      ENABLE_MODULES: 'text2vec-azure-openai,text2vec-openai,generative-azure-openai'
      CLUSTER_HOSTNAME: 'node1'
    volumes:
      - weaviate_data:/var/lib/weaviate

volumes:
  weaviate_data:
```

### Essential Health Check Command
```bash
curl http://localhost:8080/v1/.well-known/ready
```
Returns `{"status": "ok"}` when Weaviate is healthy and ready to accept gRPC and REST connections.
