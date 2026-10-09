# Operations, Performance Tuning & Troubleshooting Guide

A practical operational runbook and troubleshooting manual for running, diagnosing, tuning, and maintaining **Weaviate** and **Azure AI** in Retrieval-Augmented Generation (RAG) environments.

---

## Table of Contents

- [1. Quick Diagnostic Checklist](#1-quick-diagnostic-checklist)
- [2. Docker & Local Weaviate Operations](#2-docker--local-weaviate-operations)
  - [Container Lifecycle Commands](#container-lifecycle-commands)
  - [Persistent Data Volume Management](#persistent-data-volume-management)
- [3. Networking & Port Troubleshooting](#3-networking--port-troubleshooting)
  - [HTTP (8080) vs. gRPC (50051) Protocols](#http-8080-vs-grpc-50051-protocols)
  - [Resolving "Connection Refused" / gRPC Deadlines](#resolving-connection-refused--grpc-deadlines)
- [4. Vector Database Performance & Hardware Sizing](#4-vector-database-performance--hardware-sizing)
  - [Memory (RAM) Calculation for Vector Storage](#memory-ram-calculation-for-vector-storage)
  - [HNSW Index Tuning Parameters](#hnsw-index-tuning-parameters)
  - [Batch Ingestion Optimization](#batch-ingestion-optimization)
- [5. Azure OpenAI Error Resolution Matrix](#5-azure-openai-error-resolution-matrix)
- [6. Collection Schema Management & Recovery](#6-collection-schema-management--recovery)
- [7. Frequently Asked Questions (FAQ)](#7-frequently-asked-questions-faq)

---

## 1. Quick Diagnostic Checklist

Run these commands to verify end-to-end system health in seconds:

```bash
# 1. Check if Weaviate container is running
docker compose ps

# 2. Query Weaviate REST readiness endpoint
curl -s http://localhost:8080/v1/.well-known/ready | grep "true"

# 3. Check Weaviate cluster metadata and version
curl -s http://localhost:8080/v1/meta

# 4. Run full unit and integration test suite
pytest -v

# 5. Test CLI execution with mock fallback
python main.py -q "What is RAG?"
```

---

## 2. Docker & Local Weaviate Operations

### Container Lifecycle Commands

| Action | Command | Description |
| :--- | :--- | :--- |
| **Start Weaviate (Background)** | `docker compose up -d` | Launches Weaviate container in detached mode. |
| **View Live Container Logs** | `docker compose logs -f weaviate` | Streams server logs, indexing operations, and gRPC activity. |
| **Stop Weaviate (Preserve Data)** | `docker compose stop` | Halts container without removing indexed vectors. |
| **Restart Weaviate** | `docker compose restart` | Reboots container to reload environment changes. |
| **Tear Down & Wipe Data** | `docker compose down -v` | Destroys container **and wipes the persistent Docker volume**. |

### Persistent Data Volume Management

Weaviate stores inverted indexes, HNSW graphs, and object payloads in `/var/lib/weaviate`. In `docker-compose.yml`, this maps to the `weaviate_data` named volume.

To inspect volume usage:
```bash
docker volume inspect rag_fundamentals_weaviate_data
```

To perform a clean hard reset:
```bash
docker compose down -v
docker compose up -d
python main.py --recreate-collection
```

---

## 3. Networking & Port Troubleshooting

### HTTP (8080) vs. gRPC (50051) Protocols

Weaviate Python v4 client utilizes a dual-channel architecture:
- **Port 8080 (REST / HTTP):** Schema operations, cluster health, metadata, and backups.
- **Port 50051 (gRPC / HTTP/2):** High-speed batch ingestion, vector search, and hybrid queries.

```text
Host Machine (Python App)              Docker Container (Weaviate)
+-----------------------+              +-------------------------+
| client.collections    | -- HTTP 8080 --> | REST Controller         |
| client.query.hybrid() | -- gRPC 50051 -> | gRPC Engine (Protobuf)  |
+-----------------------+              +-------------------------+
```

### Resolving "Connection Refused" / gRPC Deadlines

#### Symptom: `weaviate.exceptions.WeaviateStartUpError: Could not connect to Weaviate`
1. **Container not started:** Run `docker compose up -d`.
2. **Port conflict on 8080 or 50051:** Another process (e.g., Tomcat, local proxy) may be holding the port. Check with:
   ```bash
   lsof -i :8080
   lsof -i :50051
   ```
   If conflicted, edit `docker-compose.yml` and `.env` to map to alternative ports (e.g., `8085:8080` and `50055:50051`).
3. **Container still initializing:** Weaviate takes 2–5 seconds to initialize HNSW structures upon startup. Wait for `curl http://localhost:8080/v1/.well-known/ready` to return `true`.

---

## 4. Vector Database Performance & Hardware Sizing

### Memory (RAM) Calculation for Vector Storage

HNSW vector graphs must reside in RAM for sub-millisecond search latency. To calculate required RAM for $N$ documents with dimensionality $D$:

$$\text{Vector RAM} = N \times D \times 4 \text{ bytes (float32)}$$
$$\text{Total HNSW Graph RAM} \approx \text{Vector RAM} \times 1.5\text{--}2.0 \text{ (Graph Edges \& Overhead)}$$

#### Example Sizing Table ($D = 1536$, `text-embedding-3-small`)

| Document Count ($N$) | Raw Vector Size | Minimum Recommended RAM |
| :--- | :--- | :--- |
| **10,000** | ~61 MB | 512 MB |
| **100,000** | ~614 MB | 2 GB |
| **1,000,000** | ~6.14 GB | 16 GB |
| **10,000,000** | ~61.4 GB | 128 GB (or multi-node cluster) |

### HNSW Index Tuning Parameters

When configuring high-scale collections in `src/database/collection.py`, tune HNSW parameters based on throughput vs. recall requirements:

```python
from weaviate.classes.config import Configure

Configure.VectorIndex.hnsw(
    max_connections=64,        # Number of bidirectional links per node (Default: 64, Range: 16-128)
    ef_construction=128,       # Size of dynamic candidate list during index build (Default: 128)
    ef=64,                     # Size of dynamic candidate list during query time (Default: -1/auto)
    distance_metric=Configure.VectorIndex.DistanceMetric.COSINE,
)
```

- **Higher `ef` / `ef_construction`:** Increases retrieval recall (accuracy) at the cost of higher build time and query latency.
- **Lower `max_connections`:** Reduces memory footprint at the expense of recall on high-dimensional data.

### Batch Ingestion Optimization

For optimal throughput during bulk ingestion:
1. Use `collection.data.insert_many()` instead of individual `insert()` calls.
2. Sizing: Ideal batch size is **100 to 500 objects per payload**.
3. Use concurrent worker threads for embedding generation, batching vectors before transmission over gRPC.

---

## 5. Azure OpenAI Error Resolution Matrix

| HTTP Status / Error | Root Cause | Exact Resolution |
| :--- | :--- | :--- |
| **`401 Unauthorized`** | Invalid API key or malformed Entra ID bearer token. | Verify `AZURE_OPENAI_API_KEY` matches Azure Portal. For Entra ID, verify `az login` or Managed Identity assignment. |
| **`403 Forbidden`** | Insufficient RBAC permissions or firewall restriction. | Ensure identity has role `Cognitive Services OpenAI User`. Check if client IP is allowlisted on Azure resource firewall. |
| **`404 Resource / Deployment Not Found`** | Deployment name mismatch or incorrect endpoint URL. | Check `AZURE_OPENAI_DEPLOYMENT_NAME` matches the deployment name created in Azure AI Studio (e.g., `gpt-4o-mini`). |
| **`429 RateLimitReached`** | Exceeded Tokens Per Minute (TPM) or Requests Per Minute (RPM) quota. | Implement exponential backoff retry logic. Request quota increase in Azure Portal or upgrade to PTUs. |
| **`500 / 503 InternalServerError`** | Transient Azure OpenAI backend disruption. | Automatic retry with exponential backoff and 2–5s delay. |
| **`InvalidRequestError: context_length_exceeded`** | Prompt + retrieved chunks exceed model context window limit. | Reduce `TOP_K_RETRIEVAL` limit (e.g. from 10 to 3) or decrease document chunk token sizes. |

---

## 6. Collection Schema Management & Recovery

### Schema Inspection
To view the full schema of the active collection:
```python
from src.database.client import get_weaviate_client

with get_weaviate_client() as client:
    collection = client.collections.get("TechnicalArticle")
    config = collection.config.get()
    print("Properties:", [prop.name for prop in config.properties])
```

### Safe Schema Evolution
- **Adding Properties:** New properties can be added dynamically to an existing collection without dropping data.
- **Modifying Property Data Types:** Requires creating a new collection and migrating/re-indexing documents.

---

## 7. Frequently Asked Questions (FAQ)

#### Q1: Can I use this project completely offline without Azure credentials?
**Yes.** The system contains an automatic offline simulation fallback. If Azure OpenAI credentials are unconfigured or set to placeholders, `AzureAIClient` produces structured mock responses with full context display, allowing comprehensive testing of Weaviate retrieval and prompt construction with zero cloud dependencies.

#### Q2: What is the difference between `near_text` and `vector` search?
- `vector` (`near_vector`): Searches using a client-supplied numerical vector float array.
- `near_text`: Sends raw string text to Weaviate, which utilizes a server-side vectorizer module (`text2vec-azure-openai` or `text2vec-openai`) to compute the embedding vector on the database host.

#### Q3: Why does Weaviate default to `hybrid` search?
Pure vector search can fail on exact keyword queries (such as product identifiers, version numbers, or acronyms like "CVE-2024-1234"), while pure keyword search (BM25) fails on synonyms and conceptual questions. Hybrid search combines both using Reciprocal Rank Fusion (RRF), ensuring optimal recall across all query types.
