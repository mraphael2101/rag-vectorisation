# Azure AI & Azure OpenAI Enterprise Integration Guide

A technical and architectural guide covering configuration, enterprise security, authentication patterns, networking, rate-limit resilience, and cost optimization when integrating **Microsoft Azure OpenAI** into Retrieval-Augmented Generation (RAG) architectures.

---

## Table of Contents

- [1. Azure OpenAI Service Architecture](#1-azure-openai-service-architecture)
- [2. Model Deployments & Resource Topology](#2-model-deployments--resource-topology)
- [3. Enterprise Authentication Patterns](#3-enterprise-authentication-patterns)
  - [Pattern A: API Key Authentication (Development / Test)](#pattern-a-api-key-authentication-development--test)
  - [Pattern B: Microsoft Entra ID & Managed Identity (Production Recommended)](#pattern-b-microsoft-entra-id--managed-identity-production-recommended)
  - [Azure Role-Based Access Control (RBAC) Permissions](#azure-role-based-access-control-rbac-permissions)
- [4. Network Security & Data Privacy Isolation](#4-network-security--data-privacy-isolation)
  - [Private Endpoints & Virtual Networks (VNet)](#private-endpoints--virtual-networks-vnet)
  - [Enterprise Data Handling & Zero-Retention Compliance](#enterprise-data-handling--zero-retention-compliance)
- [5. Quota Management & Throttling Resilience](#5-quota-management--throttling-resilience)
  - [Standard TPM/RPM vs. Provisioned Throughput Units (PTU)](#standard-tpmrpm-vs-provisioned-throughput-units-ptu)
  - [Exponential Backoff with Jitter Implementation](#exponential-backoff-with-jitter-implementation)
- [6. Weaviate Integration: Client-Side vs. Module Vectorizer](#6-weaviate-integration-client-side-vs-module-vectorizer)
  - [Approach 1: Client-Side Vectorization (Implemented in this Project)](#approach-1-client-side-vectorization-implemented-in-this-project)
  - [Approach 2: Weaviate Native text2vec-azure-openai Module](#approach-2-weaviate-native-text2vec-azure-openai-module)
- [7. Production Cost & Token Optimization](#7-production-cost--token-optimization)

---

## 1. Azure OpenAI Service Architecture

Microsoft Azure OpenAI Service provides private, enterprise-grade access to OpenAI models (GPT-4o, GPT-4o-mini, text-embedding-3-small/large) deployed within Azure's isolated subscription infrastructure.

```text
+-----------------------------------------------------------------------------------+
| Azure Subscription (VNet / Tenant Boundary)                                      |
|                                                                                   |
|  +---------------------------+              +----------------------------------+  |
|  | Private Client /          |  TLS 1.3 /   | Azure OpenAI Cognitive Account   |  |
|  | Weaviate Container        | Private Link | https://<resource>.openai.azure/ |  |
|  | (src/llm/azure_client.py) +------------->+                                  |  |
|  +---------------------------+              |  Deployments:                    |  |
|                                             |  - "gpt-4o-mini" (Chat / RAG)    |  |
|                                             |  - "text-embedding-3-small" (Vec)|  |
|                                             +----------------------------------+  |
+-----------------------------------------------------------------------------------+
```

Key enterprise advantages over direct public APIs:
1. **Network Isolation:** Direct integration with Azure Virtual Networks (VNet) and Private Endpoints.
2. **Identity Governance:** Authentication via Microsoft Entra ID (formerly Azure AD) without static API keys.
3. **Data Boundary Guarantees:** Customer data is not used to train or refine models, and stays within the designated Azure geography.

---

## 2. Model Deployments & Resource Topology

In Azure OpenAI, models are accessed via **Deployment Names** rather than raw model IDs.

### Recommended Model Deployments for RAG

| Task | Recommended Model | Azure Deployment Name Example | Context Window | Characteristics |
| :--- | :--- | :--- | :--- | :--- |
| **RAG Generation / Synthesis** | `gpt-4o-mini` | `gpt-4o-mini` | 128k tokens | **Optimal Cost/Performance:** Fast response time, low latency, 95% cheaper than GPT-4o. |
| **Complex Reasoning / Multi-Hop** | `gpt-4o` | `gpt-4o` | 128k tokens | State-of-the-art reasoning for ambiguous documents and intricate instructions. |
| **Dense Vector Embeddings** | `text-embedding-3-small` | `text-embedding-3-small` | 8,191 tokens | 1536-dimensional embeddings with high clustering efficiency and lowest storage footprint. |

---

## 3. Enterprise Authentication Patterns

### Pattern A: API Key Authentication (Development / Test)

Simple and direct for local development.

```bash
# .env Configuration
AZURE_AUTH_TYPE=api_key
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_API_KEY=your-32-character-secret-key
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-06-01
```

### Pattern B: Microsoft Entra ID & Managed Identity (Production Recommended)

Eliminates static credentials entirely. When running in Azure (App Service, Azure Kubernetes Service (AKS), Azure Container Apps, or Azure VMs), authentication uses system-assigned or user-assigned Managed Identities.

```bash
# .env Configuration for Entra ID
AZURE_AUTH_TYPE=azure_ad
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-06-01
```

#### Python Implementation (`src/llm/azure_client.py`)
```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

# Automatically resolves credentials from Environment, Managed Identity, or Azure CLI
token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default"
)

client = AzureOpenAI(
    azure_endpoint=config.endpoint,
    azure_ad_token_provider=token_provider,
    api_version=config.api_version,
)
```

### Azure Role-Based Access Control (RBAC) Permissions

When using Microsoft Entra ID, grant the identity one of the following built-in RBAC roles on the Azure OpenAI resource:

| Role Name | Scope | Permissions |
| :--- | :--- | :--- |
| **`Cognitive Services OpenAI User`** | Data Plane | Read and execute model completions and embeddings (Recommended for RAG services). |
| **`Cognitive Services OpenAI Contributor`** | Management + Data Plane | Create, update, or delete model deployments and fine-tuning jobs. |

---

## 4. Network Security & Data Privacy Isolation

### Private Endpoints & Virtual Networks (VNet)

For strict enterprise security:
1. Set **Public Network Access** to `Disabled` on the Azure OpenAI resource.
2. Create a **Private Endpoint** attached to your application's Azure Virtual Network Subnet.
3. Configure private DNS zone `privatelink.openai.azure.com` resolving to internal IP addresses (e.g., `10.0.4.15`).

```text
[App Container / VM] ---> [Private Endpoint (10.0.4.15)] ---> [Azure OpenAI Backend]
                          (No internet traversal)
```

### Enterprise Data Handling & Zero-Retention Compliance

- **No Model Training:** Customer prompts and generated completions are never used to train or fine-tune Microsoft or OpenAI foundation models.
- **Data Encryption:** All data is encrypted in transit via TLS 1.3 and at rest with FIPS 140-2 validated Microsoft-managed keys (or customer-managed keys via Azure Key Vault).
- **Abuse Monitoring & Zero Retention:** Enterprises with strict compliance requirements (HIPAA, FINRA) can submit a request for **Modified Abuse Monitoring** to completely eliminate the default 30-day encrypted diagnostic log retention.

---

## 5. Quota Management & Throttling Resilience

### Standard TPM/RPM vs. Provisioned Throughput Units (PTU)

- **Standard Pay-As-You-Go:** Billed per token. Quotas are allocated in **Tokens Per Minute (TPM)** and **Requests Per Minute (RPM)**. High traffic spikes return `HTTP 429 Too Many Requests`.
- **Provisioned Throughput Units (PTU):** Reserved model compute capacity providing predictable latency and dedicated throughput without rate limiting. Recommended for high-volume enterprise SLAs.

### Exponential Backoff with Jitter Implementation

When operating under Pay-As-You-Go quotas, applications must implement automated retry logic with randomized exponential backoff:

```python
import time
import random
import logging
from openai import RateLimitError

logger = logging.getLogger(__name__)

def call_with_resilience(func, max_retries: int = 4, base_delay: float = 1.0):
    for attempt in range(max_retries):
        try:
            return func()
        except RateLimitError as exc:
            if attempt == max_retries - 1:
                logger.error("Exceeded maximum retries for Azure OpenAI request.")
                raise
            # Exponential backoff + Full Jitter
            sleep_time = (base_delay * (2 ** attempt)) + random.uniform(0.1, 0.5)
            logger.warning("HTTP 429 Rate limited by Azure. Retrying in %.2fs (attempt %d/%d)...", sleep_time, attempt + 1, max_retries)
            time.sleep(sleep_time)
```

---

## 6. Weaviate Integration: Client-Side vs. Module Vectorizer

### Approach 1: Client-Side Vectorization (Implemented in this Project)

- **Mechanism:** Python client generates embeddings via `AzureOpenAI` and passes the resulting vector to Weaviate.
- **Advantages:** Decoupled architecture, full local testability, custom pre-embedding transformations, zero API key sharing with database instances.

### Approach 2: Weaviate Native text2vec-azure-openai Module

- **Mechanism:** Weaviate server handles vector generation automatically when objects are inserted or searched.
- **Weaviate Configuration:**
  In `docker-compose.yml`:
  ```yaml
  ENABLE_MODULES: 'text2vec-azure-openai'
  ```
  In collection creation (`src/database/collection.py`):
  ```python
  from weaviate.classes.config import Configure

  collection = client.collections.create(
      name="TechnicalArticle",
      vectorizer_config=Configure.Vectorizer.text2vec_azure_openai(
          resource_name="your-azure-resource",
          deployment_id="text-embedding-3-small",
          vectorize_collection_name=False,
      )
  )
  ```
  When querying, supply the API key in client headers:
  ```python
  headers = {"X-Azure-Api-Key": os.getenv("AZURE_OPENAI_API_KEY")}
  client = weaviate.connect_to_local(headers=headers)
  ```

---

## 7. Production Cost & Token Optimization

| Optimization Technique | Implementation | Impact |
| :--- | :--- | :--- |
| **Adopt `gpt-4o-mini` for Standard Retrieval** | Use `gpt-4o-mini` as primary synthesis engine, reserving full `gpt-4o` only for complex arbitration. | **~90-95% cost reduction** compared to legacy GPT-4. |
| **Strict Top-K Selection** | Limit context ingestion to top $k=3\text{--}5$ most relevant chunks. | Reduces prompt token consumption by 50-70%. |
| **Prompt Caching** | Structure system instructions and static prompt templates at the start of prompts. Azure OpenAI automatically caches matching prompt prefixes. | Up to **50% discount** on input tokens and 50% lower prompt processing latency. |
| **Output Token Clamping** | Set `max_tokens=500` or `1000` to prevent runaway generation. | Prevents unbounded costs on verbose responses. |
