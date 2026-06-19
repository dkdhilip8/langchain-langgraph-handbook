# Vector Stores

> **Level:** 🟢 Beginner → 🟡 Intermediate
> **Section:** 02-rag · **Prerequisites:** [01 · Embeddings](./01-embeddings.md)
> **You'll be able to:** explain what a vector store is and how ANN indexes find neighbors fast, compare the major databases, add/query/delete/filter documents, persist an index, and choose the right store for a project.

## 📌 What You'll Learn
- What a **vector store** is and why a plain database can't do its job.
- **ANN indexes** at an intuition level: flat vs **HNSW** vs **IVF** — the speed/accuracy/memory trade-off.
- A practical comparison of **Chroma, FAISS, pgvector, Pinecone, Weaviate, Milvus, Qdrant**.
- The core operations: **add, similarity search, delete**, and **metadata filtering**.
- **Persistence** (don't lose your index) and a decision guide for choosing a store.

---

## 🧠 Intuition First (Why This Exists)

You've turned thousands of chunks into vectors. Now a query comes in, you embed it, and you need the *most similar* stored vectors. The naive approach — compute the distance from the query to **every** stored vector and sort — is called a **flat / brute-force** search. It's exact, but it's `O(N)` per query: with 10 million vectors, every single search touches all 10 million. That's too slow for interactive apps.

A **vector store** is a database purpose-built for this one job: store many high-dimensional vectors (plus their text and metadata) and answer *"give me the k nearest neighbors to this vector"* in milliseconds, even over millions of items. It does this with an **Approximate Nearest Neighbor (ANN) index** — a clever data structure that finds *almost* the true nearest neighbors while looking at only a tiny fraction of the data.

> 🧠 **Analogy — finding a house in a city.** Brute force is knocking on every door in the country to find the house most like yours. ANN is using a map: jump to the right city (coarse step), then the right neighborhood, then check just the few houses on that street. You might occasionally miss a near-identical house one street over (that's the "approximate" part), but you find an excellent match ~1000× faster.

Why not a regular SQL database with a "similarity" column? Because SQL indexes (B-trees) accelerate *equality* and *range* queries on scalar columns. They have no notion of "closeness in 1536-dimensional space." Vector stores add the missing piece: a spatial index over vectors.

```mermaid
flowchart LR
    Q["Query vector"] --> VS["Vector Store"]
    subgraph VS["Vector Store"]
        IDX["ANN Index<br/>(HNSW / IVF / flat)"]
        PAY["Payload store<br/>text + metadata + id"]
    end
    VS --> R["Top-k neighbors<br/>(id, text, metadata, score)"]

    classDef store fill:#cfe8ff,stroke:#1565c0,color:#000
    class IDX,PAY store
```
*Notice: a vector store holds **two** things per record — the vector (for the index) and the payload (the original chunk text + metadata you'll feed to the LLM and filter on). It's not just a math structure; it's a database.*

---

## 🏗️ Mental Model

Picture the store as three layers stacked together:

```mermaid
flowchart TB
    subgraph Architecture["Vector store, conceptually"]
        direction TB
        L3["<b>API layer</b><br/>add_documents · similarity_search · delete · filter"]
        L2["<b>ANN index</b><br/>graph or partitions over vectors<br/>→ fast top-k"]
        L1["<b>Storage layer</b><br/>vectors + payload (text, metadata)<br/>on disk / memory / managed cloud"]
    end
    L3 --> L2 --> L1

    classDef api fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef idx fill:#fff3cd,stroke:#f57f17,color:#000
    classDef sto fill:#cfe8ff,stroke:#1565c0,color:#000
    class L3 api
    class L2 idx
    class L1 sto
```
*Notice: LangChain's `VectorStore` abstraction gives you a **uniform API layer** (top) over wildly different index + storage layers underneath. You learn one interface; you can swap Chroma for Qdrant for Pinecone by changing a few lines.*

The key tension that defines every vector store decision is the **ANN triangle**: you can optimize for any two of *recall* (did I find the true nearest neighbors?), *speed* (queries per second), and *memory* (RAM footprint) — but pushing one usually costs another. Index choice and its parameters are how you pick your point on that triangle.

---

## ⚙️ How It Works — ANN Indexes (intuition level)

You don't need the math, but you must understand the three families because they explain the speed/accuracy/memory knobs you'll tune.

```mermaid
flowchart TB
    subgraph FLAT["🟦 FLAT (brute force)"]
        F["Compare query to<br/>EVERY vector"]
        F --> FR["✅ exact / 100% recall<br/>❌ O(N) — slow at scale<br/>👍 great for &lt; ~50k vectors"]
    end
    subgraph IVF["🟨 IVF (inverted file / partitions)"]
        I["1 · cluster vectors into 'cells'<br/>2 · search only the few<br/>cells nearest the query"]
        I --> IR["✅ fast, low memory<br/>⚠️ recall depends on #cells probed<br/>👍 huge static datasets"]
    end
    subgraph HNSW["🟩 HNSW (hierarchical graph)"]
        H["Multi-layer 'small-world' graph;<br/>hop greedily toward the query<br/>from coarse → fine layers"]
        H --> HR["✅ excellent recall + very fast<br/>❌ high memory; slower inserts<br/>👍 the modern default"]
    end

    classDef flat fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef ivf fill:#fff3cd,stroke:#f57f17,color:#000
    classDef hnsw fill:#d4f4dd,stroke:#2e7d32,color:#000
    class F,FR flat
    class I,IR ivf
    class H,HR hnsw
```
*Notice the trade-offs: **flat** is exact but slow; **IVF** is memory-light and fast but you must tune how many partitions to probe; **HNSW** gives the best recall/speed combo at the cost of RAM and slower writes. HNSW is the default in Chroma, Qdrant, Weaviate, and pgvector ≥ 0.5.*

### The two knobs you'll actually touch

- **HNSW:** `ef_construction` / `M` (build-time: bigger = better graph, slower build, more memory) and `ef_search` (query-time: bigger = higher recall, slower query). Raise `ef_search` if recall is poor; lower it if queries are too slow.
- **IVF:** `nlist` (number of partitions) and `nprobe` (how many to search). Raise `nprobe` for recall, lower for speed.

> 🐛 **ANN is *approximate*.** With default settings you might miss a true top-k neighbor occasionally. For correctness-critical use (legal, medical) either use a flat index, raise `ef_search`/`nprobe`, or over-fetch (`k=50`) and rerank (see [07 · Advanced RAG](./07-advanced-rag.md)).

---

## ⚖️ Choosing a Vector Store

There is no single "best" store — there's the best store *for your constraints*. Here's the honest comparison.

| Store | Type | Best for | Persistence | Metadata filtering | Notes |
|---|---|---|---|---|---|
| **Chroma** | Embedded / local-first (server mode too) | Prototyping, small–mid apps, learning | In-process or `persist_directory` (disk) | ✅ Rich (`where` / `where_document`) | Easiest to start; `pip install`, zero infra. Default in this handbook. |
| **FAISS** | In-memory library (Meta) | Fast local experiments, batch similarity | Manual `save_local` / `load_local` (disk) | ⚠️ Limited (post-filter / via `docstore`) | Blazing fast, no server, but it's a *library* not a DB — no concurrent writes, you manage persistence. |
| **pgvector** | Postgres extension | Teams already on Postgres; transactional apps | ✅ Durable (it's Postgres) | ✅ Full SQL `WHERE` | Vectors live next to your relational data; one system to operate. HNSW since 0.5. |
| **Pinecone** | Managed cloud (serverless) | Production, hands-off scaling | ✅ Fully managed | ✅ Metadata filters | No infra to run; pay per usage; great DX. Proprietary/SaaS. |
| **Weaviate** | Open-source + managed | Hybrid search, modules, GraphQL | ✅ Durable | ✅ Rich + built-in hybrid (BM25+vector) | Strong hybrid-search story out of the box. |
| **Milvus** | Open-source, distributed | Billions of vectors, high scale | ✅ Durable, clustered | ✅ Scalar filters | Heavyweight; for very large deployments. Zilliz = managed Milvus. |
| **Qdrant** | Open-source + managed (Rust) | Production with strong filtering | ✅ Durable | ✅ Excellent payload filtering & indexing | Fast, ergonomic API, great filtered-search performance. |

```mermaid
flowchart TD
    START{"Choosing a<br/>vector store"} --> Q1{"Prototyping<br/>or learning?"}
    Q1 -->|yes| CHROMA["Chroma<br/>(local, zero infra)"]
    Q1 -->|no| Q2{"Want zero ops /<br/>fully managed?"}
    Q2 -->|yes| MANAGED["Pinecone / Qdrant Cloud /<br/>Weaviate Cloud / Zilliz"]
    Q2 -->|no| Q3{"Already running<br/>Postgres?"}
    Q3 -->|yes| PG["pgvector<br/>(one system to operate)"]
    Q3 -->|no| Q4{"Billions of vectors /<br/>extreme scale?"}
    Q4 -->|yes| MILVUS["Milvus / Qdrant<br/>(self-hosted, clustered)"]
    Q4 -->|no| Q5{"Need strong filtering<br/>or hybrid search?"}
    Q5 -->|yes| QW["Qdrant / Weaviate"]
    Q5 -->|no| QDRANT["Qdrant / Chroma server"]

    classDef d fill:#fff3cd,stroke:#f57f17,color:#000
    classDef r fill:#d4f4dd,stroke:#2e7d32,color:#000
    class START,Q1,Q2,Q3,Q4,Q5 d
    class CHROMA,MANAGED,PG,MILVUS,QW,QDRANT r
```
*Notice: the decision is driven by **operational** questions (managed vs self-hosted, existing infra, scale) more than by raw recall — at small/mid scale, most of these stores retrieve comparably. Start with Chroma to learn; move to a production store when ops/scale demands it.*

> 💡 **The migration is usually cheap.** Because LangChain's `VectorStore` interface is uniform, you can prototype on Chroma and switch to pgvector or Qdrant later by changing the constructor and re-ingesting. Don't over-optimize the choice on day one.

---

## 💻 Code Examples

### 1 — Create a store, add documents, search (Chroma)

> Use the dedicated **`langchain_chroma`** package — the old `langchain_community.vectorstores.Chroma` import is deprecated.

```python
from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma                 # pip install langchain-chroma chromadb
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

docs = [
    Document(page_content="Reset your password from Settings → Security.",
             metadata={"source": "help", "topic": "auth", "year": 2024}),
    Document(page_content="Refunds are issued within 30 days of purchase.",
             metadata={"source": "help", "topic": "billing", "year": 2023}),
    Document(page_content="Enable two-factor authentication for extra security.",
             metadata={"source": "blog", "topic": "auth", "year": 2024}),
]

# Build the store from documents. persist_directory => it survives process restarts.
store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="handbook_demo",
    persist_directory="./.chroma",                  # omit for in-memory only
    collection_metadata={"hnsw:space": "cosine"},   # use cosine distance (matches lesson 01)
)

# Similarity search: embeds the query for you, runs ANN, returns Documents.
results = store.similarity_search("how do I change my password?", k=2)
for d in results:
    print(d.page_content, "|", d.metadata)

# Want the distance/score too?
for doc, score in store.similarity_search_with_score("change my password", k=2):
    print(f"{score:.3f}  {doc.page_content}")
```

### 2 — Metadata filtering (the feature that makes RAG production-ready)

Pure vector similarity ignores structure. But real queries are often *"the latest auth docs"* or *"only from the legal team."* **Metadata filtering** combines semantic similarity with hard constraints — search *within* the subset that matches your filter.

```mermaid
flowchart LR
    Q["Query: 'security setup'"] --> SEM["Semantic search<br/>(nearest vectors)"]
    F["Filter:<br/>topic = 'auth'<br/>AND year ≥ 2024"] --> COMBINE
    SEM --> COMBINE{"Combine"}
    COMBINE --> R["Top-k that are BOTH<br/>semantically similar<br/>AND match the filter"]

    classDef f fill:#fff3cd,stroke:#f57f17,color:#000
    classDef s fill:#cfe8ff,stroke:#1565c0,color:#000
    class F f
    class SEM s
```
*Notice: filtering narrows the candidate set by exact attributes, then ranks by similarity — essential for multi-tenant apps (filter by `user_id`/`org_id`), freshness (filter by date), and access control (filter by permission).*

```python
# Chroma uses a Mongo-like filter dialect with operators ($eq, $gte, $in, $and, $or, …)
results = store.similarity_search(
    "security setup",
    k=3,
    filter={"$and": [
        {"topic": {"$eq": "auth"}},
        {"year":  {"$gte": 2024}},
    ]},
)
for d in results:
    print(d.page_content, "|", d.metadata)
# Only the 2024 'auth' chunks are eligible — the 2023 billing doc is excluded
# even if it were semantically close.
```

> ⚠️ **Filter syntax is store-specific.** Chroma uses `{"field": {"$op": value}}`; Qdrant uses its own `Filter`/`FieldCondition` model; pgvector filters are SQL `WHERE`. The *concept* is universal; the *dialect* differs. LangChain's `SelfQueryRetriever` ([lesson 05](./05-retrievers.md)) can generate these filters from natural language.

> 🐛 **Index your filter fields for speed.** Filtering on an unindexed metadata field forces the store to scan. In Qdrant create a payload index; in pgvector add a B-tree index on the column. Otherwise filtered search degrades as data grows.

### 3 — Add and delete after creation

```python
# Add more documents incrementally. Supply ids so you can update/delete later.
store.add_documents(
    documents=[Document(page_content="Use a strong, unique password.",
                        metadata={"source": "blog", "topic": "auth", "year": 2025})],
    ids=["sec-tip-1"],
)

# Delete by id (e.g., a document was removed from the source of truth)
store.delete(ids=["sec-tip-1"])

# Upsert pattern: deleting then re-adding the same id replaces the record.
# Many stores (Qdrant, Pinecone) upsert directly when you reuse an id.
```

> ✅ **Always pass stable `ids`** (e.g., a hash of source path + chunk index). Without ids you can't update or delete a specific chunk, and re-ingesting creates **duplicates** — a classic cause of the same passage appearing 3× in results.

### 4 — Persistence: don't rebuild your index every run

Re-embedding your whole corpus on every app start is slow and expensive. Persist once, load on startup.

```python
# --- Chroma: persist_directory handles it. Reconnect by pointing at the same dir + collection.
store = Chroma(
    collection_name="handbook_demo",
    embedding_function=embeddings,        # same model as ingestion!
    persist_directory="./.chroma",
)
print(store.similarity_search("password", k=1))   # works without re-adding docs

# --- FAISS: explicit save/load (it's an in-memory library).
from langchain_community.vectorstores import FAISS
faiss_store = FAISS.from_documents(docs, embeddings)
faiss_store.save_local("./faiss_index")
# later / on restart:
faiss_store = FAISS.load_local(
    "./faiss_index", embeddings,
    allow_dangerous_deserialization=True,   # only load indexes YOU created (pickle safety)
)
```

> 🐛 **FAISS `load_local` uses pickle.** `allow_dangerous_deserialization=True` is required and means *only load files you produced*. Never load a FAISS index from an untrusted source.

### 5 — A managed store (Qdrant) — same interface, different backend

```python
from langchain_qdrant import QdrantVectorStore     # pip install langchain-qdrant
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")  # or Qdrant Cloud URL + api_key
store = QdrantVectorStore.from_documents(
    docs,
    embedding=embeddings,
    collection_name="handbook_demo",
    url="http://localhost:6333",
)
# Identical method names — add_documents / similarity_search / delete / as_retriever.
```

### 6 — From store to retriever (the bridge to the rest of RAG)

Every vector store can become a `Retriever` — the standard, composable interface used everywhere downstream.

```python
retriever = store.as_retriever(
    search_type="mmr",                 # diversity-aware (see lesson 05)
    search_kwargs={"k": 4, "filter": {"topic": {"$eq": "auth"}}},
)
docs = retriever.invoke("password security")   # Runnable interface
```
*This `retriever` is what you pipe into a RAG chain in [06 · RAG Fundamentals](./06-rag-fundamentals.md). The vector store is the engine; the retriever is the steering wheel.*

---

## 🌍 Real-World Connection

A B2B SaaS company runs multi-tenant RAG over customer documents. They use **Qdrant** because of its strong filtered-search performance: every chunk carries `org_id`, `doc_id`, and `acl` metadata, and *every* query is filtered by the requesting org's `org_id` — semantic similarity **within** that tenant's data only. They index `org_id` as a payload field so filtering stays fast at 200M vectors. They started the project on Chroma in a notebook, validated the chunking and prompts, then swapped the constructor to Qdrant for production — the rest of the RAG chain didn't change, because both expose the same `VectorStore`/`Retriever` interface.

---

## ✅ Best Practices
- **Use cosine similarity** and normalized vectors (consistent with [lesson 01](./01-embeddings.md)); set the metric explicitly when creating the collection.
- **Pass stable `ids`** for every chunk so you can update/delete and avoid duplicates.
- **Always filter multi-tenant/permissioned queries by `org_id`/`user_id`/`acl`** — never rely on similarity alone for isolation.
- **Index the metadata fields you filter on** for fast filtered search.
- **Persist** your index; load it on startup rather than re-embedding.
- **Match the embedding model on read and write** — pass the *same* embeddings object when reconnecting.
- **Start with Chroma**, graduate to a production store (pgvector/Qdrant/Pinecone) when ops or scale require it.

## ❌ Anti-Patterns
- ❌ **Rebuilding the index on every request/restart** — catastrophic cost and latency.
- ❌ **Re-ingesting without ids**, creating duplicate chunks that flood results.
- ❌ **Relying on vector similarity alone for tenant isolation** — a security hole; always filter.
- ❌ **Using FAISS as a "database"** for concurrent, mutable, multi-process workloads — it's an in-memory library.
- ❌ **Mismatching the distance metric** to how the embeddings were trained/normalized (see [lesson 01](./01-embeddings.md)).
- ❌ **Picking Milvus/Pinecone "to be safe"** for a 5k-document demo — needless operational weight.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Same passage appears multiple times in results | Re-ingested without stable ids → duplicates | Use deterministic `ids`; delete-then-add (upsert) on re-ingest. |
| Index empty after restart | In-memory store, or wrong `persist_directory`/collection name | Persist (Chroma `persist_directory`, FAISS `save_local`); reconnect with the same name + embeddings. |
| `Dimension mismatch` error on add | Embedding model changed; vector length differs from collection | Recreate the collection at the new dimension; re-embed all docs. |
| Filtered search returns nothing | Wrong filter dialect or metadata key/type mismatch | Match the store's filter syntax; ensure metadata keys/types match exactly (e.g., int vs str year). |
| Filtered queries slow at scale | Filter field not indexed → full scan | Create a payload/column index on the field. |
| Recall feels low (misses obvious docs) | ANN approximation too aggressive | Raise `ef_search` (HNSW) / `nprobe` (IVF), or over-fetch + rerank. |
| `Permission`/pickle error loading FAISS | `allow_dangerous_deserialization` not set | Set it `True` for indexes you created; never load untrusted indexes. |

---

## 🛠️ Exercise / Mini-Challenge

1. **Filtered semantic search.** Ingest 6 `Document`s with `topic` and `year` metadata into Chroma. Run a query with no filter, then the same query filtered to `year >= 2024`. Confirm the result set shrinks correctly. *(Hint: Chroma filter `{"year": {"$gte": 2024}}`.)*
2. **Persistence proof.** Build a Chroma store with `persist_directory`, exit the process, then in a fresh script reconnect (no `add_documents`) and run a search. Confirm it returns results from disk.
3. **Swap the backend.** Take the working Chroma example and re-run it against FAISS (`FAISS.from_documents`) — change *only* the store constructor and persistence calls. Notice the search code is identical. *(Solution sketch: `similarity_search`/`as_retriever` are unchanged; only construction + save/load differ.)*

---

## 🎯 Key Takeaways
- A **vector store** stores vectors + payload and answers nearest-neighbor queries fast via an **ANN index**.
- **Flat** = exact but slow; **IVF** = partitioned, memory-light; **HNSW** = the high-recall, fast modern default (more RAM, slower writes). ANN is *approximate* — tune `ef_search`/`nprobe` for recall.
- The store choice is mostly **operational** (managed vs self-hosted, existing infra, scale); start with **Chroma**, graduate as needed. LangChain's uniform interface makes migration cheap.
- **Metadata filtering** turns semantic search into production search (multi-tenancy, freshness, access control) — and you must index filter fields.
- **Persist** your index, use **stable ids**, and **match the embedding model** on read and write.

## 🔗 Related Topics
- Previous: [01 · Embeddings](./01-embeddings.md) — what's stored and how distance is measured.
- Next: [03 · Document Loaders](./03-document-loaders.md) — where the documents (and metadata) come from.
- [05 · Retrievers](./05-retrievers.md) — `as_retriever`, MMR, self-querying, hybrid search built on the store.
- [07 · Advanced RAG](./07-advanced-rag.md) — over-fetch + rerank to recover ANN recall; hybrid (vector + keyword) search.
- [11 · Scaling](../11-production/02-scaling-considerations.md) — operating vector stores at scale.

## 📚 Interview Notes / Further Reading
- **"What is a vector store and why not just SQL?"** A database with a spatial (ANN) index over high-dimensional vectors plus a payload store. SQL B-trees accelerate equality/range on scalars, not "closeness" in vector space.
- **"Explain HNSW vs IVF vs flat."** Flat = exact brute force (`O(N)`); IVF = cluster into partitions, search a few (low memory, tunable recall via `nprobe`); HNSW = navigable small-world graph, greedy hops (best recall/speed, high RAM, slower inserts).
- **"How do you handle multi-tenant RAG?"** Tag every chunk with `org_id` and filter every query by it; index the field; never rely on similarity alone for isolation.
- **"How do you avoid duplicate chunks?"** Deterministic ids + upsert (delete-then-add) on re-ingest.
- Docs: [LangChain Vector Stores](https://python.langchain.com/docs/concepts/vectorstores/), [Chroma integration](https://python.langchain.com/docs/integrations/vectorstores/chroma/), [pgvector](https://github.com/pgvector/pgvector), [Qdrant](https://qdrant.tech/documentation/).
