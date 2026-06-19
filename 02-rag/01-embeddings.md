# Embeddings

> **Level:** 🟢 Beginner
> **Section:** 02-rag · **Prerequisites:** [01 · LangChain Core / Models](../01-langchain-core/01-models-and-providers.md), [RAG section overview](./README.md)
> **You'll be able to:** turn text into vectors, reason about semantic similarity geometrically, choose an embedding model on quality/cost/latency trade-offs, and embed efficiently with batching and caching.

## 📌 What You'll Learn
- What an **embedding** actually is, and why "meaning becomes geometry."
- The **vector-space intuition**: nearby vectors mean similar text.
- **Cosine vs dot product vs Euclidean** distance — when each matters and why normalization ties them together.
- How **embedding models and dimensions** differ, and how to pick one (quality / cost / latency / dimension).
- How to **batch** embedding calls and **cache** them with `CacheBackedEmbeddings`.

---

## 🧠 Intuition First (Why This Exists)

Computers compare numbers trivially and text terribly. `"car" == "automobile"` is `False` to a string comparator, even though they mean the same thing. Keyword search has the same blindness: search "how do I reset my password" and a document titled "credential recovery procedure" never shows up, because they share no words.

**Embeddings solve this by turning text into a list of numbers (a *vector*) such that text with similar *meaning* lands at similar *positions* in space.** Once meaning is geometry, "are these two things similar?" becomes "are these two points close together?" — a question computers answer instantly.

> 🧠 **Analogy — a library with no labels, only a map.** Imagine a giant warehouse where every book is placed so that books about similar topics sit physically near each other: all the Roman-history books in one corner, all the dessert cookbooks in another, with "Italian cooking" sitting *between* Italian-history and Mediterranean-cookbook shelves. To find books like the one in your hand, you don't read titles — you just walk to where it sits and grab its neighbors. An embedding model is the librarian that assigns every piece of text a *coordinate* in this warehouse. That coordinate **is** the embedding.

Before embeddings, "semantic search" meant brittle keyword tricks (synonym lists, stemming, TF-IDF). Embeddings replaced all of that with a single learned function `text → vector` that captures meaning, paraphrase, and even cross-language similarity.

```mermaid
flowchart LR
    T["Text:<br/>'How do I reset<br/>my password?'"] --> M["Embedding Model<br/>(a learned function)"]
    M --> V["Vector:<br/>[0.021, -0.88, 0.13,<br/>..., 0.47]<br/>(e.g. 1536 numbers)"]
    V --> S["A point in<br/>high-dimensional space"]

    classDef model fill:#cfe8ff,stroke:#1565c0,color:#000
    class M model
```
*Notice: the output is always a fixed-length list of floats — the same length for any input, from one word to a whole paragraph. That fixed length is the embedding **dimension**.*

---

## 🏗️ Mental Model

Think of an embedding model as a function that drops every text onto a map. The map has **far more than two dimensions** (often 384, 768, 1536, or 3072), but the 2-D picture below captures the only rule that matters: **similar meaning → small distance; different meaning → large distance.**

```mermaid
flowchart TB
    subgraph Space["2-D slice of embedding space (real space is 100s–1000s of dims)"]
        direction LR
        A(("🐶 'puppy'"))
        B(("🐕 'dog'"))
        C(("🐈 'cat'"))
        D(("🚗 'sedan'"))
        E(("🚙 'SUV'"))
    end

    A -. "tiny distance<br/>(very similar)" .- B
    B -. "small distance<br/>(both pets)" .- C
    C == "large distance<br/>(unrelated)" === D
    D -. "tiny distance" .- E
```
*Notice: 'puppy' and 'dog' are nearly on top of each other; 'dog' and 'cat' are close (both animals); the vehicles cluster on the far side. **Retrieval is just "find the nearest neighbors to the query point."***

The famous demonstration of this geometry is **vector arithmetic**: in a good embedding space, `vector("king") - vector("man") + vector("woman") ≈ vector("queen")`. You won't compute analogies in production, but it tells you something profound — *directions* in the space encode *concepts* (gender, plurality, sentiment), not just clusters. That is why paraphrases, translations, and conceptually-related-but-different-wording texts all land near each other.

> 🧠 **The one rule to remember:** retrieval quality is entirely about whether the right document's vector is *close* to the query's vector. Everything else in this section (chunking, models, distance metrics) exists to make that proximity meaningful.

---

## ⚙️ How It Works

### From text to vector

An embedding model is a neural network (usually a Transformer encoder) trained on enormous text corpora so that texts appearing in similar contexts get similar vectors. You don't train it — you *call* it. Input text in, fixed-length vector out.

### Measuring "closeness": three distance metrics

Once you have two vectors, you need a number for *how close* they are. Three metrics dominate:

```mermaid
flowchart TB
    subgraph metrics["How we measure 'similarity' between two vectors A and B"]
        COS["<b>Cosine similarity</b><br/>angle between vectors<br/>range −1 … 1 (1 = identical direction)<br/>ignores magnitude"]
        DOT["<b>Dot product</b><br/>cosine × magnitudes<br/>rewards both alignment AND length"]
        EUC["<b>Euclidean (L2)</b><br/>straight-line distance<br/>0 = identical (smaller = closer)"]
    end
    COS -. "if vectors are<br/>length-normalized" .- DOT
    DOT -. "monotonic with" .- EUC

    classDef m fill:#fff3cd,stroke:#f57f17,color:#000
    class COS,DOT,EUC m
```
*Notice: when vectors are **normalized to unit length**, cosine similarity, dot product, and (the ranking from) Euclidean distance all agree — they pick the same nearest neighbors. That's why normalization is such a recurring theme.*

| Metric | Formula (conceptually) | What it captures | Range | "Closer" means |
|---|---|---|---|---|
| **Cosine similarity** | `A·B / (‖A‖‖B‖)` | *Direction only* — the angle | −1 to 1 | value near **1** |
| **Dot product** | `A·B` = `Σ aᵢ·bᵢ` | Direction **and** magnitude | unbounded | **larger** value |
| **Euclidean (L2)** | `√Σ (aᵢ − bᵢ)²` | Straight-line distance | 0 to ∞ | value near **0** |

**Which should you use?**
- **Cosine** is the default for text retrieval. We care about *what a text is about* (direction), not *how long it is* (magnitude). Two paragraphs on the same topic should match even if one is twice as long.
- **Dot product** is mathematically identical to cosine *when vectors are normalized*. Some models (e.g. OpenAI's) return already-normalized vectors, so vector stores often use dot product as a faster equivalent.
- **Euclidean** is fine for normalized vectors (it produces the same ranking as cosine) but can behave unintuitively on un-normalized ones.

> 🐛 **The metric must match how the model was trained and how you store vectors.** If a model was trained for cosine similarity but your vector store is configured for Euclidean on *un-normalized* vectors, your "nearest neighbors" can be subtly wrong. Most LangChain vector stores let you set the distance metric (`collection_metadata={"hnsw:space": "cosine"}` in Chroma, the `distance_strategy` arg in FAISS, etc.). **Pick cosine unless you have a reason not to.**

### Normalization

**Normalizing** a vector means scaling it to length 1 (dividing by its magnitude) while keeping its direction. After normalization, dot product *equals* cosine similarity and Euclidean ranking matches cosine ranking — the three metrics collapse into one consistent notion of closeness. Many production models normalize for you; some local models (e.g. via `sentence-transformers`) expose a `normalize_embeddings=True` flag.

```mermaid
flowchart LR
    R["Raw vector<br/>length = 4.2<br/>direction = ↗"] -->|"÷ length"| N["Normalized vector<br/>length = 1.0<br/>direction = ↗ (unchanged)"]
    N --> EQ["Now: dot product = cosine<br/>and L2 ranking = cosine ranking"]

    classDef step fill:#d4f4dd,stroke:#2e7d32,color:#000
    class R,N,EQ step
```
*Notice: normalization throws away length but **keeps direction** — and for semantic search, direction is the meaning.*

---

## 💻 Code Examples

### 1 — Minimal: embed a query and some documents

LangChain wraps every provider behind one `Embeddings` interface with two core methods: `embed_query(text)` (for a single search query) and `embed_documents([texts])` (for a batch of documents). They're separated because some models embed queries and documents slightly differently (asymmetric models).

```python
from dotenv import load_dotenv
load_dotenv()  # loads OPENAI_API_KEY / ANTHROPIC_API_KEY from .env — never hard-code keys

from langchain_openai import OpenAIEmbeddings

# A modern OpenAI embedding model. text-embedding-3-small is cheap and strong.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Embed a single query → one vector
qvec = embeddings.embed_query("How do I reset my password?")
print(type(qvec), len(qvec))         # <class 'list'> 1536
print(qvec[:5])                      # [0.013, -0.041, ...] first 5 of 1536 floats

# Embed multiple documents → list of vectors (one per document)
docs = [
    "To recover your account, use the credential recovery page.",
    "Our return policy allows refunds within 30 days.",
    "Reset your password from Settings → Security.",
]
dvecs = embeddings.embed_documents(docs)
print(len(dvecs), len(dvecs[0]))     # 3 1536
```

> 💡 You almost never call `embed_query`/`embed_documents` by hand in a finished app — the **vector store** (next lesson) calls them for you. But doing it manually once makes the rest of RAG demystified.

### 2 — Measure similarity yourself (to *see* the geometry)

```python
import numpy as np

def cosine_similarity(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

query = embeddings.embed_query("How do I reset my password?")
for text, vec in zip(docs, dvecs):
    print(f"{cosine_similarity(query, vec):.3f}  {text}")

# Expected (illustrative):
# 0.612  To recover your account, use the credential recovery page.
# 0.118  Our return policy allows refunds within 30 days.
# 0.781  Reset your password from Settings → Security.
```
*The password-reset sentence scores highest, the credential-recovery one is close behind (paraphrase!), and the return-policy sentence is far away — even though **none** of them except the literal match share many keywords with the query. That gap is the entire value of embeddings.*

### 3 — A different provider, same interface

The whole point of the `Embeddings` abstraction is provider-portability. Swap the import and the rest of your RAG code is unchanged.

```python
# Anthropic does not ship a first-party text-embedding model; for Claude-centric
# stacks a common choice is Voyage AI (recommended by Anthropic) or a local model.
from langchain_voyageai import VoyageAIEmbeddings        # pip install langchain-voyageai
voyage = VoyageAIEmbeddings(model="voyage-3")            # needs VOYAGE_API_KEY

# Fully local / offline — no API cost, runs on your machine (great for prototyping & privacy)
from langchain_huggingface import HuggingFaceEmbeddings  # pip install langchain-huggingface
local = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  # 384-dim, tiny & fast
    encode_kwargs={"normalize_embeddings": True},         # return unit-length vectors
)

# Every one of these exposes the SAME .embed_query / .embed_documents methods.
```

> ⚠️ **Provider note (Anthropic/Claude stacks):** Claude is a *chat* model — Anthropic does not provide a text-embedding endpoint. If your generation model is Claude, you still need a separate embedding provider for RAG (Voyage AI, OpenAI, Cohere, or a local `sentence-transformers` model are all common). The chat model and the embedding model are independent choices.

### 4 — Batching: embed thousands of chunks efficiently

`embed_documents` already accepts a list, and providers batch internally — but you control how many texts you hand it at once. For large ingests, send chunks in reasonable batches so you stay under request size/token limits and can show progress / handle retries.

```python
from itertools import islice

def batched(iterable, size):
    """Yield successive chunks of `size` from an iterable."""
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch

all_chunks = [f"chunk number {i} about various topics" for i in range(10_000)]

all_vectors = []
for batch in batched(all_chunks, 256):       # 256 texts per request is a safe default
    all_vectors.extend(embeddings.embed_documents(batch))

print(len(all_vectors))  # 10000
```

> ✅ Batching matters because embedding APIs are **network round-trips**. One request for 256 texts is ~256× cheaper in latency than 256 requests for one text each. Tune batch size down if you hit token-per-request limits, up if you're throughput-bound.

For high-throughput pipelines, use the async interface so requests overlap:

```python
import asyncio

async def embed_all_async(chunks, size=256):
    out = []
    for batch in batched(chunks, size):
        out.extend(await embeddings.aembed_documents(batch))   # non-blocking
    return out

# vectors = asyncio.run(embed_all_async(all_chunks))
```

### 5 — Caching embeddings with `CacheBackedEmbeddings`

Embedding the *same text* twice wastes money and time. During development you re-run ingestion constantly; in production, documents often overlap between runs. `CacheBackedEmbeddings` wraps any embedder and stores results keyed by a hash of the text — second time around, it's a cache hit, no API call.

```mermaid
flowchart LR
    TXT["Text to embed"] --> CACHE{"In cache?<br/>(hash of text)"}
    CACHE -->|hit| HIT["Return stored vector<br/>(0 API calls, instant)"]
    CACHE -->|miss| API["Call underlying<br/>embedding model"]
    API --> STORE["Write vector → cache"]
    STORE --> RET["Return vector"]

    classDef hit fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef miss fill:#fff3cd,stroke:#f57f17,color:#000
    class HIT hit
    class API,STORE miss
```
*Notice: caching keys on the **text content**, not position. Re-running ingestion on a document where only one paragraph changed re-embeds only that paragraph.*

```python
from langchain.embeddings import CacheBackedEmbeddings
from langchain.storage import LocalFileStore   # persists cache to disk between runs

store = LocalFileStore("./.cache/embeddings")  # any ByteStore works (Redis, in-memory, …)

cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
    underlying_embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
    document_embedding_cache=store,
    namespace="text-embedding-3-small",  # ⚠️ include the model name! (see pitfall below)
)

# First call → hits the API and writes to cache
v1 = cached_embeddings.embed_documents(["the cache test sentence"])
# Second identical call → served from disk, no API call, ~instant
v2 = cached_embeddings.embed_documents(["the cache test sentence"])
assert v1 == v2
```

> 🐛 **Always set `namespace` to the model name.** The cache keys on text only. If you switch from `text-embedding-3-small` (1536-dim) to a 3072-dim model but reuse the same namespace, you'll serve *stale vectors from the old model*, silently corrupting your index. Namespacing by model prevents cross-contamination.

> ⚠️ **Query embeddings are not cached by default.** `from_bytes_store` caches *document* embeddings only (the expensive bulk side). Pass `query_embedding_cache=...` if you also want to cache queries — useful when the same queries recur.

---

## 🌍 Real-World Connection

A support-chatbot team ingests 40,000 help-center articles. They chunk each article (next two lessons), then call `embed_documents` in batches of 512, wrapped in `CacheBackedEmbeddings` so nightly re-ingests only re-embed changed articles — cutting their embedding bill by ~95% after the first run. They chose `text-embedding-3-small` (1536-dim) over the `-large` model because, on their own eval set, recall was within 1% but cost was 6× lower and latency noticeably better. They store normalized vectors with **cosine** similarity. The model that powers the chatbot's *answers* is Claude — completely separate from the embedding model — which is the normal arrangement: **embed with one model, generate with another.**

---

## ✅ Best Practices
- **Use the same embedding model for ingestion and querying.** This is non-negotiable — different models produce incompatible spaces. (See the pitfalls table.)
- **Default to cosine similarity** and use normalized vectors unless you have a measured reason to differ.
- **Batch `embed_documents`** (128–512 texts/request) for ingestion; use the async API for throughput.
- **Cache document embeddings** with `CacheBackedEmbeddings`, namespaced by model name.
- **Pin the model version/name** in config. Treat "which embedding model" as a versioned decision — changing it means re-embedding everything.
- **Evaluate on *your* data.** Pick the model on retrieval recall over your own queries, not leaderboard scores alone.
- **Mind your dimensions.** Higher dimension ≈ slightly better quality but more storage and slower search. Some models (e.g. `text-embedding-3-*`) support `dimensions=` to truncate for a quality/size trade-off.

## ❌ Anti-Patterns
- ❌ **Embedding raw, un-chunked documents.** A 50-page PDF as one vector is a blurry average of everything; retrieval can't pinpoint the relevant passage. Chunk first (lesson 04).
- ❌ **Mixing models across the index.** Re-embedding *some* docs with a new model while leaving others on the old one yields a fractured space.
- ❌ **Comparing similarity scores across different models.** A cosine of 0.8 in one model is not "more similar" than 0.7 in another; scores are only comparable *within the same model*.
- ❌ **Calling `embed_documents` one text at a time in a loop** when you could batch — slow and expensive.
- ❌ **Treating embeddings as human-readable.** The individual numbers mean nothing on their own; only *relative distances* are meaningful.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Retrieval returns irrelevant chunks for clearly-related queries | Different embedding model (or version) used at ingest vs query | Re-embed the corpus with the **exact** model used at query time; pin the model name. |
| Dimension-mismatch error when adding to the vector store | Switched models; new vectors have a different length than the index | Recreate the collection with the new dimension and re-ingest everything. |
| Similarity scores all bunched near a high value (e.g. 0.7–0.9) | Normal for some models — absolute scores are model-specific | Use **relative** ranking, not an absolute threshold; if you need a threshold, calibrate it on your data. |
| Cache returns wrong/old vectors after a model change | `namespace` not set (or reused) across models | Set `namespace="<model-name>"`; bump it whenever the model changes. |
| Huge embedding bill / slow ingest | One API call per text; no caching | Batch `embed_documents`; wrap in `CacheBackedEmbeddings`. |
| Local model is slow on big batches | Running on CPU | Pass `model_kwargs={"device": "cuda"}` (or `"mps"` on Apple Silicon) to `HuggingFaceEmbeddings`. |

---

## 🛠️ Exercise / Mini-Challenge

1. **See the space.** Embed these five strings and print the full cosine-similarity matrix:
   `["dog", "puppy", "cat", "car", "I love my pet"]`. Confirm dog↔puppy is highest and dog↔car is lowest. *(Hint: reuse the `cosine_similarity` helper above; loop over all pairs.)*
2. **Normalization check.** Embed one sentence, manually normalize the vector (`v / np.linalg.norm(v)`), and verify the normalized vector's length is `1.0` and its cosine similarity to the original is `1.0` (direction unchanged).
3. **Caching payoff.** Embed 1,000 identical sentences twice, once with a plain `OpenAIEmbeddings` and once with `CacheBackedEmbeddings`. Time both runs. *(Solution sketch: the cached second pass should be near-instant; use `time.perf_counter()` around each.)*

---

## 🎯 Key Takeaways
- An **embedding** is a fixed-length vector that places text by *meaning*, so semantic similarity becomes geometric proximity.
- **Cosine similarity** is the default text metric; with **normalized** vectors, cosine, dot product, and Euclidean ranking all agree.
- The **same embedding model must be used for ingest and query** — this is the #1 RAG bug.
- Choose a model on a **quality / cost / latency / dimension** trade-off, evaluated on *your* data; pin and version that choice.
- **Batch** document embeddings and **cache** them (`CacheBackedEmbeddings`, namespaced by model) to save time and money.

## 🔗 Related Topics
- Next: [02 · Vector Stores](./02-vector-stores.md) — where these vectors live and how they're searched fast.
- [04 · Text Splitters](./04-text-splitters.md) — *what* you embed (chunks) matters as much as the model.
- [05 · Retrievers](./05-retrievers.md) — the query-time component that uses embeddings to fetch chunks.
- [06 · RAG Fundamentals](./06-rag-fundamentals.md) — embeddings in the full pipeline.
- [11 · Cost Optimization](../11-production/04-cost-optimization.md) — embedding cost at scale.

## 📚 Interview Notes / Further Reading
- **"What is an embedding?"** A learned function mapping text to a fixed-length vector such that semantically similar text maps to nearby vectors; similarity is measured geometrically (usually cosine).
- **"Cosine vs dot product vs Euclidean?"** Cosine = angle (magnitude-invariant), dot = cosine×magnitudes, Euclidean = straight-line distance. For **normalized** vectors they induce the same ranking; cosine is the safe default for text.
- **"Why must ingest and query use the same model?"** Different models produce different geometric spaces; a query vector from model A is meaningless against documents embedded by model B.
- **"How do you pick an embedding model?"** Evaluate retrieval recall on your own queries; trade quality against cost, latency, and dimension (storage/speed). Consider MTEB as a starting signal, not gospel.
- Docs: [LangChain Embeddings](https://python.langchain.com/docs/concepts/embedding_models/), [CacheBackedEmbeddings](https://python.langchain.com/docs/how_to/caching_embeddings/), and the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) for model comparisons.
