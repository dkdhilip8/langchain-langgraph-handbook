# Advanced RAG — Fixing the Failure Modes

> **Level:** 🔴 Advanced
> **Section:** 02-rag · **Prerequisites:** [RAG Fundamentals](./06-rag-fundamentals.md), [Retrievers](./05-retrievers.md), [Embeddings](./01-embeddings.md), [Text Splitters](./04-text-splitters.md)
> **You'll be able to:** diagnose *which* part of a RAG pipeline is failing and apply the right technique — query transformation, hybrid search, reranking, compression, or smarter indexing — organized into a clean pre-retrieval / retrieval / post-retrieval / generation taxonomy.

## 📌 What You'll Learn

- A **taxonomy** for every advanced-RAG technique: where in the pipeline it intervenes and what failure it fixes
- **Pre-retrieval**: query rewriting, **HyDE**, multi-query, decomposition, step-back prompting
- **Retrieval**: **hybrid search** (dense + sparse/BM25), **RAG-fusion**, metadata / self-query filtering, parent-document & multi-vector, semantic chunking
- **Post-retrieval**: **reranking** (cross-encoder / Cohere Rerank), **contextual compression**
- **Generation**: grounding, citations, and a pointer to evaluating retrieval quality
- How to choose techniques by **symptom**, not by hype

---

## 🧠 Intuition First (Why This Exists)

Naive RAG ([06-rag-fundamentals](./06-rag-fundamentals.md)) embeds the question, grabs the top-`k` nearest chunks, stuffs them in the prompt, and generates. It works on easy questions and fails on hard ones in three predictable ways: **bad retrieval, context stuffing, hallucination.**

Advanced RAG is not one technique — it's a **toolbox of interventions**, each targeting a specific weak point in that pipeline. The mistake beginners make is bolting on a reranker because a blog post said to, when their actual problem is that the user's question never matched the source vocabulary in the first place. The right mental move is diagnostic:

> 🧠 **The doctor analogy.** Naive RAG is a single over-the-counter pill. Advanced RAG is a diagnosis. You don't prescribe a reranker (a *post-retrieval* fix) for a query-mismatch problem (a *pre-retrieval* disease) any more than you'd prescribe cough syrup for a broken leg. **Find where it hurts, then pick the technique that operates there.**

The single most useful organizing idea in this whole topic: **every technique slots into one of four stages.** Learn the stages and the techniques organize themselves.

---

## 🏗️ Mental Model — The Advanced-RAG Taxonomy

```mermaid
flowchart TD
    Q["User Query"] --> PRE

    subgraph PRE["1 · PRE-RETRIEVAL — improve the query/index"]
        direction TB
        P1["Query rewriting"]
        P2["HyDE (hypothetical doc)"]
        P3["Multi-query"]
        P4["Decomposition"]
        P5["Step-back prompting"]
        P6["Semantic chunking (index-time)"]
    end

    PRE --> RET

    subgraph RET["2 · RETRIEVAL — get better candidates"]
        direction TB
        R1["Hybrid search (dense + BM25)"]
        R2["RAG-fusion (multi-query + RRF)"]
        R3["Metadata / self-query filter"]
        R4["Parent-document / multi-vector"]
    end

    RET --> POST

    subgraph POST["3 · POST-RETRIEVAL — refine candidates"]
        direction TB
        O1["Reranking (cross-encoder / Cohere)"]
        O2["Contextual compression"]
    end

    POST --> GEN

    subgraph GEN["4 · GENERATION — answer faithfully"]
        direction TB
        G1["Grounded prompt"]
        G2["Citations"]
        G3["Faithfulness eval"]
    end

    GEN --> A["Grounded, cited answer"]

    classDef pre fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef ret fill:#fff3cd,stroke:#f57f17,color:#000
    classDef post fill:#f3e5f5,stroke:#7b1fa2,color:#000
    classDef gen fill:#e8f5e9,stroke:#2e7d32,color:#000
    class P1,P2,P3,P4,P5,P6 pre
    class R1,R2,R3,R4 ret
    class O1,O2 post
    class G1,G2,G3 gen
```
*Notice the pipeline only ever flows left-to-right through four stages. Any technique you read about lives in exactly one box. Map it before you adopt it.*

| Stage | Operates on | Fixes | Techniques |
|---|---|---|---|
| **Pre-retrieval** | the query (and the index) | vocabulary mismatch, vague/complex questions | rewriting, HyDE, multi-query, decomposition, step-back, semantic chunking |
| **Retrieval** | what comes back | recall gaps, missing exact terms, wrong scope | hybrid search, RAG-fusion, metadata filtering, parent-doc/multi-vector |
| **Post-retrieval** | the candidate set | precision, ranking, noise, token bloat | reranking, contextual compression |
| **Generation** | the final answer | faithfulness, traceability | grounding prompt, citations, eval |

---

## ⚙️ Stage 1 — Pre-Retrieval: Transform the Query

The core problem: **the user's question and the source text often don't share vocabulary or shape.** A user asks "how do I make the bot stop forgetting things?"; the docs say "conversation memory persistence." Embedding the raw question retrieves poorly. Pre-retrieval techniques reshape the query *before* it hits the index.

### Query rewriting

Use an LLM to rewrite a messy, conversational, or context-dependent question into a clean, keyword-rich search query. Especially vital in **chat**, where "what about the second one?" is meaningless without history.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o", temperature=0)

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's question into a standalone, search-optimized query. "
     "Resolve pronouns and references using the chat history. "
     "Output ONLY the rewritten query."),
    ("human", "Chat history:\n{history}\n\nQuestion: {question}"),
])

rewriter = rewrite_prompt | llm | StrOutputParser()
# rewriter.invoke({"history": "...discussing vector stores...",
#                  "question": "what about the second one?"})
#   -> "What are the trade-offs of using Pinecone as a vector store?"
```

### HyDE — Hypothetical Document Embeddings

A clever inversion. Questions and answers live in *different regions* of embedding space — a question rarely looks like the passage that answers it. **HyDE** asks the LLM to *hallucinate a plausible answer first*, then embeds **that** (which looks like a real document) to search. You're searching answer-space with an answer-shaped query.

```mermaid
flowchart LR
    Q["Question:<br/>'How does HyDE work?'"] --> LLM["LLM drafts a<br/>HYPOTHETICAL answer<br/>(may be wrong!)"]
    LLM --> H["Fake-but-plausible<br/>passage"]
    H --> E["Embed the passage"]
    E --> S["Similarity search<br/>(passage vs. real chunks)"]
    S --> R["Real, relevant chunks"]

    classDef warn fill:#fff3cd,stroke:#f57f17,color:#000
    class LLM,H warn
```
*Notice we embed the **hypothetical answer**, not the question. The draft can contain factual errors — that's fine; its job is to land in the right neighborhood of embedding space, where the real, correct chunks live.*

```python
from langchain_core.runnables import RunnablePassthrough

hyde_prompt = ChatPromptTemplate.from_template(
    "Write a short, plausible passage that would answer this question. "
    "Do not hedge; write as if from an authoritative document.\n\n"
    "Question: {question}\nPassage:"
)
generate_hyde_doc = hyde_prompt | llm | StrOutputParser()

# Search the store using the hypothetical passage instead of the raw question.
hyde_retriever = generate_hyde_doc | retriever  # retriever from your index
# docs = hyde_retriever.invoke("How does HyDE improve retrieval?")
```

> 🐛 HyDE shines on under-specified questions but can *hurt* on questions where the draft drifts off-topic. Measure before committing.

### Multi-query

One phrasing is a single shot at the index. **Multi-query** generates several paraphrases of the question, retrieves for each, and unions the results — widening recall so a stubborn answer caught by *some* phrasing makes it in.

```python
from langchain.retrievers.multi_query import MultiQueryRetriever

multi_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm,   # generates N alternative phrasings, retrieves each, dedups union
)
# docs = multi_retriever.invoke("What is task decomposition?")
```

### Decomposition

Complex questions ("Compare the memory and tool-calling approaches and say which suits a chatbot") bundle several sub-questions. A single retrieval can't serve all of them. **Decomposition** splits the question into sub-questions, retrieves + answers each, then synthesizes.

```mermaid
flowchart TD
    Q["Complex question"] --> D["LLM decomposes"]
    D --> S1["Sub-q 1"]
    D --> S2["Sub-q 2"]
    D --> S3["Sub-q 3"]
    S1 --> R1["retrieve + answer"]
    S2 --> R2["retrieve + answer"]
    S3 --> R3["retrieve + answer"]
    R1 --> SYN["Synthesize final answer"]
    R2 --> SYN
    R3 --> SYN
    SYN --> A["Comprehensive answer"]
```
*Notice each sub-question gets its **own** retrieval — that's the point. One broad query would under-serve every part.*

### Step-back prompting

Some questions are too specific to retrieve well ("Did the v0.3.2 patch change the default chunk_overlap?"). **Step-back** first asks a more general question ("How does chunk_overlap work and what's its default?"), retrieves the broader concept, and uses that grounding to answer the specific one.

```python
step_back_prompt = ChatPromptTemplate.from_template(
    "Given a specific question, write a more general 'step-back' question "
    "whose answer provides useful background.\n\nSpecific: {question}\nStep-back:"
)
step_back = step_back_prompt | llm | StrOutputParser()
# Retrieve for BOTH the original and the step-back question, then answer.
```

### Semantic chunking (index-time pre-processing)

Not every pre-retrieval fix is at query time. **How you chunk** during ingestion governs your retrieval ceiling. Fixed-size splitting can sever a thought mid-sentence. **Semantic chunking** splits at topic boundaries — where embedding similarity between adjacent sentences drops — so each chunk is one coherent idea.

```python
# pip install langchain-experimental
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

semantic_splitter = SemanticChunker(
    OpenAIEmbeddings(model="text-embedding-3-small"),
    breakpoint_threshold_type="percentile",  # split where similarity drops sharply
)
# chunks = semantic_splitter.split_documents(docs)
```

> 💡 Semantic chunking costs embeddings at ingest time and isn't always worth it. For most corpora, a well-tuned `RecursiveCharacterTextSplitter` ([04-text-splitters](./04-text-splitters.md)) is a strong, cheap baseline — reach for semantic chunking when boundary-spanning answers are a measured problem.

---

## ⚙️ Stage 2 — Retrieval: Get Better Candidates

### Hybrid search (dense + sparse/BM25)

Dense (embedding) search captures **meaning** but can miss **exact terms** — error codes, product SKUs, person names, rare jargon. Sparse search (**BM25**, classic keyword scoring) nails exact matches but misses paraphrase. **Hybrid search runs both and fuses the scores**, getting the best of each.

```mermaid
flowchart LR
    Q["Query"] --> D["Dense / vector<br/>(semantic match)"]
    Q --> SP["Sparse / BM25<br/>(exact-term match)"]
    D --> DR["ranked list A"]
    SP --> SR["ranked list B"]
    DR --> FUSE["Fuse scores<br/>(weighted or RRF)"]
    SR --> FUSE
    FUSE --> OUT["combined ranked results"]

    classDef dense fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef sparse fill:#fff3cd,stroke:#f57f17,color:#000
    class D,DR dense
    class SP,SR sparse
```
*Notice the two retrievers have **complementary blind spots**: dense misses literal strings, sparse misses meaning. Fusing covers both — which is why hybrid is the single highest-ROI upgrade for most production RAG.*

```python
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# Sparse: BM25 over the same chunks (in-memory; or use your store's native BM25).
bm25 = BM25Retriever.from_documents(chunks)
bm25.k = 5

# Dense: your existing vector retriever.
dense = vectorstore.as_retriever(search_kwargs={"k": 5})

# Ensemble fuses both with Reciprocal Rank Fusion under the hood.
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25, dense],
    weights=[0.4, 0.6],   # tune: more weight to dense for paraphrase-heavy queries
)
# docs = hybrid_retriever.invoke("error code E-4012 in the auth module")
```

> 💡 Many managed vector stores (Pinecone, Weaviate, Qdrant, pgvector) offer **native hybrid search** — prefer it over an in-memory ensemble at scale.

### RAG-fusion (multi-query + Reciprocal Rank Fusion)

**RAG-fusion** = multi-query retrieval + a principled merge. Generate several query variants, retrieve a ranked list for each, then combine with **Reciprocal Rank Fusion (RRF)**: each document scores `Σ 1/(k + rank)` across the lists, so a doc that ranks highly in *several* variants floats to the top. It's robust because it rewards consensus across phrasings, not raw scores (which aren't comparable across queries).

```mermaid
flowchart TD
    Q["Original query"] --> GEN["LLM generates<br/>N query variants"]
    GEN --> Q1["variant 1"] --> L1["ranked list 1"]
    GEN --> Q2["variant 2"] --> L2["ranked list 2"]
    GEN --> Q3["variant 3"] --> L3["ranked list 3"]
    L1 --> RRF["Reciprocal Rank Fusion<br/>score = Σ 1/(k + rank)"]
    L2 --> RRF
    L3 --> RRF
    RRF --> OUT["single fused ranking<br/>(consensus wins)"]

    classDef fan fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef merge fill:#f3e5f5,stroke:#7b1fa2,color:#000
    class Q1,Q2,Q3,L1,L2,L3 fan
    class RRF,OUT merge
```
*Notice RRF uses **ranks**, not similarity scores. Ranks are comparable across different query variants; raw cosine scores are not. A doc that appears near the top of three lists beats one that tops a single list.*

```python
from langchain.load import dumps, loads

def reciprocal_rank_fusion(results: list[list], k: int = 60):
    """Fuse multiple ranked lists of Documents via RRF."""
    scores: dict[str, float] = {}
    docs_by_key: dict[str, object] = {}
    for ranked_list in results:
        for rank, doc in enumerate(ranked_list):
            key = dumps(doc)              # serialize so identical docs collide
            docs_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [docs_by_key[key] for key, _ in ranked]

# generate_queries: LLM chain that returns a list[str] of query variants.
rag_fusion = generate_queries | retriever.map() | reciprocal_rank_fusion
# .map() runs the retriever once per variant, producing list[list[Document]].
```

### Metadata filtering & self-query

Semantic similarity ignores **hard constraints**: "errors from the *2024* release notes," "only docs tagged `security`." Metadata filters apply those constraints at retrieval time. A **self-query retriever** goes further — an LLM parses the natural-language question into a structured filter *and* a search string automatically.

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.schema import AttributeInfo

metadata_field_info = [
    AttributeInfo(name="year", description="Publication year", type="integer"),
    AttributeInfo(name="category", description="Doc category, e.g. 'security'", type="string"),
]

self_query = SelfQueryRetriever.from_llm(
    llm, vectorstore,
    document_contents="Technical documentation passages",
    metadata_field_info=metadata_field_info,
)
# "security advisories from 2024" -> filter(category='security' AND year=2024)
#                                    + semantic search on "advisories"
```

### Parent-document & multi-vector retrieval

A tension: **small chunks retrieve precisely** (sharp vectors) but **large chunks give the LLM enough context** to answer well. **Parent-document retrieval** resolves it — embed and search *small* child chunks, but return their *larger parent* document to the model.

```mermaid
flowchart LR
    Q["Query"] --> SEARCH["Search small CHILD chunks<br/>(precise matching)"]
    SEARCH --> HIT["matched child"]
    HIT --> LOOKUP["look up its PARENT"]
    LOOKUP --> RETURN["Return large PARENT<br/>(rich context to LLM)"]

    classDef child fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef parent fill:#e8f5e9,stroke:#2e7d32,color:#000
    class SEARCH,HIT child
    class LOOKUP,RETURN parent
```
*Notice: **search small, return big.** You get the matching precision of tiny chunks and the answering context of large ones — without compromising on either.*

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,                 # holds child embeddings
    docstore=InMemoryStore(),                # holds full parents (use Redis in prod)
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=300),
    parent_splitter=RecursiveCharacterTextSplitter(chunk_size=1500),
)
parent_retriever.add_documents(docs)
```

**Multi-vector retrieval** generalizes this: index *multiple representations* per document — a summary, hypothetical questions it answers, the raw chunk — and search across them, returning the source. Great when one vector can't capture everything a chunk is "about."

---

## ⚙️ Stage 3 — Post-Retrieval: Refine the Candidates

You now have, say, 20 candidates. They're decent but unordered and noisy. Post-retrieval squeezes them into a small, high-precision, token-efficient context.

### Reranking (cross-encoder / Cohere Rerank)

Vector search uses a **bi-encoder**: query and documents are embedded *separately*, then compared by cosine. Fast (precompute doc vectors) but approximate — it never sees query and document *together*. A **cross-encoder** (reranker) feeds the query and each candidate **jointly** through a model that scores true relevance. Far more accurate, too slow to run over millions of docs — so the standard pattern is **retrieve broadly (cheap bi-encoder), then rerank the top ~20–50 (expensive cross-encoder), keep the top 3–5.**

```mermaid
flowchart LR
    Q["Query"] --> RET["Vector retrieve<br/>top-25 (bi-encoder, fast)"]
    RET --> RR["Rerank<br/>(cross-encoder scores<br/>query+doc jointly)"]
    RR --> TOP["Keep top-4<br/>(highest precision)"]
    TOP --> LLM["LLM"]

    classDef fast fill:#fff3cd,stroke:#f57f17,color:#000
    classDef slow fill:#f3e5f5,stroke:#7b1fa2,color:#000
    class RET fast
    class RR slow
```
*Notice the two-stage funnel: **cast a wide cheap net, then sort precisely.** Reranking also fixes "lost-in-the-middle" — the single best chunk lands at position #1 where the model attends most.*

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank

# Hosted reranker (Cohere). Retrieve 25, rerank, keep top 4.
reranker = CohereRerank(model="rerank-english-v3.0", top_n=4)
rerank_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 25}),
)

# Local/open-source alternative — a HuggingFace cross-encoder, no API cost:
# from langchain.retrievers.document_compressors import CrossEncoderReranker
# from langchain_community.cross_encoders import HuggingFaceCrossEncoder
# ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
# reranker = CrossEncoderReranker(model=ce, top_n=4)
```

> 🎯 If you adopt **one** advanced technique, make it reranking. It consistently delivers the biggest precision gain per line of code, and it directly counters context stuffing and lost-in-the-middle.

### Contextual compression

Even a top-ranked chunk is usually mostly filler — one relevant sentence wrapped in boilerplate. **Contextual compression** post-processes each retrieved chunk to keep only the parts relevant to the query, shrinking tokens (cost, latency) and sharpening the signal.

```python
from langchain.retrievers.document_compressors import LLMChainExtractor

# An LLM extracts only the query-relevant sentences from each chunk.
compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 8}),
)
# Cheaper alternative: EmbeddingsFilter drops chunks below a similarity threshold
# (no LLM call). Or chain compressors in a DocumentCompressorPipeline.
```

> 💡 Compose post-retrieval steps with `DocumentCompressorPipeline`: e.g. an `EmbeddingsFilter` (cheap noise removal) → reranker (precise ordering) → `LLMChainExtractor` (sentence-level trim).

---

## ⚙️ Stage 4 — Generation & Evaluating Retrieval

Once context is excellent, generation reuses the fundamentals: a strict **grounding prompt** and **citations** ([06-rag-fundamentals](./06-rag-fundamentals.md)). The new discipline at the advanced level is **measurement** — you cannot tune four stages by vibes.

Split your metrics by stage so you know *where* to intervene:

- **Retrieval quality** (does the right chunk come back?): context **recall** (was the answer-bearing chunk retrieved?) and context **precision** (are top results relevant?). These tell you whether to invest in pre-retrieval/retrieval techniques.
- **Generation quality** (does the model use it well?): **faithfulness** (is every claim supported by the context?) and **answer relevance** (does it address the question?). These tell you whether to invest in prompting/generation.

```mermaid
flowchart LR
    subgraph RETM["Retrieval metrics"]
        M1["Context recall"]
        M2["Context precision"]
    end
    subgraph GENM["Generation metrics"]
        M3["Faithfulness"]
        M4["Answer relevance"]
    end
    RETM -->|"low → fix stages 1–3"| FIX1["query transform,<br/>hybrid, rerank"]
    GENM -->|"low → fix stage 4"| FIX2["prompt, citations,<br/>model"]

    classDef m fill:#fff3cd,stroke:#f57f17,color:#000
    class M1,M2,M3,M4 m
```
*Notice the diagnostic loop: low retrieval metrics point you to stages 1–3; low generation metrics point you to stage 4. Measuring per-stage is what makes "advanced RAG" a method rather than guesswork.*

> 🔗 Full coverage — RAGAS, LLM-as-judge, building a golden eval set, and tracing with LangSmith — is in [10-observability-and-evaluation/04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md). Build the eval set *before* you start adding techniques, or you'll have no way to know if they helped.

---

## 🌍 Real-World Connection

A production documentation assistant typically stacks several of these: **hybrid search** (so exact API names and error codes are never missed) → **reranking with Cohere or a BGE cross-encoder** (so the top 3 chunks are genuinely the best) → **contextual compression** (so the prompt stays lean and cheap) → **structured citations** (so every answer links to a doc). The team didn't add these all at once — they shipped naive RAG, built an eval set, watched **context recall** lag on code-symbol queries (added hybrid), then watched **faithfulness** suffer from noisy context (added reranking + compression). Each addition was justified by a number that moved.

---

## ✅ Best Practices

- **Diagnose before prescribing.** Map every technique to a stage; pick the one that fixes *your measured* failure.
- **Hybrid search is the default upgrade.** Almost every real corpus has exact-term queries that dense search alone fumbles.
- **Reranking is the highest-ROI single addition.** Retrieve wide (20–50), rerank, keep 3–5.
- **Build an eval set first.** Per-stage metrics turn tuning into engineering.
- **Compose post-retrieval cheaply first.** Embeddings filter (no LLM) → rerank → extract.
- **Prefer native store features** (hybrid, metadata filters) over in-memory glue at scale.
- **Layer incrementally.** Add one technique, measure, keep it only if metrics improve.

## ❌ Anti-Patterns

- ❌ **Cargo-culting techniques** ("HuggingFace had a reranker demo, so we added one") with no eval to confirm it helped.
- ❌ **Stacking every technique at once** — you can't attribute gains, you've multiplied latency/cost, and you've made debugging impossible.
- ❌ **Reranking a tiny candidate set** (`k=3`) — reranking only helps when you over-retrieve first.
- ❌ **Self-query / multi-query with a weak model** — bad query transforms produce worse retrieval than the raw question.
- ❌ **HyDE everywhere** — it helps vague questions and can hurt precise ones. Gate it by query type or measure.
- ❌ **Ignoring latency budgets** — multi-query + rerank + compression each add LLM/model round-trips; in a chat UI that compounds fast.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely stage / cause | Technique to try |
|---|---|---|
| Exact terms (codes, names, SKUs) never retrieved | Retrieval — dense-only misses lexical matches | **Hybrid search** (dense + BM25) |
| Question phrased unlike the docs → poor recall | Pre-retrieval — vocabulary mismatch | **Query rewriting**, **HyDE**, **multi-query** |
| Complex/multi-part question gets a partial answer | Pre-retrieval — one query can't serve all parts | **Decomposition** |
| Too-specific question retrieves nothing useful | Pre-retrieval — query too narrow | **Step-back prompting** |
| Right doc retrieved but ranked low / buried | Post-retrieval — ranking + lost-in-the-middle | **Reranking** (put best chunk first) |
| Context bloated, costly, noisy | Post-retrieval — irrelevant text in chunks | **Contextual compression** |
| Small chunks lack context; big chunks retrieve poorly | Indexing — chunk-size tension | **Parent-document / multi-vector** |
| "From 2024 only" constraints ignored | Retrieval — no structured filter | **Metadata filtering / self-query** |
| Answers boundary-split / incoherent chunks | Indexing — fixed-size splitting severs ideas | **Semantic chunking** |
| Recall high but faithfulness low | Generation — model ignores good context | Strengthen grounding prompt; add **citations** + faithfulness eval |

---

## 🛠️ Exercise / Mini-Challenge

**Goal:** turn advanced RAG into a measured, incremental process — not a pile of techniques.

1. **Baseline + eval set.** Start from your naive RAG chain ([06-rag-fundamentals](./06-rag-fundamentals.md)). Write 15–20 question/expected-answer pairs, including a few that need **exact terms** (a code, a name) and a few **multi-part** questions.
2. **Measure.** Record context recall (did the right chunk come back?) and a rough faithfulness check (is the answer supported?) for the baseline.
3. **Add hybrid search.** Wrap an `EnsembleRetriever` (BM25 + dense). Re-measure recall — did the exact-term questions improve?
4. **Add reranking.** Retrieve `k=25`, rerank to top 4 with a cross-encoder or Cohere. Re-measure precision/faithfulness.
5. **Decide per technique.** Keep only what moved the numbers. Note which stage each fix addressed.

> **Solution sketch:** Expect hybrid to lift recall on exact-term questions and reranking to lift faithfulness (less noise reaches the model). Multi-part questions likely still lag — that's your cue to try **decomposition** (or, in the next lesson, an **agent** that retrieves iteratively). The deliverable isn't the techniques — it's the *table* showing which one fixed which metric.

---

## 🎯 Key Takeaways

- Advanced RAG is a **toolbox organized by stage**: pre-retrieval (query/index), retrieval (candidates), post-retrieval (refine), generation (faithful answer).
- **Diagnose, then prescribe.** Match the technique to your measured failure; don't cargo-cult.
- **Pre-retrieval** fixes query/source mismatch: rewriting, **HyDE** (search answer-space), multi-query, decomposition, step-back, semantic chunking.
- **Retrieval** widens/sharpens candidates: **hybrid search** (dense + BM25) is the highest-value default; **RAG-fusion** fuses variants via **RRF**; metadata/self-query enforce hard constraints; parent-doc/multi-vector solve the small-vs-big chunk tension.
- **Post-retrieval** maximizes precision: **reranking** (cross-encoder) is the single best ROI; **compression** trims tokens.
- **Measure per stage.** Low retrieval metrics → fix stages 1–3; low generation metrics → fix stage 4.
- **Layer incrementally**, justified by an eval set — or the next stop is an **agent that decides retrieval dynamically** ([08-agentic-rag](./08-agentic-rag.md)).

---

## 🔗 Related Topics

- [06-rag-fundamentals](./06-rag-fundamentals.md) — the naive pipeline and the failure modes these techniques fix
- [08-agentic-rag](./08-agentic-rag.md) — when *static* pipelines aren't enough: let an agent route, iterate, and self-correct
- [05-retrievers](./05-retrievers.md) — the retriever interface every technique here builds on
- [04-text-splitters](./04-text-splitters.md) — chunking strategy, the foundation of retrieval quality
- [01-embeddings](./01-embeddings.md) — bi-encoders vs. the cross-encoders used in reranking
- [10-observability-and-evaluation/04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md) — measuring retrieval & faithfulness (build this first!)
- [11-production/03-performance-optimization.md](../11-production/03-performance-optimization.md) · [11-production/04-cost-optimization.md](../11-production/04-cost-optimization.md) — the latency/cost budget these techniques spend
- [cheatsheets/rag-cheatsheet.md](../cheatsheets/rag-cheatsheet.md) — quick reference

## 📚 Interview Notes / Further Reading

**Likely questions & crisp answers:**

- *"How would you improve a RAG system that's giving poor answers?"* — First measure where it fails. Low context recall → fix retrieval (hybrid search, query rewriting). High recall but bad answers → fix generation/post-retrieval (rerank, compress, stronger prompt). Don't add techniques blindly.
- *"What is HyDE and why does it work?"* — Generate a hypothetical answer with an LLM, embed *that*, and search with it. Works because questions and answers occupy different regions of embedding space; an answer-shaped query matches real answer passages better than the raw question.
- *"Dense vs. sparse retrieval — why hybrid?"* — Dense (embeddings) captures meaning but misses exact terms; sparse (BM25) nails exact terms but misses paraphrase. They have complementary blind spots, so fusing them improves recall across query types.
- *"Bi-encoder vs. cross-encoder?"* — Bi-encoder embeds query and docs separately (fast, scalable, approximate — what vector search uses). Cross-encoder scores query+doc jointly (accurate, slow). Retrieve with the bi-encoder, rerank the top-N with the cross-encoder.
- *"What is RAG-fusion / RRF?"* — Multi-query retrieval merged with Reciprocal Rank Fusion, which scores each doc by `Σ 1/(k+rank)` across query variants. Uses ranks (comparable across queries) rather than raw scores; rewards cross-variant consensus.
- *"Small chunks vs. large chunks?"* — Small retrieve precisely but lack context; large give context but retrieve fuzzily. Parent-document retrieval gets both: search small children, return large parents.

**Docs:** [LangChain retrievers](https://python.langchain.com/docs/concepts/retrievers/) · [Contextual compression](https://python.langchain.com/docs/how_to/contextual_compression/) · [Self-query](https://python.langchain.com/docs/how_to/self_query/) · HyDE (Gao et al., 2022) · RAG-fusion / RRF write-ups.
