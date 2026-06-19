# Retrievers

> **Level:** 🟡 Intermediate
> **Section:** 02-rag · **Prerequisites:** [02 · Vector Stores](./02-vector-stores.md), [04 · Text Splitters](./04-text-splitters.md), [LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** use the `Retriever` (Runnable) interface, tune `search_kwargs` (k, score threshold, filters), pick similarity vs MMR, and apply advanced retrievers — MultiQuery, ContextualCompression, SelfQuery, ParentDocument, Ensemble (hybrid), and time-weighted — to fix real retrieval-quality problems.

## 📌 What You'll Learn
- The **`Retriever`** abstraction: a `Runnable` that maps *query → relevant `Document`s*, independent of the backing store.
- **Similarity vs MMR** search, and the `search_kwargs` you'll actually tune (`k`, `score_threshold`, `filter`).
- The advanced retrievers and *which problem each one solves*: **MultiQuery, ContextualCompression, SelfQuery, ParentDocument, Ensemble (hybrid), TimeWeighted**.
- How to compose retrievers into a RAG chain with **LCEL**.

---

## 🧠 Intuition First (Why This Exists)

A vector store can do similarity search — so why a separate "retriever"? Because *retrieval* is bigger than *vector similarity*. Sometimes the best results come from combining vector search with keyword search; sometimes you must rephrase the query first; sometimes you should fetch a small precise chunk but *return* the larger section around it; sometimes recency matters as much as relevance.

**A `Retriever` is a uniform, composable interface for "given this query, give me the relevant documents" — no matter how the relevance is computed underneath.** It's the *strategy layer* over your raw store. Critically, every retriever is a LangChain **`Runnable`**, so it has `.invoke()`, `.batch()`, `.stream()`, async variants, and pipes (`|`) into LCEL chains exactly like a model or parser does.

> 🧠 **Analogy — a research librarian, not a search box.** A search box matches words. A great librarian *understands your question*: they rephrase it, check multiple catalogs (subject index *and* full text), hand you the chapter (not just the sentence) so you have context, and prefer this year's edition. Retrievers are the librarian — vector similarity is just one of the tools in their hands.

```mermaid
flowchart LR
    Q["Query (str)"] --> R["Retriever<br/>(a Runnable)"]
    R --> D["list[Document]<br/>relevant context"]
    D --> CHAIN["→ prompt → LLM → answer"]

    subgraph behind["...what's behind the Retriever varies wildly"]
        V["vector similarity"]
        K["keyword / BM25"]
        M["multi-query expansion"]
        C["compression / rerank"]
        P["parent-document lookup"]
    end
    R -.- behind

    classDef r fill:#cfe8ff,stroke:#1565c0,color:#000
    class R r
```
*Notice: the **interface** (`query → Documents`) is fixed, but the **implementation** behind it can be anything from a single vector search to a multi-stage pipeline. Downstream code (your RAG chain) never changes when you upgrade the retriever — that's the power of the abstraction.*

---

## 🏗️ Mental Model — a taxonomy of retrievers

Group retrievers by the *problem they solve*. Almost every advanced retriever is a **wrapper** around a base retriever that adds one capability.

```mermaid
flowchart TB
    BASE["Base: VectorStoreRetriever<br/>(store.as_retriever)"]
    BASE --> REPHRASE["Bad/ambiguous query?<br/><b>MultiQueryRetriever</b><br/>→ generate query variations"]
    BASE --> NOISE["Chunks too noisy?<br/><b>ContextualCompressionRetriever</b><br/>→ rerank / extract relevant bits"]
    BASE --> STRUCT["Query has filters in NL?<br/><b>SelfQueryRetriever</b><br/>→ LLM writes metadata filter"]
    BASE --> CONTEXT["Need small-to-search,<br/>big-to-return?<br/><b>ParentDocumentRetriever</b>"]
    KW["Keyword retriever (BM25)"] --> HYBRID["Vector misses exact terms?<br/><b>EnsembleRetriever</b><br/>(hybrid: vector + keyword)"]
    BASE --> HYBRID
    BASE --> TIME["Recency matters?<br/><b>TimeWeightedVectorStoreRetriever</b>"]

    classDef base fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef wrap fill:#fff3cd,stroke:#f57f17,color:#000
    class BASE,KW base
    class REPHRASE,NOISE,STRUCT,CONTEXT,HYBRID,TIME wrap
```
*Notice: you don't choose one retriever forever — you **diagnose the failure mode** and add the wrapper that addresses it. "Misses exact IDs/codes" → hybrid. "Query is vague" → multi-query. "Returns relevant-but-noisy chunks" → compression/rerank. They also **compose** (e.g., ensemble → compression).*

> 🎯 **The mental shift:** stop thinking "what's the best retriever?" and start thinking "what is *my* retrieval failing at, and which wrapper fixes that?"

---

## ⚙️ How It Works

### The interface

Any vector store becomes a retriever via `as_retriever(...)`. The two parameters you'll touch constantly:

- **`search_type`** — `"similarity"` (default), `"mmr"` (diversity-aware), or `"similarity_score_threshold"` (drop low-scoring hits).
- **`search_kwargs`** — a dict passed to the search: `k` (how many to return), `filter` (metadata filter from [lesson 02](./02-vector-stores.md)), `score_threshold`, `fetch_k`/`lambda_mult` (for MMR).

### Similarity vs MMR

Plain similarity returns the `k` nearest vectors — which are often **near-duplicates of each other**, wasting your context budget on redundant text. **Maximal Marginal Relevance (MMR)** balances *relevance to the query* against *diversity from already-selected results*, so the top-k covers more ground.

```mermaid
flowchart TB
    subgraph sim["search_type = 'similarity' (k=3)"]
        direction LR
        SQ["query"] --> S1["chunk A<br/>(0.91)"]
        SQ --> S2["chunk A′<br/>(0.90) — near-dup"]
        SQ --> S3["chunk A″<br/>(0.89) — near-dup"]
    end
    subgraph mmr["search_type = 'mmr' (k=3)"]
        direction LR
        MQ["query"] --> M1["chunk A<br/>(relevant)"]
        MQ --> M2["chunk B<br/>(relevant + DIFFERENT)"]
        MQ --> M3["chunk C<br/>(relevant + DIFFERENT)"]
    end

    classDef dup fill:#f8d7da,stroke:#c62828,color:#000
    classDef div fill:#d4f4dd,stroke:#2e7d32,color:#000
    class S2,S3 dup
    class M1,M2,M3 div
```
*Notice: pure similarity can return three paraphrases of the same passage; MMR trades a little raw similarity for coverage. Use MMR when your corpus has redundancy (FAQs, duplicated docs) or when the answer needs multiple distinct facts. `lambda_mult` (0→all diversity, 1→all relevance; default ~0.5) tunes the balance.*

---

## 💻 Code Examples

> Set up a base retriever once; the rest build on it.

```python
from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_anthropic import ChatAnthropic

emb = OpenAIEmbeddings(model="text-embedding-3-small")
store = Chroma(collection_name="handbook_demo", embedding_function=emb,
               persist_directory="./.chroma")
```

### 1 — Base retriever, `search_kwargs`, similarity vs MMR

```python
# Plain similarity, top-4
retriever = store.as_retriever(search_kwargs={"k": 4})
docs = retriever.invoke("how do I reset my password?")   # Runnable: .invoke / .batch / .ainvoke

# Drop weak matches with a score threshold (great for "no answer" handling)
threshold_retriever = store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 6, "score_threshold": 0.5},   # returns [] if nothing clears the bar
)

# MMR for diverse results + a metadata filter (lesson 02)
mmr_retriever = store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,            # final results
        "fetch_k": 20,     # candidates considered before diversifying
        "lambda_mult": 0.5,  # 0 = max diversity, 1 = max relevance
        "filter": {"topic": {"$eq": "auth"}},
    },
)
```

> 💡 An empty result from `similarity_score_threshold` is a *feature*: it lets your chain say "I don't have information on that" instead of forcing the LLM to answer from irrelevant context — a key anti-hallucination guardrail.

### 2 — MultiQueryRetriever (fixes vague/under-specified queries)

A single query is one phrasing of an information need; the *right* document might be phrased differently. `MultiQueryRetriever` asks an LLM to generate several rephrasings, retrieves for each, and unions the results.

```mermaid
flowchart LR
    Q["'why is login broken?'"] --> LLM["LLM generates<br/>query variants"]
    LLM --> Q1["'authentication errors'"]
    LLM --> Q2["'cannot sign in'"]
    LLM --> Q3["'password reset failing'"]
    Q1 & Q2 & Q3 --> RET["retrieve each<br/>→ union & dedupe"]
    RET --> D["broader, higher-recall<br/>document set"]

    classDef llm fill:#e1bee7,stroke:#6a1b9a,color:#000
    class LLM llm
```
*Notice the **fan-out**: one query becomes several, each fishing a slightly different part of the vector space. This raises **recall** for ambiguous queries — at the cost of extra LLM + retrieval calls.*

```python
from langchain.retrievers.multi_query import MultiQueryRetriever

mqr = MultiQueryRetriever.from_llm(
    retriever=store.as_retriever(search_kwargs={"k": 4}),
    llm=ChatAnthropic(model="claude-sonnet-4-6", temperature=0),  # any chat model
)
docs = mqr.invoke("why is login broken?")   # generates variants, retrieves, dedupes
```

### 3 — ContextualCompressionRetriever (fixes noisy chunks / reranking)

Retrieved chunks are often *partly* relevant — the right paragraph plus surrounding filler. **Contextual compression** post-processes the retrieved set: a **reranker** reorders by true relevance and/or an extractor keeps only the relevant sentences, so the LLM sees signal, not noise.

```python
# A) Rerank with Cohere (a cross-encoder reranker — strong relevance signal)
from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank        # pip install langchain-cohere; needs COHERE_API_KEY

compressor = CohereRerank(model="rerank-english-v3.0", top_n=3)
reranked = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=store.as_retriever(search_kwargs={"k": 20}),   # over-fetch, then rerank to 3
)
docs = reranked.invoke("refund policy for damaged items")

# B) Extract only relevant sentences with an LLM (shrinks tokens, removes filler)
from langchain.retrievers.document_compressors import LLMChainExtractor
extractor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini", temperature=0))
compressed = ContextualCompressionRetriever(
    base_compressor=extractor,
    base_retriever=store.as_retriever(search_kwargs={"k": 8}),
)
```
*The **over-fetch → rerank** pattern (fetch k=20, rerank to top_n=3) is the single highest-ROI retrieval upgrade in production. It also recovers recall lost to ANN approximation ([lesson 02](./02-vector-stores.md)). Much more on rerankers in [07 · Advanced RAG](./07-advanced-rag.md).*

### 4 — SelfQueryRetriever (turns NL into metadata filters)

When users write *"refund docs from 2024,"* the "2024" is a **filter**, not a semantic term. `SelfQueryRetriever` uses an LLM to split the query into (a) a semantic search string and (b) a structured metadata filter — automatically.

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.schema import AttributeInfo

metadata_field_info = [
    AttributeInfo(name="topic", description="Doc topic", type="string"),
    AttributeInfo(name="year",  description="Publication year", type="integer"),
]
sqr = SelfQueryRetriever.from_llm(
    llm=ChatOpenAI(model="gpt-4o", temperature=0),
    vectorstore=store,
    document_contents="Help-center articles",
    metadata_field_info=metadata_field_info,
)
# "auth articles from 2024" → search="auth" + filter={year: 2024, topic: auth}
docs = sqr.invoke("auth articles from 2024")
```

```mermaid
flowchart LR
    Q["'auth articles from 2024'"] --> SQ["LLM query constructor"]
    SQ --> SEM["semantic query:<br/>'auth articles'"]
    SQ --> FILT["metadata filter:<br/>year = 2024"]
    SEM & FILT --> VS["vector search WITH filter"]
    VS --> D["filtered + relevant docs"]

    classDef llm fill:#e1bee7,stroke:#6a1b9a,color:#000
    class SQ llm
```
*Notice: the LLM writes the filter dialect for you, so users get structured filtering through plain English. Trade-off: an extra LLM call per query, and the schema must be declared up front.*

### 5 — ParentDocumentRetriever (small to search, large to return)

This directly resolves the [lesson 04](./04-text-splitters.md) size dilemma. **Search** over *small* chunks (precise vectors), but **return** the *larger parent* chunk (full context) for the LLM. Best of both.

```mermaid
flowchart TB
    DOC["Parent doc / section"] --> CHILD["split into small child chunks"]
    CHILD --> IDX["embed & index the CHILDREN<br/>(precise search)"]
    Q["query"] --> IDX
    IDX --> MATCH["best child chunk matched"]
    MATCH --> LOOKUP["look up its PARENT"]
    LOOKUP --> RET["return the PARENT<br/>(full context to the LLM)"]

    classDef small fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef big fill:#fff3cd,stroke:#f57f17,color:#000
    class CHILD,IDX,MATCH small
    class DOC,LOOKUP,RET big
```
*Notice: you get the **precision of small chunks** for matching and the **context of large chunks** for answering — without compromising either. The parents live in a separate docstore keyed by id.*

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore     # use a persistent ByteStore in production
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)   # big, for context
child_splitter  = RecursiveCharacterTextSplitter(chunk_size=400)    # small, for search

pdr = ParentDocumentRetriever(
    vectorstore=Chroma(collection_name="children", embedding_function=emb),
    docstore=InMemoryStore(),         # holds the parent documents
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
pdr.add_documents([Document(page_content=open("docs/guide.txt", encoding="utf-8").read())])
docs = pdr.invoke("refund window")    # matches a child, returns the parent section
```

### 6 — EnsembleRetriever (hybrid: vector + keyword)

Vector search understands *meaning* but can miss exact tokens — product codes (`SKU-9912`), error strings, rare names. Keyword search (**BM25**) nails exact terms but misses paraphrase. **Hybrid** runs both and fuses the rankings (Reciprocal Rank Fusion), getting the strengths of each.

```python
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever   # pip install rank_bm25

# BM25 is in-memory keyword search over your chunks (needs the raw docs, not just vectors)
bm25 = BM25Retriever.from_documents(all_chunks)   # all_chunks: list[Document]
bm25.k = 5
vector = store.as_retriever(search_kwargs={"k": 5})

hybrid = EnsembleRetriever(
    retrievers=[bm25, vector],
    weights=[0.4, 0.6],     # tune: more weight to keyword for ID-heavy corpora
)
docs = hybrid.invoke("error code SKU-9912 refund")   # exact code (BM25) + meaning (vector)
```

```mermaid
flowchart LR
    Q["query"] --> BM["BM25<br/>(exact terms)"]
    Q --> VEC["Vector<br/>(meaning)"]
    BM --> RRF["Reciprocal Rank Fusion<br/>(merge & re-rank)"]
    VEC --> RRF
    RRF --> D["best of both:<br/>exact + semantic"]

    classDef k fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef v fill:#d4f4dd,stroke:#2e7d32,color:#000
    class BM k
    class VEC v
```
*Notice: hybrid is the standard fix when pure vector search "can't find the obvious exact match." RRF merges two ranked lists without needing comparable score scales. More on fusion in [07 · Advanced RAG](./07-advanced-rag.md).*

### 7 — TimeWeightedVectorStoreRetriever (recency matters)

For news, chat history, or anything where *fresh* beats *slightly more similar*, this blends semantic similarity with a recency decay so recently-added/accessed docs rank higher.

```python
from langchain.retrievers import TimeWeightedVectorStoreRetriever

tw = TimeWeightedVectorStoreRetriever(
    vectorstore=store,
    decay_rate=0.01,   # higher → recency matters more; 0 → pure similarity
    k=4,
)
# score ≈ semantic_similarity + (1 - decay_rate) ** hours_since_last_access
docs = tw.invoke("latest incident status")
```
*This is also how some agent memories surface recent-and-relevant facts — see [04 · Retrieval Memory](../04-memory-and-context/05-retrieval-memory.md).*

### 8 — Composing a retriever into a RAG chain (LCEL)

Because retrievers are `Runnable`s, they slot straight into an LCEL chain. This is the bridge to [06 · RAG Fundamentals](./06-rag-fundamentals.md).

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

prompt = ChatPromptTemplate.from_template(
    "Answer using ONLY the context. If it's not there, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)
llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

rag_chain = (
    {"context": reranked | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
print(rag_chain.invoke("What is the refund window for damaged items?"))
```
*Notice: swapping `reranked` for `hybrid`, `mqr`, or the plain `retriever` upgrades retrieval **without touching the rest of the chain** — the whole reason the `Retriever` interface exists.*

---

## 🌍 Real-World Connection

A developer-docs assistant started with a plain `k=4` similarity retriever and kept failing on two query types: exact API names/error codes (vector search missed them) and vague "how do I X" questions. The fix was a *stack*, not a single retriever: an `EnsembleRetriever` (BM25 + vector) to catch exact tokens, wrapped in a `ContextualCompressionRetriever` with `CohereRerank` to over-fetch (k=25) and rerank to the best 4, with `ParentDocumentRetriever`-style child/parent indexing so matches return the full doc section for context. Every query is also filtered by product `version` metadata via the retriever's `filter`. None of this changed the downstream LCEL chain — they only swapped which retriever object got piped in. Retrieval quality, not the model, drove every win.

---

## ✅ Best Practices
- **Treat the retriever as the tunable heart of RAG.** Diagnose the failure mode, then add the matching wrapper.
- **Over-fetch then rerank** (`k=20–30` → `top_n=3–5`) — the highest-ROI upgrade; also recovers ANN recall.
- **Use MMR** when your corpus is redundant or answers need multiple distinct facts.
- **Use a score threshold** (`similarity_score_threshold`) so the chain can gracefully say "I don't know."
- **Go hybrid** (Ensemble + BM25) when exact terms (codes, names, errors) matter.
- **Always pass tenant/permission/freshness `filter`s** through `search_kwargs` ([lesson 02](./02-vector-stores.md)).
- **Exploit `Runnable`-ness:** `.batch()` for throughput, `.ainvoke()` for async, compose with `|`.
- **Measure.** Track recall/precision (context relevance) on an eval set before and after each change ([10 · Eval](../10-observability-and-evaluation/04-evaluation-frameworks.md)).

## ❌ Anti-Patterns
- ❌ **Cranking `k` to 20 and dumping it all into the prompt** — drowns the answer in noise and burns tokens; over-fetch then *rerank* down instead.
- ❌ **Pure vector search for ID/code/exact-string lookups** — add keyword/hybrid.
- ❌ **Forgetting metadata filters**, leaking other tenants' or stale docs into context.
- ❌ **Adding MultiQuery/SelfQuery everywhere** — they add LLM calls and latency; use them where they actually help.
- ❌ **Returning tiny chunks with no surrounding context** when answers need it — use ParentDocument.
- ❌ **Optimizing the retriever by eyeballing one query** instead of an eval set.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Top-k are near-duplicates of each other | Pure similarity on redundant corpus | Use `search_type="mmr"`; tune `lambda_mult`/`fetch_k`. |
| Misses exact codes/names/error strings | Vector-only search | Add `BM25Retriever` via `EnsembleRetriever` (hybrid). |
| Relevant chunk retrieved but answer still wrong | Right chunk buried among noisy ones | Over-fetch + rerank (`ContextualCompressionRetriever` + `CohereRerank`). |
| Right info exists but isn't retrieved (vague query) | Single phrasing misses it | `MultiQueryRetriever` to expand the query. |
| Answers lack context (chunks too small) | Small search chunks returned verbatim | `ParentDocumentRetriever` — search small, return parent. |
| "2024 docs" / "from team X" ignored | Filters expressed in NL, not applied | `SelfQueryRetriever`, or pass `filter` in `search_kwargs`. |
| Stale/other-tenant docs in results | No metadata filter | Add `filter` to `search_kwargs`; index the field. |
| `score_threshold` returns nothing ever | Threshold miscalibrated to the model's score scale | Inspect `similarity_search_with_score` distribution; recalibrate. |
| Latency spiked after adding a retriever | MultiQuery/SelfQuery/LLM-extractor add model calls | Cache, reduce variants, or reserve them for hard queries; prefer a fast reranker. |

---

## 🛠️ Exercise / Mini-Challenge

1. **Similarity vs MMR.** Ingest a corpus with several near-duplicate passages. Retrieve `k=4` with `search_type="similarity"` then `"mmr"`; show that MMR returns more distinct chunks. *(Hint: compare the returned `page_content`s.)*
2. **Build a hybrid retriever.** Combine `BM25Retriever` and a vector retriever in an `EnsembleRetriever`. Test a query containing an exact code (e.g., `ERR-4012`) and confirm hybrid surfaces the exact-match chunk that pure vector search missed. *(Solution sketch: query the vector retriever alone first to see the miss, then the ensemble.)*
3. **Over-fetch and rerank.** Wrap your base retriever in a `ContextualCompressionRetriever` with a reranker (`CohereRerank`, or an `LLMChainExtractor` if you lack a Cohere key). Fetch `k=20`, rerank to `top_n=4`, and compare answer quality in the LCEL chain from §8 against the plain `k=4` retriever.

---

## 🎯 Key Takeaways
- A **`Retriever`** is a `Runnable` mapping *query → `Document`s*; the interface is fixed while the implementation (vector, keyword, multi-stage) varies — so you can upgrade retrieval without touching the chain.
- Tune **`search_kwargs`** (`k`, `filter`, `score_threshold`) and pick **MMR** for diversity, a **threshold** for graceful "I don't know."
- Choose the advanced retriever by **failure mode**: MultiQuery (vague), Compression/rerank (noisy), SelfQuery (NL filters), ParentDocument (small-search/big-return), Ensemble (exact terms), TimeWeighted (recency).
- **Over-fetch → rerank** is the highest-ROI upgrade and also recovers ANN recall.
- Retrievers **compose** and slot into **LCEL** — retrieval quality, not the model, usually decides RAG quality.

## 🔗 Related Topics
- Previous: [04 · Text Splitters](./04-text-splitters.md) — ParentDocumentRetriever resolves the chunk-size trade-off.
- [02 · Vector Stores](./02-vector-stores.md) — `as_retriever`, metadata filters, ANN recall.
- Next: [06 · RAG Fundamentals](./06-rag-fundamentals.md) — wiring the retriever into a full QA chain.
- [07 · Advanced RAG](./07-advanced-rag.md) — deep dive on reranking, fusion (RRF), and query transformation (HyDE).
- [08 · Agentic RAG](./08-agentic-rag.md) — letting an agent *decide* when and how to retrieve.
- [04 · Retrieval Memory](../04-memory-and-context/05-retrieval-memory.md) — time-weighted retrieval as agent memory.

## 📚 Interview Notes / Further Reading
- **"What is a retriever vs a vector store?"** A vector store does similarity search; a retriever is the uniform `Runnable` strategy layer (`query → Documents`) that may use vector search, keyword search, multi-query, reranking, parent lookup, etc.
- **"Similarity vs MMR?"** Similarity = k nearest (can be redundant); MMR balances relevance with diversity to cover more ground.
- **"How do you fix 'misses exact terms'?"** Hybrid retrieval (BM25 + vector) fused via RRF (`EnsembleRetriever`).
- **"What does ParentDocumentRetriever solve?"** The chunk-size dilemma — search small/precise children, return large/contextual parents.
- **"Best single retrieval upgrade?"** Over-fetch then rerank with a cross-encoder/Cohere Rerank; cheap, large quality gain, and it offsets ANN approximation.
- Docs: [LangChain Retrievers](https://python.langchain.com/docs/concepts/retrievers/), [retriever how-tos](https://python.langchain.com/docs/how_to/#retrievers), [MultiQuery](https://python.langchain.com/docs/how_to/MultiQueryRetriever/), [ParentDocument](https://python.langchain.com/docs/how_to/parent_document_retriever/), [self-querying](https://python.langchain.com/docs/how_to/self_query/).
