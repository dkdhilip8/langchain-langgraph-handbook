# 02 · Retrieval-Augmented Generation (RAG)

> **The art of giving an LLM the right knowledge, at the right moment, in the right form.**
> This section takes you from the atomic ingredients of RAG (embeddings, vector stores) all the way to **agentic RAG** systems that decide *for themselves* what to retrieve and when.

---

## 🧠 Why RAG Exists (in one paragraph)

An LLM only knows what was in its training data, frozen at a cutoff date, and it has no idea about *your* documents — your wiki, your contracts, last night's support tickets. Worse, when it doesn't know something it tends to **make things up** (hallucinate) with total confidence. **Retrieval-Augmented Generation** fixes this by separating *knowledge* from *reasoning*: you store your knowledge in a searchable index, fetch the few most relevant pieces at query time, and hand them to the model as context. The model stops being a fallible memory and becomes a **reasoning engine over evidence you control** — current, private, and citable.

```mermaid
flowchart LR
    subgraph Without["❌ LLM alone"]
        Q1["Question"] --> M1["LLM<br/>(frozen memory)"]
        M1 --> A1["Answer<br/>(maybe hallucinated,<br/>stale, uncitable)"]
    end
    subgraph With["✅ RAG"]
        Q2["Question"] --> R["Retrieve<br/>relevant evidence"]
        R --> M2["LLM<br/>(reasons over evidence)"]
        M2 --> A2["Answer<br/>(grounded, fresh, cited)"]
    end

    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    class Q1,M1,A1 bad
    class Q2,R,M2,A2 good
```
*Notice: RAG doesn't make the model "smarter" — it changes **what the model is allowed to see** before it answers.*

---

## 🏗️ The End-to-End RAG Pipeline

RAG has two halves that run at completely different times. The **ingest path** runs offline (or on a schedule) and turns your raw sources into a searchable index. The **query path** runs at request time and uses that index to answer questions. Almost every problem in RAG is a problem in *one specific stage* of this pipeline — which is why the rest of this section walks through the stages one at a time.

```mermaid
flowchart TB
    subgraph Ingest["📥 INGEST PATH — runs offline / on a schedule"]
        direction LR
        SRC["Raw Sources<br/>PDF · web · DB · Notion · code"] --> LOAD["1 · Document Loaders<br/>→ Document(page_content, metadata)"]
        LOAD --> SPLIT["2 · Text Splitters<br/>→ chunks"]
        SPLIT --> EMB1["3 · Embeddings<br/>chunk → vector"]
        EMB1 --> STORE["4 · Vector Store<br/>vector + metadata + text"]
    end

    subgraph Query["🔎 QUERY PATH — runs at request time"]
        direction LR
        Q["User Query"] --> EMB2["Embeddings<br/>query → vector"]
        EMB2 --> RET["5 · Retriever<br/>ANN search + filters"]
        RET --> CTX["Top-k chunks<br/>(formatted context)"]
        CTX --> PROMPT["Prompt:<br/>context + question"]
        PROMPT --> LLM["LLM"]
        LLM --> ANS["Grounded Answer<br/>+ citations"]
    end

    STORE -. "same embedding model<br/>both sides!" .-> RET

    classDef ingest fill:#fff3cd,stroke:#f57f17,color:#000
    classDef query fill:#cfe8ff,stroke:#1565c0,color:#000
    class SRC,LOAD,SPLIT,EMB1,STORE ingest
    class Q,EMB2,RET,CTX,PROMPT,LLM,ANS query
```
*Notice: the **same embedding model** must be used on both the ingest side and the query side — otherwise the query vector and the stored vectors live in different geometric spaces and similarity is meaningless. This is the single most common RAG bug.*

The numbered stages map exactly to the lessons in this section:

1. **Embeddings** — turn text into vectors so "meaning" becomes geometry.
2. **Vector Stores** — store millions of vectors and search them fast (approximate nearest neighbor).
3. **Document Loaders** — get raw content out of PDFs/web/DBs into a uniform `Document` shape.
4. **Text Splitters** — cut documents into retrieval-sized chunks without destroying meaning.
5. **Retrievers** — the query-time component that fetches the right chunks (and the many strategies for doing it well).

Then we **assemble** these ingredients:

6. **RAG Fundamentals** — wire the pipeline together into a working question-answering chain.
7. **Advanced RAG** — reranking, hybrid search, query transformation, and fixing retrieval quality.
8. **Agentic RAG** — let an agent *decide* whether, what, and how many times to retrieve.

---

## 📚 Files in This Section

| # | File | Level | What it covers |
|---|------|-------|----------------|
| 01 | [01-embeddings.md](./01-embeddings.md) | 🟢 | What embeddings are; the vector-space intuition; cosine vs dot vs euclidean; model/dimension trade-offs; normalization; batching; caching with `CacheBackedEmbeddings`. |
| 02 | [02-vector-stores.md](./02-vector-stores.md) | 🟢🟡 | What a vector store is; ANN indexes (flat / HNSW / IVF); Chroma vs FAISS vs pgvector vs Pinecone vs Weaviate vs Milvus vs Qdrant; add/query/delete; **metadata filtering**; persistence; how to choose. |
| 03 | [03-document-loaders.md](./03-document-loaders.md) | 🟢 | The `Document` schema (`page_content` + `metadata`); loaders for PDF/web/CSV/markdown/code/Notion; `.load` vs `.lazy_load`; building good metadata; encoding/OCR/table pitfalls. |
| 04 | [04-text-splitters.md](./04-text-splitters.md) | 🟢🟡 | Why chunk; the chunk-size/overlap trade-off; `RecursiveCharacterTextSplitter`; token-based, Markdown/HTML/code-aware splitters; semantic chunking; preserving metadata; impact on retrieval. |
| 05 | [05-retrievers.md](./05-retrievers.md) | 🟡 | The `Retriever` (Runnable) interface; similarity vs MMR; `search_kwargs`; MultiQuery, ContextualCompression, SelfQuery, ParentDocument, Ensemble (hybrid), and time-weighted retrieval. |
| 06 | [06-rag-fundamentals.md](./06-rag-fundamentals.md) | 🟡 | Assembling the full RAG chain with LCEL; prompt design for grounding; citations; conversational (history-aware) RAG; evaluating a baseline. |
| 07 | [07-advanced-rag.md](./07-advanced-rag.md) | 🔴 | Reranking (cross-encoders, Cohere Rerank), hybrid/fusion retrieval (RRF), query transformation (HyDE, decomposition), and systematically diagnosing retrieval failures. |
| 08 | [08-agentic-rag.md](./08-agentic-rag.md) | 🔴 | RAG as a *tool* an agent calls; self-querying and corrective RAG (CRAG); retrieval grading and re-retrieval loops; LangGraph orchestration of agentic retrieval. |

> Files **06–08** are authored alongside 01–05 and complete the section. Their manifest paths are `./06-rag-fundamentals.md`, `./07-advanced-rag.md`, and `./08-agentic-rag.md`.

---

## 🛤️ Recommended Reading Order

```mermaid
flowchart LR
    A["01 · Embeddings"] --> B["02 · Vector Stores"]
    B --> C["03 · Document Loaders"]
    C --> D["04 · Text Splitters"]
    D --> E["05 · Retrievers"]
    E --> F["06 · RAG Fundamentals<br/>(it all comes together)"]
    F --> G["07 · Advanced RAG"]
    G --> H["08 · Agentic RAG"]

    classDef ingredient fill:#fff3cd,stroke:#f57f17,color:#000
    classDef assemble fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef advanced fill:#f8d7da,stroke:#c62828,color:#000
    class A,B,C,D,E ingredient
    class F assemble
    class G,H advanced
```
*Notice: 01→05 are the **ingredients** (each useful on its own); 06 is where you **cook**; 07–08 are how you make it production-grade.*

**Three ways to read this section:**

- **Linear (recommended for first pass):** `01 → 02 → 03 → 04 → 05 → 06 → 07 → 08`. Each lesson assumes the previous ingredients.
- **Top-down (if you learn best from the whole):** start at [06 · RAG Fundamentals](./06-rag-fundamentals.md) to see the assembled pipeline, then come back to 01–05 to understand each part deeply.
- **Problem-driven (if you already have a RAG app):** jump to [07 · Advanced RAG](./07-advanced-rag.md) and [05 · Retrievers](./05-retrievers.md) to fix retrieval quality — the stage where most real systems fail.

> 💡 **A quiet truth about RAG:** the model is rarely the bottleneck. **Retrieval quality is.** If the right chunk isn't in the top-k, no amount of prompt engineering or model upgrades will save the answer. Spend your time on stages 1–5.

---

## ✅ Prerequisites & 🔗 Where This Leads

- **Before this section:** [01 · LangChain Core](../01-langchain-core/) — especially [chains & LCEL](../01-langchain-core/06-chains-and-lcel.md) and [prompts](../01-langchain-core/03-prompts-and-prompt-templates.md), since RAG chains are built with LCEL.
- **After this section:**
  - [04 · Memory & Context](../04-memory-and-context/05-retrieval-memory.md) — retrieval as long-term memory for agents.
  - [10 · Observability & Eval](../10-observability-and-evaluation/04-evaluation-frameworks.md) — how to *measure* RAG quality (faithfulness, context precision/recall).
  - [12 · Projects → Production RAG System](../12-projects/01-production-rag-system.md) and [Agentic RAG System](../12-projects/02-agentic-rag-system.md) — full end-to-end builds.
- **Cheatsheet:** [cheatsheets/rag-cheatsheet.md](../cheatsheets/rag-cheatsheet.md) for a one-page reference once you've read the lessons.

---

*Start with [01 · Embeddings](./01-embeddings.md) → the moment text becomes geometry.*
