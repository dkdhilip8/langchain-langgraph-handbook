# RAG Fundamentals — The Standard Retrieval Pipeline

> **Level:** 🟡 Intermediate
> **Section:** 02-rag · **Prerequisites:** [Embeddings](./01-embeddings.md), [Vector Stores](./02-vector-stores.md), [Document Loaders](./03-document-loaders.md), [Text Splitters](./04-text-splitters.md), [Retrievers](./05-retrievers.md), [Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** build a complete, runnable RAG pipeline end-to-end — ingest documents offline, retrieve at query time, assemble a grounded prompt, generate a cited answer, and recognize the failure modes of naive RAG.

## 📌 What You'll Learn

- The **two phases** of every RAG system: offline **ingestion** (load → split → embed → store) and online **query** (retrieve → augment → generate)
- How to assemble retrieved context into a prompt and write a good **RAG prompt template**
- A complete **LCEL RAG chain** you can copy, run, and extend
- How to return **citations / sources** alongside the answer
- The **failure modes of naive RAG** — bad retrieval, context stuffing, hallucination — and how to start mitigating them
- The mental model of **"context window assembly"** so you always know what the LLM actually sees

---

## 🧠 Intuition First (Why This Exists)

A large language model is a brilliant, well-read colleague with **two crippling limitations**:

1. **Its knowledge is frozen.** It was trained on data up to some cutoff date. It has never read your company wiki, your customer's last support ticket, or the PDF a user uploaded thirty seconds ago.
2. **It will confidently make things up.** When it doesn't know, it doesn't say "I don't know" — it *interpolates*. This is hallucination, and it is the single biggest barrier to shipping LLM apps you can trust.

You have two ways to fix the knowledge problem. **Fine-tuning** bakes new knowledge into the model's weights — expensive, slow, and stale the moment your data changes. **Retrieval-Augmented Generation (RAG)** does something simpler and far more practical: it *looks things up* and pastes the relevant passages into the prompt, right before asking the question.

> 🧠 **The open-book exam analogy.** A closed-book exam tests what's in your head (that's the raw LLM). An open-book exam lets you bring the textbook and look up the answer (that's RAG). The model is the same smart student in both cases — but with the right page open in front of it, it stops guessing and starts *citing*.

RAG is the dominant pattern for grounding LLMs in private, fresh, or domain-specific knowledge. Chatbots over your docs, "chat with your PDF," internal knowledge assistants, customer-support copilots, and search-with-answers products are nearly all RAG under the hood.

The whole trick is captured in one sentence: **retrieve the few passages most relevant to the question, put them in the prompt, and instruct the model to answer using only those passages.**

---

## 🏗️ Mental Model — Two Phases, One Idea

RAG is two pipelines that share a vector store. You build the **ingestion** pipeline once (and re-run it when your data changes); the **query** pipeline runs on every user question.

```mermaid
flowchart LR
    subgraph OFFLINE["🗄️ Offline — Ingestion (run once / on data change)"]
        direction LR
        D["Raw Documents<br/>(PDF, HTML, MD, DB)"] --> L["Load"]
        L --> S["Split into chunks"]
        S --> E["Embed each chunk"]
        E --> V[("Vector Store")]
    end

    subgraph ONLINE["⚡ Online — Query (run per question)"]
        direction LR
        Q["User Question"] --> R["Retrieve top-k<br/>similar chunks"]
        R --> A["Augment prompt<br/>(context + question)"]
        A --> G["Generate answer<br/>(LLM)"]
        G --> O["Answer + sources"]
    end

    V -.->|"shared index"| R

    classDef store fill:#e1f5fe,stroke:#0277bd,color:#000
    classDef llm fill:#f3e5f5,stroke:#7b1fa2,color:#000
    class V store
    class G,E llm
```
*Notice: the vector store is the bridge. Ingestion writes to it; query reads from it. The LLM appears in both phases but does different jobs — embedding text offline, generating answers online.*

The crucial insight that beginners miss: **the LLM never searches your documents.** It cannot. A retriever (vector similarity, keyword search, etc.) does the searching and hands the model a small, pre-selected bundle of text. The model's only job is to read that bundle and answer. If retrieval hands it the wrong passages, the model has no way to recover — *garbage in, garbage out* is the iron law of RAG.

---

## ⚙️ How It Works — Phase 1: Ingestion

Ingestion turns a pile of raw documents into a searchable vector index. It runs **offline** — at build time, on a schedule, or whenever your knowledge base changes — not on the hot path of a user request.

```mermaid
flowchart TD
    A["📄 Source documents"] -->|"DocumentLoader"| B["Document objects<br/>(page_content + metadata)"]
    B -->|"TextSplitter"| C["Chunks<br/>(≈ 200–1000 tokens each)"]
    C -->|"Embeddings model"| D["Vectors<br/>(e.g. 1536-dim each)"]
    D -->|"VectorStore.add"| E[("Vector Store<br/>chunk text + vector + metadata")]

    classDef step fill:#fff3cd,stroke:#f57f17,color:#000
    class B,C,D step
```
*Notice each chunk carries its metadata (source file, page, section) all the way into the store. That metadata is what lets you cite sources later — don't drop it.*

The four steps map directly to the ingredient lessons you've already studied:

| Step | What it does | Lesson |
|---|---|---|
| **Load** | Read raw files/DBs into `Document` objects (text + metadata) | [03-document-loaders](./03-document-loaders.md) |
| **Split** | Break documents into retrieval-sized **chunks** | [04-text-splitters](./04-text-splitters.md) |
| **Embed** | Turn each chunk into a vector with an embeddings model | [01-embeddings](./01-embeddings.md) |
| **Store** | Index vectors + text + metadata for fast similarity search | [02-vector-stores](./02-vector-stores.md) |

**Why split at all?** Two reasons. (1) **Precision** — a retriever that returns a whole 80-page PDF stuffs the prompt with mostly-irrelevant text; a retriever that returns the *one paragraph* that answers the question is far more useful. (2) **Embedding quality** — embedding models have a token limit and produce a single vector per input; one vector for an entire document is a blurry average of every topic in it. Chunks give you sharp, topical vectors.

### 💻 Ingestion in code

```python
# --- Phase 1: Ingestion (offline) -----------------------------------------
# Run this once to build your index. Re-run when documents change.
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# 1) LOAD — pull raw content into Document objects (page_content + metadata).
loader = WebBaseLoader("https://lilianweng.github.io/posts/2023-06-23-agent/")
docs = loader.load()  # -> list[Document]

# 2) SPLIT — break documents into overlapping, retrieval-sized chunks.
#    chunk_overlap keeps a little context across boundaries so a sentence
#    split across two chunks isn't orphaned.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # ~ characters; tune per embedding model & content
    chunk_overlap=150,
    add_start_index=True,   # records each chunk's offset in metadata
)
chunks = splitter.split_documents(docs)
print(f"Split {len(docs)} docs into {len(chunks)} chunks")

# 3) EMBED + 4) STORE — Chroma embeds each chunk and persists the index.
#    The embeddings model is passed in; Chroma calls it for every chunk.
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="./chroma_db",   # so you don't re-embed every run
    collection_name="agents_blog",
)
print("Index built and persisted.")
```

> 💡 In production you'd typically embed in **batches**, deduplicate, and store a content hash per chunk so you can do incremental updates instead of full re-indexes. See [11-production/03-performance-optimization.md](../11-production/03-performance-optimization.md).

---

## ⚙️ How It Works — Phase 2: Query

At query time, the user's question drives a small, fast loop: **retrieve → augment → generate.**

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as RAG App (chain)
    participant Ret as Retriever
    participant VS as Vector Store
    participant LLM as Chat Model

    User->>App: "What is task decomposition?"
    App->>Ret: retrieve(question)
    Ret->>VS: similarity_search(embed(question), k=4)
    VS-->>Ret: top-4 chunks (text + metadata)
    Ret-->>App: List[Document]
    App->>App: format chunks → context string
    App->>LLM: prompt(context + question)
    LLM-->>App: grounded answer
    App-->>User: answer (+ cited sources)
```
*Notice step 5: the chain **formats** the retrieved documents into a single context string before the LLM ever sees them. The model receives text, not `Document` objects.*

Three sub-steps, each worth understanding:

1. **Retrieve.** The question is embedded with the *same* model used during ingestion (this is non-negotiable — vectors from different models aren't comparable). The store returns the `k` nearest chunks. `k` is a key knob: too small and you miss the answer; too large and you drown the model in noise (and pay for more tokens).
2. **Augment.** The retrieved chunks are concatenated into a `context` block and slotted into a prompt template alongside the question. This is "augmenting" the prompt with retrieved knowledge — the **A** in RAG.
3. **Generate.** The LLM reads the augmented prompt and produces the answer, ideally grounded entirely in the provided context.

---

## 💻 Code Examples — The Complete LCEL RAG Chain

Let's build the query pipeline. We start minimal, then add the production touches.

### Step 1: The RAG prompt template

The prompt is where you set the rules. A good RAG prompt does three things: gives the model a role, injects the context, and **constrains the model to the context** (this is your first and cheapest defense against hallucination).

```python
from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a precise assistant for question-answering tasks. "
     "Use ONLY the following retrieved context to answer the question. "
     "If the context does not contain the answer, say "
     "\"I don't have enough information to answer that.\" — do not invent facts. "
     "Keep the answer concise (3–5 sentences) and factual.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])
```

> ✅ The instruction *"if the context does not contain the answer, say you don't know"* is the highest-leverage sentence in any RAG prompt. Without it, the model fills gaps with its training-data priors and you get confident nonsense.

### Step 2: Format retrieved documents into context

Retrieved items are `Document` objects. The LLM needs a string. This helper is small but important — it's also where you can inject source labels for citations.

```python
from langchain_core.documents import Document

def format_docs(docs: list[Document]) -> str:
    """Join retrieved chunks into a single context string.

    We prefix each chunk with its source so the model can attribute claims,
    and separate chunks clearly so the model treats them as distinct passages.
    """
    formatted = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)
```

### Step 3: Wire it together with LCEL

This is the canonical RAG chain. Read it right-to-left in your head: the dict on the left builds the prompt inputs, which flow into the prompt, then the model, then a string parser.

```python
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Reload the persisted store from Phase 1 and turn it into a retriever.
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatOpenAI(model="gpt-4o", temperature=0)  # temperature=0 → less drift

# The chain. RunnablePassthrough() forwards the raw question to {question},
# while the retriever output is piped through format_docs() into {context}.
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is task decomposition?")
print(answer)
```

> 🧠 **What `RunnablePassthrough` is doing.** The chain is invoked with a *string* (the question). The retriever needs that string; the prompt's `{question}` slot also needs it. `RunnablePassthrough()` simply passes the input through unchanged so the same question reaches both. The dict runs its two branches in parallel, then merges into `{"context": ..., "question": ...}`.

The data flow:

```mermaid
flowchart LR
    Q["question: str"] --> P1["RunnablePassthrough()<br/>→ question"]
    Q --> R["retriever<br/>→ List[Document]"]
    R --> F["format_docs<br/>→ context str"]
    P1 --> M["{context, question}"]
    F --> M
    M --> PT["RAG_PROMPT"]
    PT --> LLM["ChatOpenAI"]
    LLM --> SP["StrOutputParser"]
    SP --> OUT["answer: str"]

    classDef parallel fill:#e8f5e9,stroke:#2e7d32,color:#000
    class P1,R,F parallel
```
*Notice the two parallel branches (green) feeding one merged dict. This parallel-then-merge shape is the LCEL idiom for "use the input in more than one place."*

### Step 4: Streaming (production matters)

Users hate waiting for a full answer to materialize. Because the chain is a Runnable, streaming is free:

```python
for token in rag_chain.stream("What is task decomposition?"):
    print(token, end="", flush=True)

# Async variant for web servers:
# async for token in rag_chain.astream("..."):
#     ...
```

---

## 💻 Returning Citations / Sources

An answer you can't verify is an answer you can't trust. Production RAG returns **both** the prose answer **and** the source documents that backed it, so the UI can render footnotes or "📄 view source" links.

The problem with the chain above is that `format_docs` consumes the documents — by the time you have the answer, the docs are gone. The fix is to **fork the retrieved documents**: send a copy to the prompt and keep a copy to return.

```mermaid
flowchart LR
    Q["question"] --> R["retriever"]
    R --> CTX["context (for prompt)"]
    R --> SRC["context (kept as sources)"]
    CTX --> GEN["prompt → LLM → answer"]
    GEN --> OUT["{answer, sources}"]
    SRC --> OUT

    classDef keep fill:#fff3cd,stroke:#f57f17,color:#000
    class SRC keep
```
*Notice the retriever output forks: one branch becomes prompt context and is consumed; the other (yellow) is preserved and returned next to the answer.*

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Build the answer-generation sub-chain that consumes formatted context.
generate = RAG_PROMPT | llm | StrOutputParser()

# RunnableParallel retrieves once, then fans the result out:
#   - "context": the raw docs (kept for citation)
#   - "question": passed through
# We then compute the answer AND surface the source docs.
rag_with_sources = RunnableParallel(
    context=retriever,
    question=RunnablePassthrough(),
).assign(
    answer=(
        # build prompt inputs from the parallel dict, then generate
        lambda x: generate.invoke(
            {"context": format_docs(x["context"]), "question": x["question"]}
        )
    )
)

result = rag_with_sources.invoke("What is task decomposition?")
print("ANSWER:\n", result["answer"])
print("\nSOURCES:")
for doc in result["context"]:
    print(" -", doc.metadata.get("source"),
          "| chars", doc.metadata.get("start_index"))
```

> 💡 For *inline* citations (e.g. the model writes `[1]`, `[2]` matching your numbered sources), use `with_structured_output` to make the model return a JSON object like `{"answer": "...", "citation_ids": [1, 3]}`. That gives you machine-checkable attributions. See [01-langchain-core/05-structured-outputs.md](../01-langchain-core/05-structured-outputs.md).

### Structured, verifiable citations

```python
from pydantic import BaseModel, Field

class CitedAnswer(BaseModel):
    """An answer with the IDs of the source chunks it relied on."""
    answer: str = Field(description="The answer, grounded in the context.")
    citation_ids: list[int] = Field(
        description="The [n] IDs of the context passages used to answer."
    )

cited_llm = llm.with_structured_output(CitedAnswer)

cited_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | cited_llm
)

out = cited_chain.invoke("What is task decomposition?")
print(out.answer)
print("Cited passages:", out.citation_ids)  # e.g. [1, 3] -> map back to docs
```

---

## 🌍 The "Context Window Assembly" View

The most important thing to internalize about RAG is **what the LLM actually sees**. It does not see your vector store, your retriever, or your `Document` objects. It sees one flat string of tokens — the assembled prompt — and that's it.

```mermaid
flowchart TB
    subgraph CW["🪟 The Context Window the LLM receives (one token stream)"]
        direction TB
        SYS["SYSTEM: instructions + guardrails<br/>('use only the context… say I don't know')"]
        CTX["RETRIEVED CONTEXT<br/>[1] chunk text…<br/>[2] chunk text…<br/>[3] chunk text…"]
        Q["HUMAN: the user's question"]
    end
    SYS --> CTX --> Q

    classDef sys fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef ctx fill:#fff3cd,stroke:#f57f17,color:#000
    classDef q fill:#e8f5e9,stroke:#2e7d32,color:#000
    class SYS sys
    class CTX ctx
    class Q q
```
*Notice everything competes for the same finite window. More retrieved chunks = more tokens = higher cost, higher latency, and — counterintuitively — often **worse** answers as the signal gets buried.*

This view explains three production realities at once:

- **Token budget is real.** Every chunk you retrieve costs input tokens on every call. Retrieving `k=20` chunks of 1000 chars is ~5–7K tokens of context *per question*. That adds up in cost and latency.
- **"Lost in the middle."** LLMs attend most strongly to the **start** and **end** of their context and can overlook material buried in the middle of a long block. Stuffing 20 chunks doesn't help if the answer is chunk #11. (Reranking — [07-advanced-rag](./07-advanced-rag.md) — puts the best chunk first.)
- **More context ≠ better.** There's a sweet spot. Past it, irrelevant chunks act as distractors and *degrade* the answer. Tuning `k` is real work, not an afterthought.

---

## 🔥 The Failure Modes of Naive RAG

The chain above is "naive RAG" — the standard baseline. It works surprisingly well on easy questions and fails in predictable ways on hard ones. Knowing the failure modes is what separates someone who *built a demo* from someone who can *ship a product*.

```mermaid
flowchart TD
    START["User question"] --> RET{"Retrieval<br/>good?"}
    RET -->|"No: wrong/missing chunks"| F1["❌ FAILURE 1: Bad retrieval<br/>answer is wrong or 'I don't know'"]
    RET -->|"Yes"| STUFF{"Context<br/>focused?"}
    STUFF -->|"No: too many chunks"| F2["❌ FAILURE 2: Context stuffing<br/>signal buried, lost-in-the-middle"]
    STUFF -->|"Yes"| GEN{"Model stays<br/>grounded?"}
    GEN -->|"No: ignores context"| F3["❌ FAILURE 3: Hallucination<br/>confident, unsupported claims"]
    GEN -->|"Yes"| OK["✅ Grounded, cited answer"]

    classDef fail fill:#ffebee,stroke:#c62828,color:#000
    classDef ok fill:#e8f5e9,stroke:#2e7d32,color:#000
    class F1,F2,F3 fail
    class OK ok
```
*Notice the failures are sequential gates: a question must survive retrieval, then survive context assembly, then survive generation. Most RAG quality problems are **retrieval** problems — fix those first.*

### Failure 1 — Bad retrieval (the #1 cause of bad RAG)

If the right chunk never makes it into the top-`k`, the model is doomed. Causes: poor chunking (answer split across a boundary), a question phrased differently from the source text (vocabulary mismatch), `k` too small, or a domain where pure semantic similarity misses exact terms (product codes, error IDs).
**First aids:** tune `chunk_size`/`overlap`, raise `k`, add **hybrid search** (dense + keyword), and **rewrite the query**. All covered in [07-advanced-rag](./07-advanced-rag.md).

### Failure 2 — Context stuffing

The naive instinct when retrieval is shaky is to crank `k` up. This backfires: you pay more, respond slower, and bury the one good chunk among nine distractors (lost-in-the-middle).
**First aids:** **rerank** to put the best chunk first and keep only the top few; **compress** chunks to just the relevant sentences. ([07-advanced-rag](./07-advanced-rag.md).)

### Failure 3 — Hallucination despite good context

Even with the answer in the prompt, a model may lean on its training priors, blend context with invented detail, or over-extrapolate. A weak prompt makes this worse.
**First aids:** a strict "use only the context" prompt (above), `temperature=0`, structured citations so claims are traceable, and an LLM-as-judge **faithfulness** eval that flags unsupported answers. ([10-observability-and-evaluation/04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md).)

---

## ✅ Best Practices

- **Use the same embedding model for ingestion and query.** Mismatched models produce incomparable vectors and silently broken retrieval.
- **Persist your index.** Re-embedding the corpus on every app start is slow and expensive. Use `persist_directory` (Chroma) or a managed store.
- **Always carry metadata** (source, page, section) from loader → splitter → store. It's the raw material for citations and metadata filtering.
- **Constrain the model in the prompt.** "Answer only from the context; say you don't know otherwise" is mandatory, not optional.
- **Set `temperature=0`** for factual QA to reduce drift from the provided context.
- **Return sources by default.** Treat an un-citable answer as a bug.
- **Start simple, then measure.** Ship naive RAG, build an eval set, and only add complexity (reranking, hybrid, agentic) where the numbers say you need it.
- **Stream answers** in user-facing apps for perceived speed.

## ❌ Anti-Patterns

- ❌ **Embedding whole documents** instead of chunks — produces blurry, unsearchable vectors.
- ❌ **Cranking `k` to 50** to "be safe" — buries the signal and inflates cost/latency.
- ❌ **No grounding instruction** in the prompt — invites hallucination.
- ❌ **Dumping raw `Document` objects** (with `repr`/metadata) into the prompt instead of clean formatted text — wastes tokens and confuses the model.
- ❌ **Re-indexing the entire corpus** for a one-document change — use incremental updates / content hashing.
- ❌ **Trusting the demo.** It worked on five hand-picked questions; that is not evidence it works on real traffic. Build an eval set.
- ❌ **Putting volatile values (timestamps, user IDs) at the front of a cached system prompt** — breaks prompt caching. Keep the stable prefix stable.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "I don't have enough information" on questions you *know* are answered | Right chunk not in top-`k` (bad retrieval) | Raise `k`; re-tune `chunk_size`/`overlap`; add hybrid search; rewrite query |
| Answer cites facts not in the docs | Hallucination / weak prompt | Strengthen grounding instruction; `temperature=0`; add citation check / faithfulness eval |
| Retrieval returns nonsense | Different embedding model at query vs. ingest time | Use the identical embeddings model everywhere |
| Answers vague or contradictory | Too many chunks → lost-in-the-middle | Lower `k`; add a reranker; compress context |
| Very slow / expensive per question | Large `k` × large `chunk_size` | Trim `k`; smaller chunks; rerank then keep top 3–5 |
| `sources` empty or wrong | Metadata dropped during split/store, or docs consumed before returning | Preserve metadata; fork docs (see citations section) |
| Index rebuilds every run | No `persist_directory` / not reloading the store | Persist on ingest; load the existing store at query time |
| Exact terms (error codes, SKUs) never retrieved | Pure dense search misses lexical matches | Add BM25 / hybrid search ([07-advanced-rag](./07-advanced-rag.md)) |

---

## 🛠️ Exercise / Mini-Challenge

**Goal:** build a working "chat with a document" pipeline and *feel* the failure modes.

1. **Build it.** Ingest a document of your choice (a blog post, a PDF, your README) using the Phase-1 code. Then build the LCEL query chain and ask 5 questions you know the answers to.
2. **Add citations.** Extend the chain to return `{answer, sources}`. Verify each answer's sources actually contain the claim.
3. **Break retrieval on purpose.** Set `k=1` and ask a question whose answer spans two chunks. Watch it fail. Now set `chunk_overlap=0` and re-ingest — does a boundary-spanning answer get lost? Restore `overlap=150` and compare.
4. **Break grounding on purpose.** Remove the "use only the context / say you don't know" sentence from the system prompt and ask a question your docs *don't* cover. Observe the hallucination. Put the sentence back.

> **Solution sketch:** Reuse the code in this lesson verbatim for steps 1–2. Step 3 demonstrates Failure 1 (and why overlap matters); step 4 demonstrates Failure 3 (and why the grounding instruction is load-bearing). Keep your 5 Q&A pairs — that's the seed of an eval set you'll grow in the evaluation section.

---

## 🎯 Key Takeaways

- RAG = **two phases**: offline **ingestion** (load → split → embed → store) and online **query** (retrieve → augment → generate). The vector store is the bridge.
- The LLM **never searches** your data — a retriever does, and hands the model a small bundle of text. **Bad retrieval = bad RAG**, full stop.
- The model only ever sees the **assembled context window**: system instructions + retrieved context + question. Think in tokens.
- A strict **grounding prompt** ("use only the context; say you don't know") is your cheapest defense against hallucination.
- **Return sources.** Un-citable answers are untrustworthy answers.
- Naive RAG fails in three predictable ways — **bad retrieval, context stuffing, hallucination** — and each has a known remedy in [07-advanced-rag](./07-advanced-rag.md).
- Ship simple, **measure**, then add complexity where evals demand it.

---

## 🔗 Related Topics

- [01-embeddings](./01-embeddings.md) · [02-vector-stores](./02-vector-stores.md) · [03-document-loaders](./03-document-loaders.md) · [04-text-splitters](./04-text-splitters.md) · [05-retrievers](./05-retrievers.md) — the ingredients used here
- [07-advanced-rag](./07-advanced-rag.md) — query transformation, hybrid search, reranking, compression: the fixes for the failure modes above
- [08-agentic-rag](./08-agentic-rag.md) — let an agent decide *whether and what* to retrieve, and self-correct
- [01-langchain-core/06-chains-and-lcel.md](../01-langchain-core/06-chains-and-lcel.md) — the LCEL composition used in every chain here
- [01-langchain-core/05-structured-outputs.md](../01-langchain-core/05-structured-outputs.md) — for verifiable, structured citations
- [10-observability-and-evaluation/04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md) — measuring retrieval quality & faithfulness
- [12-projects/01-production-rag-system.md](../12-projects/01-production-rag-system.md) — put it all together end-to-end

## 📚 Interview Notes / Further Reading

**Likely questions & crisp answers:**

- *"What are the two phases of RAG?"* — Offline ingestion (load, split, embed, store) and online query (retrieve, augment, generate), connected by a vector store.
- *"Why split documents into chunks?"* — Precision (return the relevant paragraph, not the whole doc) and embedding quality (one sharp vector per chunk vs. a blurry average over a whole document).
- *"Most common reason RAG gives bad answers?"* — Retrieval failure: the relevant chunk isn't in the top-`k`. Fix retrieval before touching the generator.
- *"Does more retrieved context always help?"* — No. Past a sweet spot, irrelevant chunks act as distractors (lost-in-the-middle) and increase cost/latency while degrading answers.
- *"How do you reduce hallucination in RAG?"* — Strict grounding prompt, `temperature=0`, return + check citations, and a faithfulness eval. RAG reduces but doesn't eliminate hallucination — the model can still ignore the context.
- *"RAG vs. fine-tuning for new knowledge?"* — RAG for fresh/changing/private facts (cheap, updatable, citable); fine-tuning for changing *behavior/format/style*. They're complementary, not either-or.

**Docs:** [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) · [LCEL](https://python.langchain.com/docs/concepts/lcel/) · the "Lost in the Middle" paper (Liu et al., 2023) for why context position matters.
