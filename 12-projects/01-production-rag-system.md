# Project 01 · Production RAG System

> **Level:** 🟡 Intermediate
> **Section:** 12-projects · **Prerequisites:** [RAG fundamentals](../02-rag/06-rag-fundamentals.md), [Advanced RAG](../02-rag/07-advanced-rag.md), [Production deployments](../11-production/01-production-deployments.md)
> **You'll be able to:** stand up a real RAG **service** — offline ingestion, online retrieval+generation with citations, a streaming API, caching, an evaluation harness, and tracing.

---

## 🎯 What You'll Build

A deployable question-answering **service** over your own documents. Not a notebook demo — a system with two planes:

- **Ingestion plane (offline):** load → split → embed → persist into a real vector DB (Chroma locally; pgvector/Qdrant in prod). Idempotent and re-runnable.
- **Serving plane (online):** a FastAPI app that retrieves relevant chunks, generates a **cited** answer, **streams** tokens to the client, **caches** repeat queries, and emits **traces**.
- **Evaluation harness:** a dataset + automated graders (faithfulness, relevance, citation accuracy) so you can prove the system works and catch regressions.

### Learning goals

By the end you will be able to:

1. Separate the **offline** and **online** halves of a RAG system and explain why that separation matters.
2. Build an **idempotent ingestion pipeline** with content-hash deduplication and stable chunk IDs.
3. Implement a **retrieval+generation chain** with LCEL that returns grounded answers **with inline citations**.
4. Serve it behind a **streaming FastAPI endpoint** with semantic + exact caching.
5. Wire up **LangSmith tracing** and an **offline eval harness** (faithfulness / answer relevance / context precision).
6. Reason about **cost, latency, and failure modes** in production.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph Offline["🗄️ Ingestion Plane (offline / batch)"]
        D["Documents<br/>(PDF · MD · HTML)"] --> L["Loaders"]
        L --> S["Splitter<br/>(recursive, token-aware)"]
        S --> H["Hash + dedup"]
        H --> E1["Embeddings"]
        E1 --> VS[("Vector DB<br/>Chroma / pgvector")]
    end

    subgraph Online["⚡ Serving Plane (online / request)"]
        U["Client"] -->|POST /chat| API["FastAPI"]
        API --> Cache{{"Cache hit?"}}
        Cache -->|yes| Stream["Stream cached answer"]
        Cache -->|no| RET["Retriever<br/>(MMR / hybrid)"]
        RET --> RR["Reranker (optional)"]
        RR --> CTX["Format context<br/>+ source IDs"]
        CTX --> LLM["LLM<br/>(grounded prompt)"]
        LLM --> CITE["Answer + citations"]
        CITE --> Stream
    end

    VS -. queried by .-> RET
    LLM -. traces .-> LS["LangSmith"]
    RET -. traces .-> LS

    classDef store fill:#e1f5fe,stroke:#0277bd,color:#000
    classDef llm fill:#fff3cd,stroke:#f57f17,color:#000
    class VS store
    class LLM,CITE llm
```
*Notice: the LLM never sees raw documents — only retrieved, formatted context tagged with source IDs so it can cite.*

### Request data/control flow

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI
    participant Ca as Cache
    participant R as Retriever
    participant M as LLM
    participant T as LangSmith

    C->>API: POST /chat {question}
    API->>Ca: lookup(normalized question)
    alt cache hit
        Ca-->>API: cached answer
        API-->>C: stream cached tokens
    else cache miss
        API->>R: retrieve(question, k)
        R-->>API: top-k chunks + metadata
        API->>M: prompt(context, question)
        M-->>API: streamed answer tokens
        API-->>C: SSE stream (tokens + citations)
        API->>Ca: store(question, answer)
    end
    API->>T: trace(retrieval, generation, latency, cost)
```
*Notice: caching short-circuits before retrieval; tracing happens regardless of cache state.*

---

## 📁 Project Structure

```
production-rag/
├── README.md
├── pyproject.toml            # or requirements.txt
├── .env                      # API keys (never commit)
├── config.py                 # typed settings (pydantic-settings)
├── ingest/
│   ├── __init__.py
│   ├── loaders.py            # source → Documents
│   ├── pipeline.py           # load → split → hash → embed → store
│   └── run_ingest.py         # CLI entrypoint
├── rag/
│   ├── __init__.py
│   ├── store.py              # vector store factory
│   ├── retriever.py          # retriever + optional reranker
│   ├── chain.py              # LCEL retrieval+generation with citations
│   └── cache.py              # exact + semantic cache
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI app + streaming endpoint
│   └── schemas.py            # request/response models
├── eval/
│   ├── dataset.jsonl         # questions + ground-truth refs
│   ├── graders.py            # faithfulness / relevance / citation
│   └── run_eval.py           # LangSmith evaluate()
└── data/                     # source documents
```

---

## ⚙️ Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

pip install -U \
  langchain langchain-core langchain-community \
  langchain-openai langchain-anthropic \
  langchain-chroma chromadb \
  langchain-text-splitters \
  fastapi "uvicorn[standard]" sse-starlette \
  pydantic-settings python-dotenv \
  langsmith pytest
```

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...           # used for embeddings
LANGSMITH_API_KEY=ls-...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=production-rag
```

### `config.py` — typed settings

```python
"""Central, typed configuration. Read from env once, import everywhere."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Models
    chat_model: str = "claude-sonnet-4-6"     # pick one available in your account
    embed_model: str = "text-embedding-3-small"
    temperature: float = 0.0

    # Vector store
    persist_dir: str = "./.chroma"
    collection: str = "docs"

    # Retrieval
    top_k: int = 5
    fetch_k: int = 20            # MMR candidate pool
    mmr_lambda: float = 0.5

    # Chunking
    chunk_size: int = 800        # tokens-ish via char proxy
    chunk_overlap: int = 120

    # Cache
    semantic_cache_threshold: float = 0.95


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

---

## 🗄️ Step 1 — Ingestion Pipeline

The ingestion plane runs **offline**. The cardinal rule: **make it idempotent.** Re-running ingestion on the same corpus must not create duplicate chunks. We achieve that with a content hash and **deterministic chunk IDs**.

### `ingest/loaders.py`

```python
"""Turn raw sources into LangChain Documents with clean metadata."""
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)

# Map file extensions to the right loader.
_LOADERS = {
    ".pdf": PyPDFLoader,
    ".md": UnstructuredMarkdownLoader,
    ".txt": TextLoader,
}


def load_directory(root: str) -> list[Document]:
    """Recursively load every supported file under `root`.

    Each Document gets a stable `source` (relative path) so citations and
    dedup are reproducible across machines.
    """
    docs: list[Document] = []
    root_path = Path(root)
    for path in root_path.rglob("*"):
        loader_cls = _LOADERS.get(path.suffix.lower())
        if loader_cls is None:
            continue
        loaded = loader_cls(str(path)).load()
        rel = str(path.relative_to(root_path))
        for d in loaded:
            d.metadata["source"] = rel          # stable, relative
            d.metadata.setdefault("page", d.metadata.get("page", 0))
        docs.extend(loaded)
    return docs
```

### `ingest/pipeline.py`

```python
"""load → split → hash → embed → store. Idempotent."""
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from ingest.loaders import load_directory
from rag.store import get_vector_store


def _split(docs: list[Document]) -> list[Document]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        # Split on natural boundaries first; fall back to characters.
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def _chunk_id(chunk: Document) -> str:
    """Deterministic ID = hash(source + page + content).

    Same content at the same location => same ID => upsert overwrites instead
    of duplicating. This is what makes re-ingestion safe.
    """
    key = f"{chunk.metadata.get('source')}|{chunk.metadata.get('page')}|{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def ingest(data_dir: str) -> int:
    """Run the full pipeline. Returns number of chunks upserted."""
    raw = load_directory(data_dir)
    chunks = _split(raw)

    ids = [_chunk_id(c) for c in chunks]
    # Tag each chunk with its own id so citations can reference it.
    for c, cid in zip(chunks, ids):
        c.metadata["chunk_id"] = cid

    store = get_vector_store()
    # add_documents with explicit ids => upsert semantics in Chroma.
    store.add_documents(documents=chunks, ids=ids)
    return len(chunks)
```

### `ingest/run_ingest.py`

```python
"""CLI: python -m ingest.run_ingest ./data"""
import sys
from dotenv import load_dotenv
from ingest.pipeline import ingest

if __name__ == "__main__":
    load_dotenv()
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./data"
    n = ingest(data_dir)
    print(f"✅ Ingested {n} chunks from {data_dir}")
```

> 🔗 The loaders/splitters/embeddings here are covered in depth in [`../02-rag/03-document-loaders.md`](../02-rag/03-document-loaders.md) and [`../02-rag/04-text-splitters.md`](../02-rag/04-text-splitters.md).

---

## 🔎 Step 2 — Vector Store & Retriever

### `rag/store.py`

```python
"""Vector store factory. Swap Chroma for pgvector/Qdrant in prod by editing
ONLY this file — everything downstream depends on the LangChain interface."""
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from config import get_settings


def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    return OpenAIEmbeddings(model=s.embed_model)


def get_vector_store() -> Chroma:
    s = get_settings()
    return Chroma(
        collection_name=s.collection,
        embedding_function=get_embeddings(),
        persist_directory=s.persist_dir,
    )
```

### `rag/retriever.py`

```python
"""Retriever with MMR (diversity) and an optional cross-encoder reranker.

MMR fights redundancy: top-k by pure similarity often returns 5 near-duplicate
chunks. MMR trades a little relevance for coverage.
"""
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from config import get_settings
from rag.store import get_vector_store


def get_retriever() -> BaseRetriever:
    s = get_settings()
    return get_vector_store().as_retriever(
        search_type="mmr",
        search_kwargs={"k": s.top_k, "fetch_k": s.fetch_k, "lambda_mult": s.mmr_lambda},
    )


def rerank(query: str, docs: list[Document], top_n: int = 5) -> list[Document]:
    """Optional second-stage reranker. Plug in Cohere Rerank or a local
    cross-encoder for a meaningful precision boost. No-op fallback shown."""
    try:
        from langchain_cohere import CohereRerank
        compressor = CohereRerank(model="rerank-english-v3.0", top_n=top_n)
        return compressor.compress_documents(documents=docs, query=query)
    except Exception:
        return docs[:top_n]
```

> 🔗 Retriever strategies (MMR, hybrid, reranking) live in [`../02-rag/05-retrievers.md`](../02-rag/05-retrievers.md) and [`../02-rag/07-advanced-rag.md`](../02-rag/07-advanced-rag.md).

---

## 🧩 Step 3 — Retrieval + Generation Chain with Citations

The heart of the system. We want answers that are **grounded** and **citable**. The trick: give each chunk a visible `[id]` in the prompt and instruct the model to cite those IDs. We then parse them back out.

### `rag/chain.py`

```python
"""LCEL chain: question -> retrieve -> format(context with [id]) -> LLM -> cited answer."""
from operator import itemgetter
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from config import get_settings
from rag.retriever import get_retriever, rerank

SYSTEM = """You are a precise question-answering assistant.
Answer ONLY from the provided context. If the context is insufficient, say
"I don't have enough information to answer that." Do NOT use prior knowledge.

Cite sources inline using their bracketed id, e.g. [a1b2]. Every factual
sentence must carry at least one citation."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Context:\n{context}\n\nQuestion: {question}\n\nGrounded, cited answer:"),
])


def _format_context(docs: list[Document]) -> str:
    """Render each chunk with a short id the model can cite."""
    blocks = []
    for d in docs:
        cid = d.metadata.get("chunk_id", "????")[:4]
        src = d.metadata.get("source", "unknown")
        blocks.append(f"[{cid}] (source: {src})\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def _model():
    s = get_settings()
    return ChatAnthropic(model=s.chat_model, temperature=s.temperature)


def build_chain():
    """Returns a Runnable that takes {'question': str} and yields
    {'answer': str, 'sources': list[dict]} when invoked, and streams the
    answer when .stream() is used."""
    retriever = get_retriever()

    def retrieve_and_rerank(q: str) -> list[Document]:
        docs = retriever.invoke(q)
        return rerank(q, docs)

    # Compute docs once, fan them into both the prompt and the output.
    retrieved = RunnableLambda(retrieve_and_rerank)

    answer_chain = (
        {
            "context": lambda x: _format_context(x["docs"]),
            "question": itemgetter("question"),
        }
        | PROMPT
        | _model()
        | StrOutputParser()
    )

    chain = (
        RunnablePassthrough.assign(docs=lambda x: retrieved.invoke(x["question"]))
        | RunnablePassthrough.assign(answer=answer_chain)
        | RunnableLambda(_attach_sources)
    )
    return chain


def _attach_sources(x: dict) -> dict:
    """Build a clean sources list for the API response."""
    sources = [
        {
            "id": d.metadata.get("chunk_id", "")[:4],
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
        }
        for d in x["docs"]
    ]
    return {"answer": x["answer"], "sources": sources}
```

> 🔗 LCEL composition patterns are in [`../01-langchain-core/06-chains-and-lcel.md`](../01-langchain-core/06-chains-and-lcel.md). RAG-with-citations is expanded in [`../02-rag/07-advanced-rag.md`](../02-rag/07-advanced-rag.md).

---

## ⚡ Step 4 — Caching

Two layers. **Exact cache** for identical questions (fast, free). **Semantic cache** for paraphrases (embed the question, look up near-duplicates).

### `rag/cache.py`

```python
"""Exact + semantic cache. In prod, back these with Redis / a vector DB."""
import hashlib
import numpy as np
from rag.store import get_embeddings
from config import get_settings

_exact: dict[str, dict] = {}
_semantic: list[tuple[list[float], dict]] = []   # (embedding, payload)
_embedder = None


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def _embed(q: str) -> list[float]:
    global _embedder
    if _embedder is None:
        _embedder = get_embeddings()
    return _embedder.embed_query(q)


def _cosine(a: list[float], b: list[float]) -> float:
    av, bv = np.array(a), np.array(b)
    return float(av @ bv / (np.linalg.norm(av) * np.linalg.norm(bv)))


def lookup(question: str) -> dict | None:
    key = hashlib.sha256(_norm(question).encode()).hexdigest()
    if key in _exact:
        return {**_exact[key], "cache": "exact"}

    s = get_settings()
    qv = _embed(question)
    best, best_score = None, 0.0
    for vec, payload in _semantic:
        score = _cosine(qv, vec)
        if score > best_score:
            best, best_score = payload, score
    if best and best_score >= s.semantic_cache_threshold:
        return {**best, "cache": "semantic", "similarity": round(best_score, 3)}
    return None


def store(question: str, payload: dict) -> None:
    key = hashlib.sha256(_norm(question).encode()).hexdigest()
    _exact[key] = payload
    _semantic.append((_embed(question), payload))
```

> ⚠️ The in-memory dicts above are for learning. In production use **Redis** (exact, with TTL) and a **vector index** (semantic). LangChain also ships `langchain.cache` integrations — see [`../11-production/03-performance-optimization.md`](../11-production/03-performance-optimization.md).

---

## 🌐 Step 5 — Streaming FastAPI Endpoint

### `app/schemas.py`

```python
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stream: bool = True


class Source(BaseModel):
    id: str
    source: str | None = None
    page: int | None = None
```

### `app/main.py`

```python
"""FastAPI app. /chat streams tokens via Server-Sent Events; /chat/sync is
the non-streaming variant used by the eval harness."""
import json
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from sse_starlette.sse import EventSourceResponse

from app.schemas import ChatRequest
from rag.chain import build_chain, _format_context, _attach_sources, _model, PROMPT
from rag import cache
from rag.retriever import get_retriever, rerank

load_dotenv()
_chain = None
_retriever = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _chain, _retriever
    _chain = build_chain()
    _retriever = get_retriever()
    yield


app = FastAPI(title="Production RAG", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat/sync")
async def chat_sync(req: ChatRequest):
    """Non-streaming: returns full answer + sources. Used by eval."""
    cached = cache.lookup(req.question)
    if cached:
        return cached
    result = await _chain.ainvoke({"question": req.question})
    cache.store(req.question, result)
    return result


@app.post("/chat")
async def chat(req: ChatRequest):
    """Streaming endpoint. Streams answer tokens, then a final 'sources' event."""

    async def event_gen():
        cached = cache.lookup(req.question)
        if cached:
            yield {"event": "token", "data": cached["answer"]}
            yield {"event": "sources", "data": json.dumps(cached["sources"])}
            yield {"event": "done", "data": "cached"}
            return

        # Retrieve once, then stream generation.
        docs = rerank(req.question, _retriever.invoke(req.question))
        context = _format_context(docs)
        gen = _model() | (lambda m: m)   # stream from the model directly
        messages = PROMPT.format_messages(context=context, question=req.question)

        collected = []
        async for chunk in _model().astream(messages):
            piece = chunk.content or ""
            collected.append(piece)
            if piece:
                yield {"event": "token", "data": piece}

        result = _attach_sources({"docs": docs, "answer": "".join(collected)})
        cache.store(req.question, result)
        yield {"event": "sources", "data": json.dumps(result["sources"])}
        yield {"event": "done", "data": "ok"}

    return EventSourceResponse(event_gen())
```

### How to run

```bash
# 1. Ingest your corpus (one time / on update)
python -m ingest.run_ingest ./data

# 2. Serve
uvicorn app.main:app --reload --port 8000

# 3. Query (streaming)
curl -N -X POST localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our refund policy?"}'

# 4. Query (sync, for scripts)
curl -X POST localhost:8000/chat/sync \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our refund policy?"}'
```

### Sample I/O

```text
# Streaming events (SSE)
event: token  data: Our refund
event: token  data:  policy allows returns within 30 days
event: token  data:  of purchase [a1b2].
event: sources data: [{"id":"a1b2","source":"policies/refunds.md","page":0}]
event: done   data: ok
```

```json
// /chat/sync response
{
  "answer": "Our refund policy allows returns within 30 days of purchase [a1b2]. Items must be unused [c3d4].",
  "sources": [
    {"id": "a1b2", "source": "policies/refunds.md", "page": 0},
    {"id": "c3d4", "source": "policies/refunds.md", "page": 1}
  ]
}
```

---

## ✅ Step 6 — How To Evaluate It

A RAG system without evaluation is a liability. We measure three things, each catching a different failure:

| Metric | Question it answers | Catches |
|--------|--------------------|---------|
| **Faithfulness** | Is the answer supported by the retrieved context? | Hallucination |
| **Answer relevance** | Does the answer address the question? | Off-topic / evasive answers |
| **Context precision** | Were the retrieved chunks actually relevant? | Bad retrieval |

### `eval/dataset.jsonl`

```jsonl
{"question": "What is our refund policy?", "reference": "Returns within 30 days, items unused."}
{"question": "How do I reset my password?", "reference": "Use the 'Forgot password' link on the login page."}
{"question": "What plans include SSO?", "reference": "SSO is available on Enterprise plans only."}
```

### `eval/graders.py` — LLM-as-judge graders

```python
"""LLM-as-judge graders. Each returns a 0/1 (or 0–1) score + reasoning."""
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

judge = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


class Grade(BaseModel):
    score: int = Field(description="1 if criterion met, else 0")
    reasoning: str


def _grader(criterion: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are a strict grader. Criterion: {criterion}. Return 1 only if fully met."),
        ("human", "{payload}"),
    ])
    return prompt | judge.with_structured_output(Grade)


faithfulness = _grader(
    "Every claim in the ANSWER is directly supported by the CONTEXT. No outside facts."
)
relevance = _grader("The ANSWER directly and completely addresses the QUESTION.")


def grade_faithfulness(answer: str, context: str) -> Grade:
    return faithfulness.invoke({"payload": f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"})


def grade_relevance(question: str, answer: str) -> Grade:
    return relevance.invoke({"payload": f"QUESTION:\n{question}\n\nANSWER:\n{answer}"})


def citation_accuracy(answer: str, source_ids: list[str]) -> float:
    """Fraction of bracketed citations in the answer that map to a real source."""
    import re
    cited = set(re.findall(r"\[([a-f0-9]{4})\]", answer))
    if not cited:
        return 0.0
    valid = {s[:4] for s in source_ids}
    return len(cited & valid) / len(cited)
```

### `eval/run_eval.py` — run with LangSmith

```python
"""Build a LangSmith dataset from dataset.jsonl, then run evaluate()."""
import json
from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import evaluate

from rag.chain import build_chain, _format_context
from rag.retriever import get_retriever, rerank
from eval.graders import grade_faithfulness, grade_relevance, citation_accuracy

load_dotenv()
client = Client()
DATASET = "production-rag-eval"


def ensure_dataset():
    if client.has_dataset(dataset_name=DATASET):
        return
    ds = client.create_dataset(DATASET)
    with open("eval/dataset.jsonl") as f:
        for line in f:
            row = json.loads(line)
            client.create_example(
                inputs={"question": row["question"]},
                outputs={"reference": row["reference"]},
                dataset_id=ds.id,
            )


_chain = build_chain()
_retriever = get_retriever()


def target(inputs: dict) -> dict:
    return _chain.invoke({"question": inputs["question"]})


def faithfulness_eval(run, example):
    out = run.outputs
    docs = rerank(example.inputs["question"], _retriever.invoke(example.inputs["question"]))
    ctx = _format_context(docs)
    g = grade_faithfulness(out["answer"], ctx)
    return {"key": "faithfulness", "score": g.score, "comment": g.reasoning}


def relevance_eval(run, example):
    g = grade_relevance(example.inputs["question"], run.outputs["answer"])
    return {"key": "relevance", "score": g.score, "comment": g.reasoning}


def citation_eval(run, example):
    ids = [s["id"] for s in run.outputs["sources"]]
    return {"key": "citation_accuracy", "score": citation_accuracy(run.outputs["answer"], ids)}


if __name__ == "__main__":
    ensure_dataset()
    results = evaluate(
        target,
        data=DATASET,
        evaluators=[faithfulness_eval, relevance_eval, citation_eval],
        experiment_prefix="rag-baseline",
    )
    print("Done. Open the experiment in LangSmith to inspect per-example scores.")
```

```bash
python -m eval.run_eval
```

> 🔗 Evaluation frameworks and LLM-as-judge are covered in [`../10-observability-and-evaluation/04-evaluation-frameworks.md`](../10-observability-and-evaluation/04-evaluation-frameworks.md). Use this harness in CI to **gate deploys** on a minimum faithfulness score.

---

## 📈 Observability

LangSmith tracing is automatic once `LANGSMITH_TRACING=true` — every `.invoke`/`.astream` becomes a trace. What to watch in production:

- **Retrieval recall:** are the right chunks showing up? Inspect the retriever span's outputs.
- **Token & cost per request:** the generation span reports usage. Set alerts on p95 cost.
- **Latency breakdown:** retrieval vs rerank vs generation. Streaming hides total latency from users but not from your bill.
- **Cache hit rate:** log it; a low rate on a repetitive workload means your normalization or threshold is off.

> 🔗 [`../10-observability-and-evaluation/03-tracing.md`](../10-observability-and-evaluation/03-tracing.md) and [`../10-observability-and-evaluation/01-langsmith.md`](../10-observability-and-evaluation/01-langsmith.md).

---

## 🏭 Productionization Notes

```mermaid
flowchart LR
    subgraph Prod["Production topology"]
        LB["Load balancer"] --> API1["API replica 1"]
        LB --> API2["API replica 2"]
        API1 --> RD[("Redis<br/>cache")]
        API2 --> RD
        API1 --> PG[("pgvector /<br/>Qdrant")]
        API2 --> PG
        WK["Ingest worker<br/>(cron / queue)"] --> PG
    end
    classDef store fill:#e1f5fe,stroke:#0277bd,color:#000
    class RD,PG store
```

- **Swap the vector store.** Chroma is great locally; move to **pgvector** (if you already run Postgres) or **Qdrant** for scale. Only `rag/store.py` changes.
- **Decouple ingestion.** Run it as a scheduled job or queue worker, not inside the API process. Re-ingestion is safe because of deterministic chunk IDs.
- **Cache in Redis** with TTLs; persist the semantic cache in your vector DB.
- **Add a reranker** (Cohere Rerank / BGE cross-encoder) — usually the highest-ROI quality improvement.
- **Guardrails:** validate input length, strip prompt-injection patterns from retrieved docs, and refuse when context is empty. See [`../10-observability-and-evaluation/05-guardrails.md`](../10-observability-and-evaluation/05-guardrails.md).
- **Cost controls:** cap `top_k`, use a smaller embedding model, cache aggressively, and consider a cheaper model for generation. See [`../11-production/04-cost-optimization.md`](../11-production/04-cost-optimization.md).
- **Scaling & deploy:** [`../11-production/01-production-deployments.md`](../11-production/01-production-deployments.md), [`../11-production/02-scaling-considerations.md`](../11-production/02-scaling-considerations.md).

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Duplicate chunks after re-ingest | Non-deterministic IDs | Use content-hash IDs + upsert (Step 1) |
| Answers cite facts not in docs | Prompt allows prior knowledge | Tighten system prompt; lower temperature; add faithfulness gate |
| "I don't have enough info" on valid questions | Retrieval miss | Increase `fetch_k`, add hybrid search, add reranker |
| Citations point to nothing | IDs in prompt ≠ IDs in sources | Use the same 4-char `chunk_id` slice in both places |
| Streaming feels slow to start | Retrieval blocks first token | Pre-warm retriever; consider speculative retrieval; show a "searching…" event |
| High cost | Large `top_k` + big model | Trim context, rerank to fewer chunks, downsize model |

---

## 🛠️ Extensions & Exercises

1. **Hybrid retrieval.** Add BM25 (keyword) alongside vector search and fuse with Reciprocal Rank Fusion.
2. **Reranker A/B.** Wire in Cohere Rerank, run the eval harness with and without it, and report the faithfulness/precision delta.
3. **Conversational RAG.** Add chat history + a query-rewriting step that resolves "it"/"that" against prior turns.
4. **Incremental ingestion.** Track a manifest of ingested file hashes; only re-embed changed files.
5. **CI gate.** Fail the build if mean faithfulness drops below 0.9 on the eval set.
6. **Multi-tenant.** Add a `tenant_id` metadata filter so each customer only retrieves their own docs (a stepping stone to Project 07).

---

## 🎯 Key Takeaways

- A RAG system is **two systems**: an offline ingestion plane and an online serving plane. Design and evaluate them separately.
- **Idempotent ingestion** (content-hash IDs + upsert) is what makes the pipeline operable.
- Citations come from **putting source IDs in the prompt** and parsing them back — grounding is a prompt + data design choice.
- **Cache before you retrieve**, trace everything, and **gate deploys on evaluation**.
- The vector store, reranker, and model are swappable knobs — keep them behind interfaces so you can tune in production.

---

## 🔗 Related Topics

- [`../02-rag/`](../02-rag/) — the full RAG concept track (embeddings → agentic RAG)
- [`../02-rag/06-rag-fundamentals.md`](../02-rag/06-rag-fundamentals.md) · [`../02-rag/07-advanced-rag.md`](../02-rag/07-advanced-rag.md)
- [`../11-production/`](../11-production/) — deploy, scale, cost, security
- [`../10-observability-and-evaluation/`](../10-observability-and-evaluation/) — tracing & evaluation
- **Next project:** [`./02-agentic-rag-system.md`](./02-agentic-rag-system.md) — make retrieval a control-flow decision.
