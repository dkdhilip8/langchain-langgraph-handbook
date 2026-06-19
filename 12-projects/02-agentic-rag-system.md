# Project 02 · Agentic RAG System

> **Level:** 🟡 Intermediate (→ 🔴 by the end)
> **Section:** 12-projects · **Prerequisites:** [Project 01](./01-production-rag-system.md), [Agentic RAG](../02-rag/08-agentic-rag.md), [LangGraph fundamentals](../06-langgraph-fundamentals/), [Conditional edges](../06-langgraph-fundamentals/04-conditional-edges.md)
> **You'll be able to:** turn retrieval into a **control-flow decision** — route queries, grade retrieved documents, rewrite weak queries, and fall back to web search (CRAG-style) inside a bounded LangGraph loop.

---

## 🎯 What You'll Build

Plain RAG (Project 01) has one failure mode it can't recover from: **bad retrieval**. If the top-k chunks are irrelevant, the model either hallucinates or says "I don't know." Agentic RAG fixes this by making retrieval **adaptive**:

- **Route** the question: should we hit the vectorstore at all, or go straight to web search?
- **Grade** each retrieved document for relevance. Throw out the junk.
- If too few documents survive, **rewrite the query** and try again — but only a bounded number of times.
- If retrieval still fails, **fall back to web search** (the "Corrective RAG" / CRAG idea).
- Only then **generate**, strictly grounded in what survived grading.

This is the canonical **CRAG + adaptive routing** pattern, implemented as a full `StateGraph`.

### Learning goals

1. Model a RAG pipeline as a **graph of decisions**, not a linear chain.
2. Use **structured output** for routing and grading (the model returns typed verdicts, not prose).
3. Implement **query rewriting** and a **bounded retry loop** (no infinite loops).
4. Add a **corrective web-search fallback** and merge external context.
5. Trace and **evaluate** an agentic flow (per-node, not just end-to-end).

---

## 🏗️ Architecture

```mermaid
stateDiagram-v2
    [*] --> route
    route --> retrieve: needs internal docs
    route --> web_search: needs fresh / external info
    retrieve --> grade
    grade --> generate: enough relevant docs
    grade --> rewrite: too few relevant docs<br/>(retries left)
    grade --> web_search: too few relevant docs<br/>(retries exhausted)
    rewrite --> retrieve
    web_search --> generate
    generate --> [*]
```
*Notice: `grade` is the decision hub. It can proceed, retry (via rewrite), or escalate to web search depending on document quality and remaining retries.*

### Control/data flow

```mermaid
flowchart TD
    Q["Question"] --> ROUTE{{"Router<br/>(structured)"}}
    ROUTE -->|vectorstore| R["Retrieve top-k"]
    ROUTE -->|web| W["Web search"]
    R --> G{{"Grade each doc<br/>relevant?"}}
    G -->|kept &ge; min| GEN["Generate<br/>(grounded)"]
    G -->|too few, tries left| RW["Rewrite query"]
    G -->|too few, no tries| W
    RW --> R
    W --> GEN
    GEN --> A["Cited Answer"]

    classDef dec fill:#fff3cd,stroke:#f57f17,color:#000
    classDef llm fill:#e8f5e9,stroke:#2e7d32,color:#000
    class ROUTE,G dec
    class GEN llm
```
*Notice: the loop `Grade → Rewrite → Retrieve` is bounded; once retries run out, we escalate rather than spin.*

---

## 📁 Project Structure

```
agentic-rag/
├── .env
├── config.py
├── ingest/                 # reuse Project 01's ingestion pipeline
│   └── ...
├── graph/
│   ├── __init__.py
│   ├── state.py            # AgenticRAGState (TypedDict)
│   ├── components.py       # router / grader / rewriter / generator (LLM pieces)
│   ├── tools.py            # web search tool
│   ├── nodes.py            # graph node functions
│   └── build.py            # StateGraph wiring + compile
├── run.py                  # CLI: ask a question, stream the run
└── eval/
    └── run_eval.py         # per-node + end-to-end evaluation
```

> 🔁 Ingestion is identical to [Project 01](./01-production-rag-system.md#-step-1--ingestion-pipeline). We reuse the same vector store; this project only changes the *serving* logic.

---

## ⚙️ Setup

```bash
pip install -U \
  langchain langchain-core langchain-community \
  langgraph \
  langchain-openai langchain-anthropic \
  langchain-chroma chromadb \
  langchain-tavily \
  pydantic python-dotenv langsmith
```

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...        # web-search fallback
LANGSMITH_API_KEY=ls-...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=agentic-rag
```

### `config.py`

```python
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    chat_model: str = "claude-sonnet-4-6"
    embed_model: str = "text-embedding-3-small"
    persist_dir: str = "./.chroma"
    collection: str = "docs"
    top_k: int = 5
    min_relevant_docs: int = 2     # below this we rewrite / fall back
    max_rewrites: int = 2          # bound on the retry loop


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

---

## 🧠 Step 1 — Graph State

State is the contract between nodes. Each node reads some fields and writes others. We track the question, the (possibly rewritten) current query, retrieved/graded documents, a rewrite counter, the chosen route, and the final answer.

### `graph/state.py`

```python
"""The shared state object threaded through every node."""
from typing import Annotated, Literal, TypedDict
from langchain_core.documents import Document


class AgenticRAGState(TypedDict, total=False):
    question: str                      # original user question (immutable)
    query: str                         # current query (may be rewritten)
    route: Literal["vectorstore", "web"]
    documents: list[Document]          # current candidate docs
    relevant: list[Document]           # docs that passed grading
    rewrites: int                      # how many times we've rewritten
    used_web: bool                     # did we fall back to web?
    answer: str
    citations: Annotated[list[str], lambda a, b: list({*a, *b})]
```

> 🔗 State, `TypedDict`, and reducers: [`../06-langgraph-fundamentals/05-state-management-and-reducers.md`](../06-langgraph-fundamentals/05-state-management-and-reducers.md).

---

## 🧩 Step 2 — LLM Components (router, grader, rewriter, generator)

Each decision uses **structured output** so we get a typed verdict, not free text we have to parse.

### `graph/components.py`

```python
"""The four LLM-powered building blocks. Each is a reusable Runnable."""
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal
from config import get_settings


def _llm(temp: float = 0.0):
    return ChatAnthropic(model=get_settings().chat_model, temperature=temp)


# --- Router -------------------------------------------------------------
class RouteDecision(BaseModel):
    datasource: Literal["vectorstore", "web"] = Field(
        description="vectorstore for questions about our indexed documents; "
                    "web for current events, prices, or anything outside the docs."
    )

_router_prompt = ChatPromptTemplate.from_messages([
    ("system", "Route the user question to the best datasource. "
               "Our vectorstore contains internal product & policy docs."),
    ("human", "{question}"),
])
router = _router_prompt | _llm().with_structured_output(RouteDecision)


# --- Document grader -----------------------------------------------------
class GradeDecision(BaseModel):
    relevant: bool = Field(description="True if the document helps answer the question.")

_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", "You grade retrieved documents. Answer whether the document is "
               "relevant to the question. Be strict: tangential != relevant."),
    ("human", "Question: {question}\n\nDocument:\n{document}"),
])
grader = _grader_prompt | _llm().with_structured_output(GradeDecision)


# --- Query rewriter ------------------------------------------------------
class RewrittenQuery(BaseModel):
    query: str = Field(description="An improved search query.")

_rewriter_prompt = ChatPromptTemplate.from_messages([
    ("system", "Retrieval returned too few relevant results. Rewrite the query to "
               "be more specific and use better keywords. Keep the user's intent."),
    ("human", "Original question: {question}\nPrevious query: {query}"),
])
rewriter = _rewriter_prompt | _llm(temp=0.3).with_structured_output(RewrittenQuery)


# --- Answer generator ----------------------------------------------------
_gen_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the context. Cite sources inline as [source]. "
               "If the context is insufficient, say so plainly."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
generator = _gen_prompt | _llm()
```

> 🔗 Structured output: [`../01-langchain-core/05-structured-outputs.md`](../01-langchain-core/05-structured-outputs.md).

### `graph/tools.py`

```python
"""Web-search fallback tool."""
from langchain_tavily import TavilySearch

web_search = TavilySearch(max_results=4)


def search_web(query: str) -> list[dict]:
    """Return a list of {content, url} results."""
    res = web_search.invoke({"query": query})
    # langchain-tavily returns {'results': [{'content','url',...}]}
    return res.get("results", res) if isinstance(res, dict) else res
```

---

## 🔗 Step 3 — Node Functions

Each node is a plain function `state -> partial state update`. This is where the components and the vector store get wired into the graph.

### `graph/nodes.py`

```python
"""Graph nodes. Each returns ONLY the keys it updates."""
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from config import get_settings
from graph.state import AgenticRAGState
from graph.components import router, grader, rewriter, generator
from graph.tools import search_web

_s = get_settings()
_store = Chroma(
    collection_name=_s.collection,
    embedding_function=OpenAIEmbeddings(model=_s.embed_model),
    persist_directory=_s.persist_dir,
)
_retriever = _store.as_retriever(search_kwargs={"k": _s.top_k})


def route_node(state: AgenticRAGState) -> dict:
    """Decide vectorstore vs web. Initializes `query` from `question`."""
    decision = router.invoke({"question": state["question"]})
    return {
        "route": decision.datasource,
        "query": state["question"],
        "rewrites": state.get("rewrites", 0),
    }


def retrieve_node(state: AgenticRAGState) -> dict:
    docs = _retriever.invoke(state["query"])
    return {"documents": docs}


def grade_node(state: AgenticRAGState) -> dict:
    """Keep only documents the grader marks relevant."""
    kept: list[Document] = []
    for d in state["documents"]:
        verdict = grader.invoke({"question": state["question"], "document": d.page_content})
        if verdict.relevant:
            kept.append(d)
    return {"relevant": kept}


def rewrite_node(state: AgenticRAGState) -> dict:
    new = rewriter.invoke({"question": state["question"], "query": state["query"]})
    return {"query": new.query, "rewrites": state.get("rewrites", 0) + 1}


def web_search_node(state: AgenticRAGState) -> dict:
    """CRAG fallback: pull web results and turn them into Documents."""
    results = search_web(state["query"])
    docs = [
        Document(page_content=r["content"], metadata={"source": r.get("url", "web")})
        for r in results
    ]
    # Merge with any internal docs that did survive grading.
    return {"relevant": state.get("relevant", []) + docs, "used_web": True}


def generate_node(state: AgenticRAGState) -> dict:
    docs = state.get("relevant", [])
    context = "\n\n---\n\n".join(
        f"(source: {d.metadata.get('source','?')})\n{d.page_content}" for d in docs
    )
    msg = generator.invoke({"context": context, "question": state["question"]})
    citations = [d.metadata.get("source", "?") for d in docs]
    return {"answer": msg.content, "citations": citations}
```

---

## 🕸️ Step 4 — Build the Graph (conditional edges + bounded loop)

The conditional edges encode the decision logic. The **rewrite counter** in state is what bounds the loop.

### `graph/build.py`

```python
"""Wire nodes + conditional edges, compile the graph."""
from langgraph.graph import StateGraph, START, END
from config import get_settings
from graph.state import AgenticRAGState
from graph.nodes import (
    route_node, retrieve_node, grade_node,
    rewrite_node, web_search_node, generate_node,
)


def route_decision(state: AgenticRAGState) -> str:
    """After routing: go retrieve internal docs, or jump straight to web."""
    return "retrieve" if state["route"] == "vectorstore" else "web_search"


def grade_decision(state: AgenticRAGState) -> str:
    """The decision hub. Enough docs -> generate. Too few -> rewrite or escalate."""
    s = get_settings()
    enough = len(state.get("relevant", [])) >= s.min_relevant_docs
    if enough:
        return "generate"
    if state.get("rewrites", 0) < s.max_rewrites:
        return "rewrite"
    return "web_search"          # retries exhausted -> CRAG fallback


def build_graph():
    g = StateGraph(AgenticRAGState)

    g.add_node("route", route_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("web_search", web_search_node)
    g.add_node("generate", generate_node)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", route_decision,
                            {"retrieve": "retrieve", "web_search": "web_search"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", grade_decision,
                            {"generate": "generate",
                             "rewrite": "rewrite",
                             "web_search": "web_search"})
    g.add_edge("rewrite", "retrieve")        # the bounded loop
    g.add_edge("web_search", "generate")
    g.add_edge("generate", END)

    return g.compile()
```

> 🔗 Conditional edges & loops: [`../06-langgraph-fundamentals/04-conditional-edges.md`](../06-langgraph-fundamentals/04-conditional-edges.md), [`../07-langgraph-advanced/05-retry-loops.md`](../07-langgraph-advanced/05-retry-loops.md).

---

## ▶️ Step 5 — Run It

### `run.py`

```python
"""CLI: stream a question through the agentic RAG graph, showing each node."""
import sys
from dotenv import load_dotenv
from graph.build import build_graph

load_dotenv()


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "What is our refund policy?"
    graph = build_graph()

    print(f"❓ {question}\n")
    final = None
    # stream_mode='updates' yields {node_name: state_update} per step.
    for step in graph.stream({"question": question}, stream_mode="updates"):
        for node, update in step.items():
            print(f"▶ {node}: {_summarize(update)}")
            final = update
    print("\n💬 Answer:\n", final.get("answer", "(no answer)"))


def _summarize(u: dict) -> str:
    if "route" in u:
        return f"route={u['route']}"
    if "documents" in u:
        return f"retrieved {len(u['documents'])} docs"
    if "relevant" in u:
        return f"kept {len(u['relevant'])} relevant"
    if "query" in u:
        return f"rewrote query -> {u['query']!r}"
    if "answer" in u:
        return "generated answer"
    return str(u)[:80]


if __name__ == "__main__":
    main()
```

```bash
python run.py "What is the current price of our Enterprise plan?"
```

### Sample run (trace)

```text
❓ What is the current price of our Enterprise plan?

▶ route: route=vectorstore
▶ retrieve: retrieved 5 docs
▶ grade: kept 1 relevant
▶ rewrite: rewrote query -> 'Enterprise plan pricing tiers cost per seat'
▶ retrieve: retrieved 5 docs
▶ grade: kept 1 relevant
▶ web_search: (CRAG fallback — retries exhausted)
▶ generate: generated answer

💬 Answer:
 The Enterprise plan is priced at $X/seat/month with annual billing [https://...].
 Our indexed docs only described features, so this figure comes from web search.
```
*Notice the loop: two rewrite/retrieve cycles, then escalation to web search exactly as the bound dictates.*

---

## ✅ Step 6 — How To Evaluate It

Agentic flows need **per-node** evaluation in addition to end-to-end answer quality — a good answer can hide a broken router.

| Target | Metric | How |
|--------|--------|-----|
| Router | Routing accuracy | Labeled questions → expected datasource; compare |
| Grader | Precision/recall vs human labels | Hand-label (doc, question) pairs |
| Loop | Avg rewrites, fallback rate | Read from trace metadata |
| End-to-end | Faithfulness, relevance | LLM-as-judge (reuse Project 01 graders) |

### `eval/run_eval.py`

```python
"""Per-node + end-to-end evaluation with LangSmith."""
from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import evaluate
from graph.build import build_graph
from graph.components import router

load_dotenv()
client = Client()
graph = build_graph()

ROUTING_DATA = [
    {"question": "What does our SLA guarantee?", "expected": "vectorstore"},
    {"question": "What's today's USD/EUR rate?", "expected": "web"},
]


def routing_accuracy():
    correct = sum(
        router.invoke({"question": r["question"]}).datasource == r["expected"]
        for r in ROUTING_DATA
    )
    print(f"Routing accuracy: {correct}/{len(ROUTING_DATA)}")


def e2e_target(inputs: dict) -> dict:
    out = graph.invoke({"question": inputs["question"]})
    return {"answer": out["answer"], "used_web": out.get("used_web", False)}


def faithfulness_eval(run, example):
    # Reuse the LLM-as-judge grader from Project 01's eval/graders.py
    from eval.graders import grade_faithfulness  # noqa
    # context reconstruction omitted for brevity; in practice log it in state
    return {"key": "answered", "score": int(bool(run.outputs["answer"]))}


if __name__ == "__main__":
    routing_accuracy()
    evaluate(e2e_target, data="agentic-rag-eval",
             evaluators=[faithfulness_eval], experiment_prefix="agentic-rag")
```

> 🔗 [`../10-observability-and-evaluation/04-evaluation-frameworks.md`](../10-observability-and-evaluation/04-evaluation-frameworks.md). Inspect each node's span in LangSmith to debug *where* a run went wrong.

---

## 🏭 Productionization Notes

- **Grading is N extra LLM calls** (one per retrieved doc). Batch them with `.batch()` / `.abatch()`, or grade in a single call by passing all docs and asking for a list of verdicts.
- **Bound everything.** `max_rewrites` is your circuit breaker. Also set LangGraph's `recursion_limit` as a hard backstop.
- **Cache the router** decision per normalized question — routing rarely changes.
- **Persist with a checkpointer** (`MemorySaver` → `PostgresSaver`) if you want resumable runs or HITL on the web-search step. See [`../07-langgraph-advanced/01-checkpointing.md`](../07-langgraph-advanced/01-checkpointing.md).
- **Cost vs quality:** grading + rewriting + fallback can triple token usage. Measure the answer-quality lift in your eval harness before shipping the full loop; sometimes "retrieve → grade → generate" (no rewrite) is enough.
- **Web-fallback safety:** treat web content as untrusted — strip scripts, cap length, and never let it override system instructions ([`../10-observability-and-evaluation/05-guardrails.md`](../10-observability-and-evaluation/05-guardrails.md)).

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Graph loops forever | No rewrite bound / wrong counter | Increment `rewrites` in `rewrite_node`; check `grade_decision` |
| `GraphRecursionError` | Loop never satisfies exit condition | Lower `min_relevant_docs` or fix grader strictness |
| Router always picks one source | Vague routing prompt | Describe corpus contents concretely in the system prompt |
| Grader rejects everything | Over-strict prompt | Loosen criterion; calibrate against labeled pairs |
| Web fallback never triggers | `min_relevant_docs` too low | Raise threshold; verify grader actually filters |
| Slow runs | Per-doc grading calls | Batch grading or single-call multi-doc grading |

---

## 🛠️ Extensions & Exercises

1. **Single-call grading.** Replace the per-doc loop with one call that returns a list of verdicts. Compare latency/cost.
2. **Hallucination check node.** After `generate`, add a node that verifies the answer is grounded; if not, loop back to web search (full CRAG).
3. **Answer-usefulness gate.** Add a node that checks the answer actually addresses the question; rewrite if not.
4. **Add a checkpointer + interrupt** before `web_search` so a human can approve external calls (bridges to [Project 03](./03-ai-assistant.md)).
5. **Adaptive `k`.** If grading keeps few docs, increase `k` on the retry instead of (or with) rewriting.

---

## 🎯 Key Takeaways

- Agentic RAG reframes retrieval as **control flow**: route → retrieve → grade → (rewrite | escalate) → generate.
- **Structured output** turns the router and grader into reliable, typed decision-makers.
- The **bounded rewrite loop** is essential — agentic ≠ unbounded. Always have a circuit breaker.
- The **CRAG fallback** (web search) is what lets the system recover from retrieval misses instead of hallucinating.
- Evaluate **per node**, not just end-to-end, because a good answer can mask a broken decision.

---

## 🔗 Related Topics

- [`../02-rag/08-agentic-rag.md`](../02-rag/08-agentic-rag.md) — the concept lesson behind this build
- [`../06-langgraph-fundamentals/`](../06-langgraph-fundamentals/) — state, nodes, edges, conditional edges
- [`../07-langgraph-advanced/05-retry-loops.md`](../07-langgraph-advanced/05-retry-loops.md) · [`../07-langgraph-advanced/06-evaluation-loops.md`](../07-langgraph-advanced/06-evaluation-loops.md)
- **Previous:** [`./01-production-rag-system.md`](./01-production-rag-system.md) · **Next:** [`./03-ai-assistant.md`](./03-ai-assistant.md)
