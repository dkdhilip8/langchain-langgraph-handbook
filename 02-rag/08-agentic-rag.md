# Agentic RAG — When the Agent Decides Whether, What, and When to Retrieve

> **Level:** 🔴 Advanced
> **Section:** 02-rag · **Prerequisites:** [RAG Fundamentals](./06-rag-fundamentals.md), [Advanced RAG](./07-advanced-rag.md), [Retrievers](./05-retrievers.md). Helpful: [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [State Graphs](../06-langgraph-fundamentals/01-state-graphs.md), [ReAct Agents](../03-tools-and-agents/06-react-agents.md)
> **You'll be able to:** turn retrieval from a fixed pipeline step into a **decision an agent makes** — routing queries, grading retrieved documents, rewriting failed queries, falling back to web search, and looping until the answer is good — implemented as a LangGraph `StateGraph` with a grading node and conditional edges.

## 📌 What You'll Learn

- Why **static** RAG hits a ceiling, and how **agentic** RAG breaks through it by making retrieval a decision
- **Query routing**: send a question to the vectorstore, the web, or straight to the model
- **Iterative / multi-hop** retrieval: gather, reason, retrieve again
- **Self-RAG** and **Corrective RAG (CRAG)**: grade documents, rewrite queries, fall back to the web
- **Tool-based retrieval**: retrievers as tools an LLM calls on demand
- A complete, runnable **LangGraph CRAG** implementation with a grading node and conditional edges
- The **latency/cost trade-offs** of agentic vs. static RAG, and when each is right

---

## 🧠 Intuition First (Why This Exists)

Naive and advanced RAG share a hidden assumption: **always retrieve, exactly once, then answer.** Every question takes the same path, no matter what. That assumption breaks constantly:

- A user says **"thanks, that's helpful!"** — static RAG dutifully embeds it, retrieves four irrelevant chunks, and stuffs them in the prompt. It should have retrieved *nothing*.
- A user asks about **today's stock price** — your vectorstore (last indexed Tuesday) can't possibly answer. It should have hit the **web**, not the index.
- The first retrieval comes back **off-topic** — static RAG shrugs and answers from junk. It should **rewrite the query and try again**.
- A question needs **two facts looked up in sequence** (find X, then use X to find Y) — one retrieval can't do it. It should **retrieve, reason, retrieve again**.

> 🧠 **The librarian analogy.** Static RAG is a vending machine: insert question, receive chunks, every time. Agentic RAG is a **research librarian**. You ask a question; she decides — *Do I even need to look this up? Which shelf — our archive or the open web? These results are off-topic, let me rephrase and search again. I have half the answer; let me chase the other half.* The librarian has **judgment and a loop.** That's the whole difference.

Agentic RAG gives the system three powers static RAG lacks: **(1) the choice of whether/where to retrieve, (2) the ability to judge its own retrieved evidence, and (3) a loop to try again when the evidence is bad.** You buy this with latency and cost — every decision is (often) an LLM call. The art is spending that budget only where it pays off.

---

## 🏗️ Mental Model — Static Pipeline vs. Agentic Loop

```mermaid
flowchart TB
    subgraph STATIC["Static RAG — a fixed line"]
        direction LR
        S1["Query"] --> S2["Retrieve"] --> S3["Generate"] --> S4["Answer"]
    end

    subgraph AGENTIC["Agentic RAG — a graph with decisions & loops"]
        direction TB
        A1["Query"] --> ROUTE{"Route?"}
        ROUTE -->|"in-domain"| RET["Retrieve (vectorstore)"]
        ROUTE -->|"fresh/external"| WEB["Web search"]
        ROUTE -->|"chit-chat"| GEN["Generate directly"]
        RET --> GRADE{"Docs<br/>relevant?"}
        GRADE -->|"yes"| GEN
        GRADE -->|"no"| REWRITE["Rewrite query"]
        REWRITE --> RET
        REWRITE -.->|"give up → fallback"| WEB
        WEB --> GEN
        GEN --> CHECK{"Answer<br/>grounded?"}
        CHECK -->|"yes"| DONE["Answer"]
        CHECK -->|"no"| REWRITE
    end

    classDef decision fill:#fff3cd,stroke:#f57f17,color:#000
    classDef llm fill:#f3e5f5,stroke:#7b1fa2,color:#000
    class ROUTE,GRADE,CHECK decision
    class GEN,REWRITE llm
```
*Notice the static version is a straight line — no diamonds, no loops. The agentic version is a **graph**: diamonds are decisions (LLM judgment), and arrows loop back (retry). This is exactly the shape LangGraph exists to model.*

This is why agentic RAG is built on **graphs, not chains**. A chain ([LCEL](../01-langchain-core/06-chains-and-lcel.md)) is a directed line — perfect for static RAG. The moment you need **conditional branching** ("relevant? → generate, else → rewrite") and **cycles** ("rewrite → retrieve again"), you need a state machine. That's LangGraph's `StateGraph` with **conditional edges** ([04-conditional-edges](../06-langgraph-fundamentals/04-conditional-edges.md)).

There are two common ways to build it:

1. **Tool-based agent** — give an LLM a `retriever_tool` (and maybe a `web_search` tool) and let a ReAct-style loop decide when to call them. Quick to build; the prebuilt `create_react_agent` does it in a few lines.
2. **Explicit control-flow graph** — you author the nodes (retrieve, grade, rewrite, generate) and edges yourself. More code, but you control exactly where the LLM gets to make a decision and where it doesn't. **CRAG and Self-RAG are built this way.**

We'll cover both.

---

## ⚙️ Pattern 1 — Query Routing

The first decision: **does this query even need retrieval, and from where?** Routing is a classification step — usually a single structured LLM call — that picks the path.

```mermaid
flowchart TD
    Q["Incoming query"] --> R["Router<br/>(structured LLM classification)"]
    R -->|"covered by our docs"| VS[("Vectorstore retrieval")]
    R -->|"recent / outside corpus"| WEB["Web search tool"]
    R -->|"greeting / chit-chat / opinion"| DIRECT["Answer directly<br/>(no retrieval)"]

    VS --> ANS["Generate"]
    WEB --> ANS
    DIRECT --> ANS

    classDef route fill:#fff3cd,stroke:#f57f17,color:#000
    class R route
```
*Notice routing happens **before** any retrieval. A good router saves a pointless embedding+search round-trip on "hello," and saves a doomed vectorstore lookup on "what happened in the news today."*

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class RouteQuery(BaseModel):
    """Route a user query to the most appropriate source."""
    destination: Literal["vectorstore", "web_search", "direct"] = Field(
        description=(
            "vectorstore: question about our indexed docs; "
            "web_search: recent events or topics outside our corpus; "
            "direct: greetings, chit-chat, or questions needing no lookup."
        )
    )

llm = ChatOpenAI(model="gpt-4o", temperature=0)
router = llm.with_structured_output(RouteQuery)

route = router.invoke("What were the Q3 2026 earnings of Acme Corp?")
print(route.destination)   # -> "web_search"  (recent + likely outside our index)
```

> ✅ Make the router a **structured output** (an enum), not free text — you get a reliable, switchable value with no parsing. See [01-langchain-core/05-structured-outputs.md](../01-langchain-core/05-structured-outputs.md).

---

## ⚙️ Pattern 2 — Self-RAG and Corrective RAG (CRAG)

These two patterns add **self-assessment**: the system judges its own retrieved evidence (and its own answer) and corrects course. They're the heart of agentic RAG.

### Corrective RAG (CRAG)

CRAG inserts a **grading node** after retrieval. Each retrieved document is graded for relevance. If enough are relevant → generate. If not → the query is **rewritten** and/or the system **falls back to web search** to find better evidence. The loop repeats until the evidence is good (or a retry cap is hit).

```mermaid
stateDiagram-v2
    [*] --> Retrieve
    Retrieve --> GradeDocs : got documents
    GradeDocs --> Generate : relevant docs found
    GradeDocs --> Decide : NO relevant docs
    Decide --> RewriteQuery : retries left
    Decide --> WebSearch : retries exhausted (fallback)
    RewriteQuery --> Retrieve : try again
    WebSearch --> Generate : external evidence
    Generate --> [*] : grounded answer

    note right of GradeDocs
        LLM grades each doc:
        relevant? yes / no
    end note
    note right of Decide
        the corrective decision
    end note
```
*Notice the **corrective loop**: bad evidence doesn't produce a bad answer — it triggers a rewrite-and-retry, with web search as the safety net. This is what "self-correcting" means concretely.*

### Self-RAG

Self-RAG goes further, adding judgment at **multiple points** via "reflection" decisions:

- **Retrieve?** — decide whether retrieval is even needed for this token/query.
- **Relevant?** — grade each retrieved passage (same as CRAG).
- **Supported?** — after generating, check the answer is *grounded* in the retrieved docs (faithfulness, self-checked).
- **Useful?** — check the answer actually addresses the question.

```mermaid
flowchart TD
    Q["Query"] --> D1{"Retrieve<br/>needed?"}
    D1 -->|"no"| GENNR["Generate directly"]
    D1 -->|"yes"| RET["Retrieve"]
    RET --> D2{"Each doc<br/>relevant?"}
    D2 -->|"none"| RW["Rewrite query"]
    RW --> RET
    D2 -->|"some"| GEN["Generate"]
    GEN --> D3{"Answer<br/>grounded in docs?"}
    D3 -->|"no (hallucinated)"| GEN
    D3 -->|"yes"| D4{"Answer<br/>useful?"}
    D4 -->|"no"| RW
    D4 -->|"yes"| DONE["Final answer"]
    GENNR --> DONE

    classDef reflect fill:#fff3cd,stroke:#f57f17,color:#000
    class D1,D2,D3,D4 reflect
```
*Notice four reflection gates (yellow). The "grounded?" check (D3) is a self-administered faithfulness test: if the answer isn't supported by the docs, regenerate rather than ship a hallucination. CRAG is essentially Self-RAG with the relevance gate only — a pragmatic subset.*

> 🧠 **CRAG vs. Self-RAG in one line:** CRAG corrects **retrieval** (bad docs → rewrite/web). Self-RAG also corrects **generation** (ungrounded answer → regenerate). More gates = more robustness = more LLM calls = more latency/cost. Start with CRAG; add Self-RAG's grounding/usefulness checks where hallucination is costly.

---

## 💻 Building Agentic RAG in LangGraph — The CRAG Implementation

Here is a complete, runnable Corrective RAG graph. This is the canonical agentic-RAG implementation: explicit nodes for retrieve/grade/rewrite/generate, structured grading, and **conditional edges** that route based on the grade.

### Step 1 — Define the graph state

State is the shared scratchpad every node reads and writes. It threads through the whole graph.

```python
from typing import TypedDict, Annotated
import operator
from langchain_core.documents import Document

class RAGState(TypedDict):
    """Shared state for the corrective RAG graph."""
    question: str                       # current (possibly rewritten) query
    original_question: str              # the user's original wording
    documents: list[Document]           # retrieved + graded docs
    generation: str                     # the final answer
    retries: int                        # rewrite attempts so far
    route: str                          # "vectorstore" | "web_search" | "direct"
```

> 🧠 State is a `TypedDict` ([05-state-management-and-reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md)). Each node returns a partial dict that gets merged in. We track `retries` so the loop can't run forever — a non-negotiable safety valve for any cyclic graph.

### Step 2 — Structured graders

Both the relevance grade and the (optional) hallucination grade are **structured outputs** — binary yes/no the graph can branch on reliably.

```python
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

class GradeDocuments(BaseModel):
    """Binary relevance score for a retrieved document."""
    relevant: bool = Field(description="True if the document is relevant to the question.")

grade_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are grading whether a retrieved document is relevant to a user question. "
     "If it contains keywords or meaning related to the question, grade it relevant. "
     "Be lenient — the goal is to filter out clearly off-topic results, not to be strict."),
    ("human", "Document:\n{document}\n\nQuestion: {question}"),
])
doc_grader = grade_prompt | llm.with_structured_output(GradeDocuments)
```

### Step 3 — The nodes

Each node is a plain function: `state -> partial state update`.

```python
from langchain_community.tools.tavily_search import TavilySearchResults

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
web_search_tool = TavilySearchResults(k=3)   # falls back to the live web

def retrieve(state: RAGState) -> dict:
    """Pull candidate docs from the vectorstore for the current question."""
    docs = retriever.invoke(state["question"])
    return {"documents": docs}

def grade_documents(state: RAGState) -> dict:
    """Keep only relevant docs. The grading node — the heart of CRAG."""
    kept = []
    for doc in state["documents"]:
        score = doc_grader.invoke(
            {"document": doc.page_content, "question": state["question"]}
        )
        if score.relevant:
            kept.append(doc)
    return {"documents": kept}

def rewrite_query(state: RAGState) -> dict:
    """Reformulate the question to retrieve better next time."""
    rewrite_prompt = ChatPromptTemplate.from_template(
        "The previous search returned no relevant results. Rewrite the question "
        "to be clearer and more search-friendly, preserving intent.\n\n"
        "Original: {original}\nCurrent: {current}\nRewritten:"
    )
    new_q = (rewrite_prompt | llm | StrOutputParser()).invoke(
        {"original": state["original_question"], "current": state["question"]}
    )
    return {"question": new_q, "retries": state["retries"] + 1}

def web_search(state: RAGState) -> dict:
    """Fallback: search the live web and use those results as documents."""
    results = web_search_tool.invoke({"query": state["question"]})
    web_docs = [Document(page_content=r["content"],
                         metadata={"source": r.get("url", "web")})
                for r in results]
    # Append to whatever (possibly empty) doc set we have.
    return {"documents": state["documents"] + web_docs}

def generate(state: RAGState) -> dict:
    """Generate the grounded answer from the (now-vetted) documents."""
    from langchain_core.output_parsers import StrOutputParser
    context = "\n\n".join(d.page_content for d in state["documents"])
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using ONLY the context. If it's insufficient, say so.\n\n"
                   "Context:\n{context}"),
        ("human", "{question}"),
    ])
    answer = (answer_prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": state["original_question"]}
    )
    return {"generation": answer}
```

### Step 4 — The conditional edge (the decision)

This is where the graph *branches*. After grading, a router function inspects state and returns the name of the next node. This is a **conditional edge** ([04-conditional-edges](../06-langgraph-fundamentals/04-conditional-edges.md)).

```python
MAX_RETRIES = 2

def decide_after_grading(state: RAGState) -> str:
    """Corrective decision: enough relevant docs? else rewrite, else fall back to web."""
    if state["documents"]:                       # at least one relevant doc survived
        return "generate"
    if state["retries"] < MAX_RETRIES:           # try a better query
        return "rewrite_query"
    return "web_search"                          # give up on the index → web fallback
```

### Step 5 — Assemble and compile the graph

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(RAGState)

# Register nodes
builder.add_node("retrieve", retrieve)
builder.add_node("grade_documents", grade_documents)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("web_search", web_search)
builder.add_node("generate", generate)

# Wire edges
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade_documents")

# The conditional edge: grade -> {generate | rewrite_query | web_search}
builder.add_conditional_edges(
    "grade_documents",
    decide_after_grading,
    {"generate": "generate",
     "rewrite_query": "rewrite_query",
     "web_search": "web_search"},
)

builder.add_edge("rewrite_query", "retrieve")   # the loop: rewrite -> retrieve again
builder.add_edge("web_search", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

# Run it
result = graph.invoke({
    "question": "What is task decomposition?",
    "original_question": "What is task decomposition?",
    "documents": [],
    "generation": "",
    "retries": 0,
    "route": "vectorstore",
})
print(result["generation"])
```

The compiled graph's control flow:

```mermaid
stateDiagram-v2
    [*] --> retrieve
    retrieve --> grade_documents
    grade_documents --> generate : has relevant docs
    grade_documents --> rewrite_query : none & retries left
    grade_documents --> web_search : none & retries exhausted
    rewrite_query --> retrieve
    web_search --> generate
    generate --> [*]
```
*Notice the cycle `rewrite_query → retrieve → grade_documents` and the `retries` counter that bounds it. Without the counter, an unanswerable question could loop forever — the most common agentic-RAG bug.*

### Optional — add the routing entry point and Self-RAG grounding gate

To make this a fuller agentic system, prepend the **router** from Pattern 1 as the entry node (branching to `retrieve` / `web_search` / `generate`), and append a **grounding check** after `generate` (Self-RAG's "supported?" gate): a structured hallucination grader that loops back to `generate` or `rewrite_query` if the answer isn't supported by the docs. Same building blocks — more gates.

```python
class GradeGrounding(BaseModel):
    """Is the answer grounded in / supported by the retrieved documents?"""
    grounded: bool = Field(description="True if every claim is supported by the context.")

# Add as a conditional edge after `generate`:
#   grounded? yes -> END
#   grounded? no  -> regenerate (or rewrite_query if docs are weak)
```

---

## 💻 The Simpler Route — Retrieval as a Tool

If you don't need fine-grained control over *where* the LLM may decide, the prebuilt ReAct agent gives you tool-based agentic RAG in a handful of lines. The agent reasons, calls the retriever tool when it judges retrieval useful, and can call it **multiple times** for multi-hop questions — naturally handling iterative retrieval.

```python
from langchain.tools.retriever import create_retriever_tool
from langgraph.prebuilt import create_react_agent

# Wrap the retriever as a tool the agent can call on demand.
retriever_tool = create_retriever_tool(
    retriever,
    name="search_knowledge_base",
    description="Search the indexed documentation. Use for questions about our product/docs.",
)

# A web tool for things the index won't have.
tools = [retriever_tool, web_search_tool]

# Prebuilt ReAct agent: LLM decides whether/which/when to call tools, loops until done.
agent = create_react_agent(llm, tools)

result = agent.invoke({"messages": [("user", "What is task decomposition, and how is it used in recent agent papers?")]})
print(result["messages"][-1].content)
```

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as ReAct Agent (LLM)
    participant KB as retriever_tool
    participant Web as web_search

    User->>Agent: multi-part question
    Agent->>Agent: reason: need our docs first
    Agent->>KB: search_knowledge_base("task decomposition")
    KB-->>Agent: chunks
    Agent->>Agent: reason: also need recent papers
    Agent->>Web: web_search("recent agent decomposition papers")
    Web-->>Agent: results
    Agent->>Agent: reason: enough to answer
    Agent-->>User: synthesized, grounded answer
```
*Notice the agent decided to call **two different tools in sequence** — exactly the iterative/multi-hop behavior static RAG can't do. The LLM, not your code, chose the trajectory.*

**Tool-based vs. explicit graph — which to use?**

| | Tool-based (`create_react_agent`) | Explicit graph (`StateGraph`) |
|---|---|---|
| Control over decision points | Low — the LLM decides freely | High — you author each branch |
| Lines of code | Few | More |
| Predictability / determinism | Lower | Higher |
| Best for | Open-ended Q&A, multi-hop, "just make it work" | CRAG/Self-RAG, audited flows, strict guardrails |
| Debuggability | Trace the agent loop | Inspect named nodes/edges |

> 💡 Many teams start with the tool-based agent for speed, then graduate to an explicit graph once they need the corrective loop, grounding checks, or production guardrails. Both run on LangGraph.

---

## 🌍 Real-World Connection

A customer-support copilot routes incoming messages: account-specific questions → an internal docs vectorstore; "is the API down right now?" → a live status-page web search; "thanks!" → a direct reply (no retrieval). When the docs retrieval comes back thin, a **CRAG loop** rewrites the query once, and if that still fails, falls back to web search of public docs — so the user gets *an* answer instead of "I don't know." A final **grounding gate** (Self-RAG style) blocks any answer not supported by retrieved evidence, because in support, a confident wrong answer is worse than "let me escalate this." The cost: each message may incur 2–5 LLM calls instead of one. They accept it for high-value support traffic and route low-value FAQ traffic to cheap static RAG — a deliberate split by value.

---

## ⚖️ Latency & Cost Trade-offs

Agentic RAG's robustness isn't free. Every diamond in the graph is (usually) an LLM call, and loops multiply them.

```mermaid
flowchart LR
    subgraph S["Static RAG"]
        SC["1 LLM call<br/>(generate)<br/>+ 1 embed"]
    end
    subgraph A["Agentic RAG (worst case)"]
        AC["route + grade×k + rewrite<br/>+ regenerate + ground-check<br/>= many calls, looped"]
    end
    SC -->|"fast, cheap,<br/>predictable cost"| USE1["good for<br/>simple/high-volume Q&A"]
    AC -->|"slower, pricier,<br/>variable cost"| USE2["good for<br/>hard/high-value Q&A"]

    classDef cheap fill:#e8f5e9,stroke:#2e7d32,color:#000
    classDef pricey fill:#ffebee,stroke:#c62828,color:#000
    class SC cheap
    class AC pricey
```
*Notice the trade is **robustness for latency/cost and predictability**. Static RAG has fixed, low cost; agentic RAG's cost is variable and can spike on hard queries.*

How to spend the budget wisely:

- **Route first.** A cheap router that sends easy queries to static RAG (or a direct answer) keeps the expensive loop for queries that need it.
- **Use a smaller/faster model for graders.** Relevance grading is a simple classification — a cheap model (or a fast tier) is plenty; reserve the strong model for generation.
- **Cap the loops.** `MAX_RETRIES` bounds both cost and worst-case latency. Always set it.
- **Stream + show progress.** Agentic flows are slower; stream tokens and surface "searching…/checking sources…" so latency feels like work, not a hang.
- **Measure value per path.** Reserve agentic RAG for traffic where a better answer is worth the extra calls.

---

## ✅ Best Practices

- **Make retrieval a decision, not a reflex** — route to vectorstore / web / direct based on the query.
- **Grade retrieved documents** before generating; drop the irrelevant ones (CRAG's core move).
- **Always bound your loops** with a retry counter and a recursion limit — unbounded cycles are the #1 agentic-RAG failure.
- **Use structured outputs for every decision** (routing, grading) so branches are reliable, not parsed from prose.
- **Add a web-search fallback** so a thin index degrades to *an* answer instead of "I don't know."
- **Add a grounding gate** (Self-RAG) where hallucination is expensive.
- **Cheap model for graders, strong model for generation.**
- **Start with the tool-based agent**, graduate to an explicit graph when you need the corrective loop or guardrails.
- **Trace everything** ([LangSmith](../10-observability-and-evaluation/01-langsmith.md)) — agentic flows are non-linear and need observability to debug.

## ❌ Anti-Patterns

- ❌ **Agentic RAG for everything.** If your queries are simple and your corpus covers them, static RAG is faster, cheaper, and more predictable. Don't pay for judgment you don't need.
- ❌ **Loops with no cap.** A question your corpus can't answer will rewrite→retrieve→rewrite forever. Set `MAX_RETRIES` and LangGraph's `recursion_limit`.
- ❌ **Free-text decisions.** "Is this relevant? Answer yes or no" parsed from prose breaks the day the model says "Yes, because…". Use structured output.
- ❌ **One giant LLM call that "decides and answers."** Conflating routing, grading, and generation in one prompt is unreliable and un-debuggable. Separate the decisions into nodes.
- ❌ **Strong model for trivial grading.** Burning your most expensive model on yes/no relevance checks wrecks the cost profile.
- ❌ **No observability.** Shipping a looping graph without tracing means you can't see *why* it looped.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Graph runs forever / hits recursion limit | Unbounded rewrite→retrieve loop | Add `retries` cap + `decide_*` exit to web/END; set `recursion_limit` |
| Router sends everything to the vectorstore | Weak/under-specified router prompt or free-text output | Use structured enum output; sharpen destination descriptions |
| Grader keeps everything (or nothing) | Too strict/lenient grading prompt | Calibrate the prompt; "lenient filter of clearly-off-topic" works well |
| Costs/latency spiked vs. static RAG | Every node is the big model; loops unbounded | Cheap model for graders; cap retries; route easy queries to static RAG |
| Web fallback never triggers | Decision returns rewrite before exhausting retries, or no fallback branch | Check `decide_after_grading`: rewrite while retries left, then web |
| Answer still hallucinated | No grounding gate | Add Self-RAG "grounded?" check that regenerates on failure |
| State key missing at a node | Node read a field an earlier node didn't set | Initialize all keys at `invoke`; return partial updates from each node |
| Tool-based agent loops without answering | No stop condition / tool errors | Inspect the trace; ensure tools return clean results; cap steps |

---

## 🛠️ Exercise / Mini-Challenge

**Goal:** build a corrective RAG graph and *watch it self-correct*.

1. **Build CRAG.** Implement the `StateGraph` from this lesson over a small index. Confirm an in-domain question flows `retrieve → grade → generate`.
2. **Force a correction.** Ask a question your index *barely* covers (so grading drops most docs). Trace the run — does it `rewrite_query → retrieve` again? Does it fall back to `web_search` after `MAX_RETRIES`?
3. **Add a router.** Prepend the structured router. Verify "hello" routes to a direct answer (no retrieval) and "what's in the news today?" routes to web search.
4. **Add a grounding gate (Self-RAG).** After `generate`, add a hallucination grader that loops back if the answer isn't supported by the docs. Ask something the docs *don't* cover and confirm it doesn't fabricate.
5. **Compare cost.** Count LLM calls for an easy question (static-like path) vs. a hard one (full loop). That delta *is* the agentic tax — decide if it's worth it for your use case.

> **Solution sketch:** Steps 1–4 reuse the code in this lesson; the work is in the conditional edges and the retry cap. For step 5, add a callback or use LangSmith to count model invocations. You should see ~1 call on the easy path and 4–6 on the hard path — concrete evidence of the latency/cost trade-off, and the data you'd use to decide which traffic deserves the agentic treatment.

---

## 🎯 Key Takeaways

- **Static RAG always retrieves once; agentic RAG decides whether, where, and how often** — that judgment is the entire point.
- Agentic RAG is built on **graphs, not chains**: you need **conditional edges** (branching) and **cycles** (retry), which is exactly LangGraph's `StateGraph`.
- **Routing** picks the source (vectorstore / web / direct) *before* retrieving — saving pointless lookups.
- **CRAG** corrects *retrieval*: grade docs, rewrite the query, fall back to web. **Self-RAG** adds correction of *generation*: a grounding gate that regenerates ungrounded answers.
- A **grading node + conditional edge + retry counter** is the minimal corrective loop — and the retry counter is the mandatory safety valve.
- **Tool-based agents** (`create_react_agent`) are the fast path; **explicit `StateGraph`s** give you the control CRAG/Self-RAG and production guardrails require.
- You pay for judgment in **latency, cost, and predictability** — route cheaply, use small models for graders, cap loops, and reserve agentic RAG for high-value/hard queries.

---

## 🔗 Related Topics

- [06-rag-fundamentals](./06-rag-fundamentals.md) — the static pipeline agentic RAG extends
- [07-advanced-rag](./07-advanced-rag.md) — query transforms, hybrid, rerank: the *retrieval-quality* layer (orthogonal to, and combinable with, agentic control)
- [06-langgraph-fundamentals/01-state-graphs.md](../06-langgraph-fundamentals/01-state-graphs.md) · [04-conditional-edges.md](../06-langgraph-fundamentals/04-conditional-edges.md) · [05-state-management-and-reducers.md](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — the graph mechanics used here
- [03-tools-and-agents/06-react-agents.md](../03-tools-and-agents/06-react-agents.md) · [04-agents.md](../03-tools-and-agents/04-agents.md) — the tool-based agent path
- [05-reasoning-patterns/03-reflection.md](../05-reasoning-patterns/03-reflection.md) · [04-self-correction.md](../05-reasoning-patterns/04-self-correction.md) — the reflection/self-correction ideas Self-RAG applies to retrieval
- [10-observability-and-evaluation/01-langsmith.md](../10-observability-and-evaluation/01-langsmith.md) · [04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md) — tracing and evaluating non-linear flows
- [12-projects/02-agentic-rag-system.md](../12-projects/02-agentic-rag-system.md) — the end-to-end build

## 📚 Interview Notes / Further Reading

**Likely questions & crisp answers:**

- *"How is agentic RAG different from standard RAG?"* — Standard RAG always retrieves once then answers. Agentic RAG makes retrieval a *decision*: whether to retrieve, which source, whether the results are good, and whether to retry. It uses a graph with branching and loops, not a linear chain.
- *"Why LangGraph instead of LCEL for agentic RAG?"* — LCEL chains are acyclic, linear pipelines. Agentic RAG needs conditional branching (relevant → generate, else → rewrite) and cycles (rewrite → retrieve again). That's a state machine — LangGraph's `StateGraph` with conditional edges.
- *"What is CRAG?"* — Corrective RAG: grade retrieved docs for relevance; if they're poor, rewrite the query and/or fall back to web search before generating. It corrects bad *retrieval*.
- *"CRAG vs. Self-RAG?"* — CRAG corrects retrieval (relevance grading + fallback). Self-RAG adds reflection on generation too — a grounding/faithfulness gate that regenerates if the answer isn't supported, plus a usefulness check. CRAG is roughly the retrieval-only subset.
- *"How do you prevent infinite loops?"* — A retry counter in state plus an exit branch (to web search or END), and LangGraph's `recursion_limit`. Always bound cyclic graphs.
- *"What's the cost of agentic RAG?"* — Each decision is typically an LLM call, and loops multiply them, so latency and cost are higher and more variable than static RAG. Mitigate by routing easy queries to static RAG, using cheap models for graders, and capping loops.
- *"When would you NOT use agentic RAG?"* — When queries are simple and well-covered by the corpus. The extra calls buy robustness you don't need; static RAG is faster, cheaper, and more predictable.

**Docs:** [LangGraph agentic RAG tutorial](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/) · [LangGraph CRAG](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_crag/) · [LangGraph Self-RAG](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_self_rag/) · Self-RAG (Asai et al., 2023) and Corrective RAG (Yan et al., 2024) papers.
