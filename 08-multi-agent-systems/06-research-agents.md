# Research Agents

> **Level:** 🔴 Advanced
> **Section:** 08-multi-agent-systems · **Prerequisites:** [02 · Supervisor Patterns](./02-supervisor-patterns.md), [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md), [05 · Planning](../05-reasoning-patterns/02-planning.md), [05 · Reflection](../05-reasoning-patterns/03-reflection.md), [02 · Agentic RAG](../02-rag/08-agentic-rag.md)
> **You'll be able to:** design a multi-agent research system — a lead that plans sub-questions, parallel researchers that search/read/synthesize, a writer that produces a cited report, and a reflection loop that closes gaps.

## 📌 What You'll Learn

- Why deep research is the **canonical** supervisor + parallel-fan-out + reflection use case.
- The four-role architecture: **lead/planner**, **researcher workers**, **writer**, **reflector**.
- How to **decompose** a question into sub-questions and **fan out** researchers in parallel.
- How researchers do **search → read → synthesize** with clean, isolated context.
- How a **writer** composes a *cited* report and a **reflection loop** finds and fills gaps.

> 🧩 **This is a design + partial-implementation lesson.** We build the skeleton and the load-bearing pieces here so you understand the architecture. The full, runnable, production build lives in **[Projects · 04 — Research Agent](../12-projects/04-research-agent.md)**.

---

## 🧠 Intuition First (Why This Exists)

Ask a single agent "Write me a well-sourced report on the state of solid-state batteries." It will do one search, skim a couple of results, and produce a confident, shallow, half-cited summary. The failure is structural, not a prompt problem: **a single agent has one context window and one attention budget**, so it can't go deep on six different angles without blending them into mush.

Human research teams don't work that way. A lead breaks the question into angles, assigns each to a researcher who goes *deep* on just that slice, and a writer stitches the findings into a coherent, cited document — then someone reviews it and says "you never addressed cost." That division of labor is *exactly* a supervisor topology with parallel workers and a reflection loop.

> 🧠 **Analogy.** Think of a newsroom: an editor (lead) assigns beats, reporters (researchers) each chase one beat independently and in parallel, a writer composes the story with attributions, and a fact-checker (reflector) sends it back if a claim is unsupported. Multi-agent research is a newsroom in code.

The three structural wins this buys you:

- **Depth via specialization** — each researcher has a clean window focused on one sub-question.
- **Speed via parallelism** — N sub-questions researched concurrently, not sequentially.
- **Quality via reflection** — an explicit gap-check loop that a single pass can't give you.

---

## 🏗️ Mental Model: The Research Architecture

```mermaid
flowchart TD
    U["👤 User question"] --> LEAD["🧭 Lead / Planner<br/>decompose into sub-questions"]
    LEAD -->|"Send: one per sub-question"| R1["🔎 Researcher 1"]
    LEAD -->|"Send"| R2["🔎 Researcher 2"]
    LEAD -->|"Send"| R3["🔎 Researcher 3"]

    R1 -->|"append findings"| AGG[("findings<br/>reducer = add")]
    R2 -->|"append findings"| AGG
    R3 -->|"append findings"| AGG

    AGG --> WRITER["✍️ Writer<br/>compose cited report"]
    WRITER --> REFLECT{"🪞 Reflector<br/>gaps? unsupported claims?"}
    REFLECT -->|"gaps found"| LEAD
    REFLECT -->|"complete & supported"| OUT["📄 Final cited report"]

    classDef lead fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    classDef state fill:#e0e7ff,stroke:#4338ca,color:#000
    classDef out fill:#dbeafe,stroke:#1d4ed8,color:#000
    class LEAD lead
    class R1,R2,R3,WRITER worker
    class AGG state
    class OUT,REFLECT out
```
*Notice the shape: it's a **supervisor (the lead)** + **parallel fan-out (researchers via `Send`)** + a **reflection loop** back to the lead. Every pattern from [02](./02-supervisor-patterns.md) and [05](./05-multi-agent-coordination.md) shows up here. The loop back to the lead is what turns one shallow pass into iterative depth.*

### The four roles

| Role | Job | Tools / output |
|---|---|---|
| **Lead / Planner** | Decompose the question into independent sub-questions; later, decide if more research is needed | structured-output plan |
| **Researcher** (×N) | Go deep on **one** sub-question: search, read, synthesize | web/RAG search, fetch/read; returns a *finding* |
| **Writer** | Compose all findings into a coherent, **cited** report | the findings list → markdown report |
| **Reflector** | Critique the draft: missing angles, unsupported claims, weak sources | structured critique → loop or finish |

---

## ⚙️ How It Works: Plan → Parallel Research → Synthesize → Reflect

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant L as Lead
    participant R as Researchers (parallel)
    participant W as Writer
    participant F as Reflector
    U->>L: "Report on solid-state batteries"
    L->>L: decompose → [chemistry, cost, players, timeline]
    par fan-out (Send)
        L->>R: sub-q: chemistry
    and
        L->>R: sub-q: cost
    and
        L->>R: sub-q: players & timeline
    end
    R-->>W: findings[] (search + read + synthesize each)
    W->>W: compose cited draft
    W->>F: draft + findings
    F->>F: gaps? unsupported claims?
    alt gaps found
        F-->>L: "missing: safety/manufacturing risks"
        L->>R: research the gap
    else complete
        F-->>U: final cited report
    end
```
*Notice: the `par` block is the parallel superstep — all researchers run concurrently and the writer only starts once every finding is in. The reflector's `alt` is the quality gate that can send the whole loop around again.*

### The lifecycle as a state machine

```mermaid
stateDiagram-v2
    [*] --> Planning
    Planning --> Researching: sub-questions dispatched
    Researching --> Writing: all findings collected
    Writing --> Reflecting: draft produced
    Reflecting --> Planning: gaps found (iteration < MAX)
    Reflecting --> Done: complete & supported
    Reflecting --> Done: iteration == MAX (best-effort)
    Done --> [*]
```
*Notice the two exits from `Reflecting`: quality-satisfied, or the iteration ceiling. As [05 · Coordination](./05-multi-agent-coordination.md) insists, the loop must have a hard brake — never trust the reflector to always say "good enough."*

---

## 💻 Code: The Research System Skeleton

### State

```python
from typing import Annotated, TypedDict
from operator import add
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ResearchState(TypedDict):
    question: str                                   # the user's original question
    sub_questions: list[str]                        # the lead's plan
    findings: Annotated[list[dict], add]            # researchers append here (parallel!)
    report: str                                     # the writer's draft / final
    gaps: list[str]                                 # the reflector's findings
    iterations: int                                 # loop guard — termination
    messages: Annotated[list[AnyMessage], add_messages]
```

The single most important line is `findings: Annotated[list[dict], add]` — without that reducer, parallel researchers would silently overwrite each other ([why](./05-multi-agent-coordination.md#-parallel-agents--reducers)).

### 1. The Lead / Planner (structured output)

```python
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


class ResearchPlan(BaseModel):
    """A decomposition of the user's question into independent sub-questions."""
    sub_questions: list[str] = Field(
        description="3-6 independent angles that together answer the question."
    )


def lead(state: ResearchState) -> dict:
    """Decompose the question (or re-plan around gaps from reflection)."""
    planner = llm.with_structured_output(ResearchPlan)
    focus = state.get("gaps") or [state["question"]]
    plan = planner.invoke(
        f"Original question: {state['question']}\n"
        f"Decompose this into independent, parallel-researchable sub-questions. "
        f"Focus especially on: {focus}"
    )
    return {
        "sub_questions": plan.sub_questions,
        "iterations": state.get("iterations", 0) + 1,
    }
```

### 2. Fan out researchers in parallel

```python
from langgraph.types import Send


def dispatch_researchers(state: ResearchState):
    """One researcher per sub-question, all run concurrently."""
    return [
        Send("researcher", {"sub_question": q})
        for q in state["sub_questions"]
    ]
```

### 3. The Researcher worker (search → read → synthesize, isolated)

```python
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def web_search(query: str) -> list[dict]:
    """Search the web. Returns [{title, url, snippet}, ...]."""
    ...  # wire to Tavily / Brave / your retriever (see 02-rag/05-retrievers.md)


@tool
def read_url(url: str) -> str:
    """Fetch and extract the main text of a page."""
    ...


# Each researcher is itself a ReAct agent with a CLEAN, scoped context.
researcher_agent = create_react_agent(
    model=llm,
    tools=[web_search, read_url],
    prompt=(
        "You are a focused researcher. Investigate ONLY your assigned sub-question. "
        "Search, read the most relevant sources, and synthesize a concise, "
        "evidence-backed answer. Always record the source URLs you used."
    ),
)


def researcher(state: dict) -> dict:
    """Run the researcher on one sub-question; return a single curated finding."""
    sub_q = state["sub_question"]
    result = researcher_agent.invoke(
        {"messages": [("user", f"Research this sub-question: {sub_q}")]}
    )
    answer = result["messages"][-1].content
    # Return ONLY the curated finding — NOT the agent's full transcript (anti-bleed).
    return {"findings": [{
        "status": "ok",
        "sub_question": sub_q,
        "answer": answer,
        "sources": _extract_sources(result),  # parse tool calls for URLs
    }]}
```

> 🧹 Note the discipline from [05 · Coordination](./05-multi-agent-coordination.md): the researcher returns a *finding*, not its whole ReAct transcript. Its reasoning stays private; only the artifact flows into shared state.

### 4. The Writer (cited synthesis)

```python
def writer(state: ResearchState) -> dict:
    """Compose all findings into a coherent, cited markdown report."""
    findings = [f for f in state["findings"] if f.get("status") == "ok"]
    sources_block = "\n".join(
        f"- {f['sub_question']}: {f['sources']}" for f in findings
    )
    report = llm.invoke(
        f"Question: {state['question']}\n\n"
        f"Write a well-structured report that answers it using ONLY these findings. "
        f"Cite sources inline as [n] and include a Sources section. "
        f"Do not invent facts not present in the findings.\n\n"
        f"Findings:\n{findings}\n\nSources:\n{sources_block}"
    ).content
    return {"report": report}
```

### 5. The Reflector (gap-check → loop or finish)

```python
class Reflection(BaseModel):
    is_complete: bool = Field(description="True if the report fully answers the question with support.")
    gaps: list[str] = Field(default_factory=list, description="Missing angles or unsupported claims.")


def reflect(state: ResearchState) -> dict:
    critic = llm.with_structured_output(Reflection)
    r = critic.invoke(
        f"Question: {state['question']}\n\nDraft report:\n{state['report']}\n\n"
        f"Critique it: are any important angles missing? Any claim unsupported by sources?"
    )
    return {"gaps": [] if r.is_complete else r.gaps}


MAX_ITERS = 3

def route_after_reflect(state: ResearchState) -> str:
    if not state["gaps"] or state["iterations"] >= MAX_ITERS:
        return "finish"          # quality met OR hard ceiling reached
    return "research_more"       # loop back to the lead with gaps
```

### Wiring the graph

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(ResearchState)
builder.add_node("lead", lead)
builder.add_node("researcher", researcher)
builder.add_node("writer", writer)
builder.add_node("reflect", reflect)

builder.add_edge(START, "lead")
builder.add_conditional_edges("lead", dispatch_researchers, ["researcher"])  # parallel Send
builder.add_edge("researcher", "writer")    # writer waits for ALL researchers
builder.add_edge("writer", "reflect")
builder.add_conditional_edges(
    "reflect", route_after_reflect, {"research_more": "lead", "finish": END}
)

research_graph = builder.compile()
# result = research_graph.invoke({"question": "State of solid-state batteries?", "iterations": 0})
```

This is the full architectural skeleton. The [project build](../12-projects/04-research-agent.md) adds real search/read tools, source dedup and ranking, citation verification, streaming progress to the user, and checkpointing for long runs.

---

## 🌍 Real-World Connection

This architecture is exactly what powers commercial "deep research" features (multi-step research assistants that produce cited reports). They decompose a prompt into research threads, run them concurrently against web + internal sources, synthesize a structured document with citations, and run a self-critique pass before returning. The same skeleton, scoped to a private corpus, becomes an **enterprise research copilot** (see [Projects · 07](../12-projects/07-enterprise-copilot.md)) — swap `web_search` for a retriever over your document store ([Agentic RAG](../02-rag/08-agentic-rag.md)).

---

## ✅ Best Practices

- **Decompose into *independent* sub-questions** so researchers can truly run in parallel without stepping on each other.
- **Give each researcher a clean window** — one sub-question, its own tools, no shared transcript.
- **Return findings, not transcripts.** Keep researcher reasoning private; merge only curated artifacts.
- **Force citations and ground the writer** in the findings only — "do not invent facts not in the findings."
- **Cap iterations.** Reflection loops need a hard ceiling and a best-effort exit.
- **Track sources end-to-end** so the final report's citations are verifiable.

## ❌ Anti-Patterns

- **Sequential researchers.** Looping sub-questions one at a time throws away the biggest win (parallelism).
- **Dumping every transcript into the writer.** Guarantees context bleed and a bloated, contradictory draft.
- **Unbounded reflection.** "Keep researching until perfect" never terminates.
- **Citation theater.** Asking for `[1]` markers without tracking which finding/source they map to → fabricated citations.
- **One mega-prompt.** Trying to do plan+research+write+reflect in a single agent call — the exact failure this design fixes.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Some researchers' findings missing from report | `findings` lacks an `add` reducer | `Annotated[list[dict], add]` |
| Writer invents facts / wrong citations | Writer not grounded; sources not tracked | Constrain to findings only; pass explicit source mapping |
| Report repeats the same angle 3× | Sub-questions overlap | Make the lead enforce *independent* sub-questions |
| Run loops forever refining | No iteration ceiling on reflection | Add `MAX_ITERS` + best-effort exit |
| One failed search aborts everything | Researcher throws instead of recording failure | Wrap to return `{status: "failed", ...}` ([coordination](./05-multi-agent-coordination.md#-error-handling--partial-failure)) |
| Huge token bill | Full transcripts forwarded; too many parallel researchers | Return curated findings; cap fan-out width |

## 🛠️ Exercise / Mini-Challenge

1. **Build the skeleton.** Wire the graph above with *stub* `web_search`/`read_url` (return canned dicts). Confirm 3 sub-questions fan out, all findings land, and a report is produced.
2. **Add the reflection loop.** Make the reflector force one gap on the first pass; confirm the system loops back to the lead, researches the gap, and then finishes (and that `MAX_ITERS` stops it regardless).
3. **Stretch:** swap the web tools for a retriever over a small local corpus ([Retrievers](../02-rag/05-retrievers.md)) to turn this into a private-document research agent.

## 🎯 Key Takeaways

- Deep research is the textbook **supervisor + parallel fan-out + reflection** system.
- Four roles: **lead** (plan), **researchers** (parallel deep-dives), **writer** (cited synthesis), **reflector** (gap-check loop).
- Parallelism (`Send` + reducer) buys speed; clean per-researcher context buys depth; reflection buys quality.
- Discipline from [coordination](./05-multi-agent-coordination.md) — curated findings, failure-as-data, iteration ceilings — is what makes it production-grade.
- Full runnable build: **[Projects · 04 — Research Agent](../12-projects/04-research-agent.md)**.

## 🔗 Related Topics

- [02 · Supervisor Patterns](./02-supervisor-patterns.md) — the lead is a supervisor.
- [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md) — reducers, parallel fan-out, termination.
- [05 · Planning](../05-reasoning-patterns/02-planning.md) · [05 · Reflection](../05-reasoning-patterns/03-reflection.md) — the lead and reflector loops.
- [02 · Agentic RAG](../02-rag/08-agentic-rag.md) · [02 · Retrievers](../02-rag/05-retrievers.md) — researcher tools for private corpora.
- [07 · Coding Agents](./07-coding-agents.md) — the sibling design (its loop is grounded by tests, not citations).
- **Full build:** [Projects · 04 — Research Agent](../12-projects/04-research-agent.md).

## 📚 Interview Notes / Further Reading

- **"How would you build a research agent that produces cited reports?"** Supervisor (lead) decomposes into sub-questions → parallel researcher workers (search/read/synthesize, isolated context) → writer grounded in findings with citations → reflection loop for gaps, bounded by an iteration ceiling.
- **"Why multi-agent instead of one agent with a search tool?"** A single context window can't go deep on multiple angles without blending them; parallel specialists give depth + speed; explicit reflection gives quality a single pass can't.
- **"How do you stop it hallucinating citations?"** Track sources per finding end-to-end; ground the writer strictly in findings; verify citations against the source list before returning.
- Docs: [LangGraph multi-agent](https://langchain-ai.github.io/langgraph/concepts/multi_agent/), [`Send` / map-reduce](https://langchain-ai.github.io/langgraph/how-tos/map-reduce/).
