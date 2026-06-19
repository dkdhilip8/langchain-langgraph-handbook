# Workflow Orchestration

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Nodes](../06-langgraph-fundamentals/02-nodes.md), [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md)
> **You'll be able to:** orchestrate large workflows — sequential, parallel (map-reduce with `Send`), and composed subgraphs — and choose between the Graph API and the Functional API.

## 📌 What You'll Learn

- The orchestration **pattern gallery**: sequential, parallel fan-out/fan-in, conditional branching, map-reduce, subgraphs.
- **Parallelism** in LangGraph: static fan-out vs **dynamic fan-out with `Send`** (map-reduce).
- **Subgraphs / nested graphs** for composing and reusing complex flows.
- Conditional branching **at scale** with `Command` and routers.
- The **Functional API** (`@entrypoint` / `@task`) and when to prefer it over the Graph API.

---

## 🧠 Intuition First (Why This Exists)

A single chain is a straight pipe. Real workflows are *plumbing*: some steps run in sequence, some in parallel, some loop, some branch based on a decision, and some are themselves whole subsystems. **Orchestration** is how you arrange those steps so the work flows correctly, fast, and maintainably.

LangGraph's superpower here is that it executes in **super-steps** (the Pregel model): in each super-step, *every node that's ready runs together*. That means **parallelism is free** — if two nodes have no dependency, they run concurrently in the same super-step. You don't manage threads; you express the dependency graph and LangGraph schedules it.

```mermaid
flowchart LR
    subgraph SS1["super-step 1"]
        A["A"]
    end
    subgraph SS2["super-step 2 (parallel)"]
        B["B"]
        C["C"]
    end
    subgraph SS3["super-step 3 (fan-in)"]
        D["D — joins B,C"]
    end
    A --> B
    A --> C
    B --> D
    C --> D
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class A,B,C,D a
```

*Notice: B and C are in the same super-step → they execute in parallel. D waits for both (fan-in). You never wrote threading code.*

---

## 🏗️ Mental Model: The Pattern Gallery

```mermaid
flowchart TB
    subgraph SEQ["1 · Sequential"]
        s1["A"] --> s2["B"] --> s3["C"]
    end
    subgraph PAR["2 · Parallel fan-out / fan-in"]
        p0["split"] --> p1["X"]
        p0 --> p2["Y"]
        p1 --> pj["join"]
        p2 --> pj
    end
    subgraph BR["3 · Conditional branch"]
        b0["router"] -->|"a"| ba["path A"]
        b0 -->|"b"| bb["path B"]
    end
    subgraph MR["4 · Map-Reduce (Send)"]
        m0["map: emit N Sends"] --> m1["worker (×N)"]
        m1 --> m2["reduce"]
    end
    subgraph SG["5 · Subgraph composition"]
        g0["parent node"] --> g1["[[ subgraph ]]"]
        g1 --> g2["parent continues"]
    end
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class s1,s2,s3,p0,p1,p2,pj,b0,ba,bb,m0,m1,m2,g0,g1,g2 a
```

Pick the simplest pattern that expresses your data dependencies. Most real graphs combine several.

---

## ⚙️ How It Works

### 1. Sequential & static parallel

Sequential is just edges in a line. **Static parallel** (you know the branches at build time) is multiple edges out of one node:

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("fetch", fetch)
builder.add_node("summarize", summarize)
builder.add_node("sentiment", sentiment)
builder.add_node("merge", merge)

builder.add_edge(START, "fetch")
# fan-out: both run in the SAME super-step → in parallel
builder.add_edge("fetch", "summarize")
builder.add_edge("fetch", "sentiment")
# fan-in: merge waits for both before running
builder.add_edge("summarize", "merge")
builder.add_edge("sentiment", "merge")
builder.add_edge("merge", END)
```

> 🐛 **Parallel writes need a reducer.** If `summarize` and `sentiment` both write the *same* state key in the same super-step, LangGraph raises an `InvalidUpdateError` unless that key has a reducer (e.g. `operator.add` / `add_messages`) to merge concurrent updates. Write to different keys, or give the shared key a reducer.

### 2. Dynamic fan-out with `Send` (map-reduce)

When the number of parallel branches is **only known at runtime** (e.g. "summarize each of these N documents"), you can't pre-wire edges. Use `Send` from a conditional edge to dispatch one worker invocation per item, each with its **own** payload.

```mermaid
flowchart LR
    SP["map_node<br/>(decides N items)"]
    SP -->|"Send('worker', {doc: d1})"| W1["worker(d1)"]
    SP -->|"Send('worker', {doc: d2})"| W2["worker(d2)"]
    SP -->|"Send('worker', {doc: dN})"| WN["worker(dN)"]
    W1 --> RD["reduce_node<br/>(combine results)"]
    W2 --> RD
    WN --> RD
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class SP,W1,W2,WN,RD a
```

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

class State(TypedDict):
    docs: list[str]
    # reducer required: many workers append concurrently
    summaries: Annotated[list[str], operator.add]
    final: str

class WorkerState(TypedDict):   # the per-Send payload schema
    doc: str

def worker(state: WorkerState) -> dict:
    s = model.invoke(f"Summarize in one line:\n{state['doc']}").content
    return {"summaries": [s]}    # appended via operator.add

def reduce_node(state: State) -> dict:
    joined = "\n".join(state["summaries"])
    return {"final": model.invoke(f"Synthesize:\n{joined}").content}

def fan_out(state: State):
    # Return a list of Send objects → one parallel `worker` per doc.
    return [Send("worker", {"doc": d}) for d in state["docs"]]

builder = StateGraph(State)
builder.add_node("worker", worker)
builder.add_node("reduce", reduce_node)
builder.add_conditional_edges(START, fan_out, ["worker"])  # dynamic fan-out
builder.add_edge("worker", "reduce")
builder.add_edge("reduce", END)
graph = builder.compile()

graph.invoke({"docs": ["...", "...", "..."], "summaries": [], "final": ""})
```

*`Send(node, payload)` decouples the fan-out count from the graph structure — the canonical LangGraph map-reduce.*

### 3. Conditional branching at scale with `Command`

For large graphs, scattering routing logic across many `add_conditional_edges` gets hard to read. A node can instead return a **`Command`** that updates state *and* declares where to go next — co-locating the decision with the work.

```python
from typing import Literal
from langgraph.types import Command

def router(state: State) -> Command[Literal["billing", "tech", "human"]]:
    intent = classify(state["messages"][-1].content)
    return Command(
        update={"intent": intent},                 # mutate state
        goto={"billing": "billing", "tech": "tech"}.get(intent, "human"),  # and route
    )
```

`Command` is also how you route into a **subgraph** node or, with `Command(graph=Command.PARENT, ...)`, hop from a subgraph back to the parent.

### 4. Subgraphs & nested graphs

A compiled graph is itself a runnable — so it can be a **node** in a bigger graph. This is how you build large systems from reusable, independently testable pieces.

```mermaid
flowchart TB
    subgraph Parent["Parent graph"]
        P1["intake"] --> P2["[[ research_subgraph ]]"]
        P2 --> P3["[[ writing_subgraph ]]"]
        P3 --> P4["finalize"]
    end
    subgraph Research["research_subgraph"]
        R1["plan"] --> R2["search"] --> R3["compile notes"]
    end
    P2 -.expands to.-> Research
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class P1,P2,P3,P4,R1,R2,R3 a
```

Two ways to embed a subgraph:

```python
# (a) Shared state schema: add the COMPILED subgraph directly as a node.
parent.add_node("research", research_subgraph)   # keys flow through automatically

# (b) Different schema: wrap it, mapping parent state ↔ subgraph state.
def research_node(state: ParentState) -> dict:
    out = research_subgraph.invoke({"topic": state["topic"]})
    return {"notes": out["compiled_notes"]}
parent.add_node("research", research_node)
```

> 🐛 **Subgraph + checkpointer:** when a subgraph runs as part of a parent, pass the checkpointer at the **parent** compile; the subgraph inherits it (don't double-compile with its own persistent checkpointer unless you deliberately want isolated per-thread subgraph state — that can cause namespace conflicts). To inspect subgraph state: `parent.get_state(config, subgraphs=True)`.

### 5. Graph API vs Functional API

LangGraph offers two ways to author the same underlying Pregel engine:

| | **Graph API** (`StateGraph`) | **Functional API** (`@entrypoint` / `@task`) |
|---|---|---|
| You write | nodes + edges + state schema | ordinary Python control flow |
| Control flow | explicit edges / `Command` | `if`/`for`/`await` in the function |
| Best for | branching, parallelism, visualization, HITL at specific points | mostly-linear logic you'd rather write imperatively |
| State | shared `TypedDict` via reducers | function args/locals + checkpointed task results |
| Persistence | checkpointer on `compile` | checkpointer on `@entrypoint` |

```python
from langgraph.func import entrypoint, task
from langgraph.checkpoint.memory import MemorySaver

@task
def write_essay(topic: str) -> str:        # each task result is checkpointed
    return model.invoke(f"Write a paragraph on {topic}").content

@task
def score_essay(essay: str) -> int:
    return int(model.invoke(f"Score 1-10, number only:\n{essay}").content)

@entrypoint(checkpointer=MemorySaver())
def pipeline(topic: str) -> dict:
    essay = write_essay(topic).result()     # imperative — just call and .result()
    score = score_essay(essay).result()
    return {"essay": essay, "score": score}

pipeline.invoke("octopuses", {"configurable": {"thread_id": "1"}})
```

*The functional API gives you durability and resume (cached `@task` results survive a crash/replay) while writing normal code. The trade-off: an `@entrypoint` is **one node**, so it replays from the top on resume — `@task` order must stay deterministic (see [10 · Durable Execution](./10-durable-execution.md)). Reach for the Graph API when you need rich branching, parallel fan-in, visualization, or interrupts at specific points.*

---

## 🌍 Real-World Connection

A document-intelligence pipeline ingests a folder of contracts. A `map` step emits one `Send` per file, so 200 contracts are summarized concurrently across workers (map). A `reduce` step aggregates risk flags. The classification logic lives in a reusable **subgraph** that's unit-tested on its own and dropped into three different products. The mostly-linear "extract → validate → store" leg is written with the **functional API** because it's just sequential steps that need crash-safe resume. The branching, parallel, human-review-gated parts stay in the **Graph API** for clarity and interrupt support.

## ✅ Best Practices

- **Express dependencies, not threads.** Put independent work in the same super-step and let LangGraph parallelize.
- **Use `Send` for runtime-sized fan-out** (map-reduce); reserve static edges for known branches.
- **Give shared, concurrently-written keys a reducer** (`operator.add`, `add_messages`).
- **Compose with subgraphs** for reuse and testability; keep each subgraph cohesive.
- **Co-locate routing with work via `Command`** in large graphs to avoid edge spaghetti.
- **Choose the API per shape:** Graph API for branching/parallel/HITL; Functional API for imperative linear flows.

## ❌ Anti-Patterns

- ❌ Manually spawning threads/`asyncio` tasks inside a node to "parallelize" — fight the engine instead of using super-steps/`Send`.
- ❌ One mega-node doing fetch+summarize+score+store — kills resume granularity, observability, and parallelism.
- ❌ Concurrent writes to the same key with **no reducer** → `InvalidUpdateError`.
- ❌ Deeply nested subgraphs each with their own persistent checkpointer → namespace conflicts and confusing state.
- ❌ Forcing heavy branching into the functional API where `if/else` proliferation hides the control flow.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `InvalidUpdateError: ... can receive only one value` | Parallel nodes write the same key, no reducer | Add a reducer or write distinct keys |
| Fan-out runs only once | Returned plain edges instead of `Send` list | Use a conditional edge returning `[Send(...), ...]` |
| Subgraph state not visible | Inspecting parent only | `get_state(config, subgraphs=True)` |
| Functional API gives wrong result on resume | Non-deterministic / reordered `@task` calls | Wrap nondeterminism in `@task`; keep call order stable |
| Parallel branches not actually parallel | Accidental edge dependency forcing sequence | Check the edge graph; remove false dependencies |
| Subgraph loses memory | Compiled with its own checkpointer unexpectedly | Let it inherit the parent checkpointer |

## 🛠️ Exercise / Mini-Challenge

1. **Static parallel.** Build `fetch → (summarize ‖ sentiment) → merge`. Confirm the two run in one super-step (stream with `stream_mode="updates"` and watch them emit together).
2. **Map-reduce.** Implement the `Send`-based summarizer for a list of N docs. Vary N at runtime; confirm N workers run and `reduce` aggregates them.
3. **Subgraph.** Extract the summarize-many logic into a subgraph and embed it as a node in a larger `intake → [[summaries]] → report` graph.
4. **Functional vs Graph.** Re-implement the essay write→score pipeline both ways. Crash it after `write_essay` (raise once); confirm the functional version skips the cached essay on resume.

## 🎯 Key Takeaways

- LangGraph runs in **super-steps**; independent nodes in the same step are **parallel for free**.
- **`Send`** enables **dynamic, runtime-sized fan-out** (map-reduce); pair workers with a **reducer** on the shared output key.
- **Subgraphs** compose large systems from reusable, testable pieces; let them inherit the parent checkpointer.
- **`Command`** co-locates state update + routing, taming branching at scale.
- The **Functional API** (`@entrypoint`/`@task`) gives durable, imperative pipelines; the **Graph API** wins for branching, parallelism, visualization, and interrupts.

## 🔗 Related Topics

- ⬅️ [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) · [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md)
- 🔁 [05–08 · Loops](./05-retry-loops.md) — loops are orchestration with a back-edge + termination condition.
- 🛡️ [10 · Durable Execution](./10-durable-execution.md) — determinism rules for the functional API.
- 🤝 [08 · Multi-Agent Systems](../08-multi-agent-systems/) — agents as subgraphs; supervisor/swarm orchestration.

## 📚 Interview Notes / Further Reading

- **"How does LangGraph parallelize?"** Via super-steps — all ready nodes run together; concurrent writes to one key require a reducer.
- **"What is `Send` for?"** Dynamic fan-out / map-reduce — emit one worker invocation per runtime item with its own payload.
- **"Graph API vs Functional API?"** Explicit nodes/edges (branching, parallel, HITL, visual) vs imperative `@entrypoint`/`@task` (linear, durable, code-first).
- Docs: [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api), [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs).
