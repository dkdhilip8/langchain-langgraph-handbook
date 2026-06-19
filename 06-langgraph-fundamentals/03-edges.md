# Edges

> **Level:** 🟡 Intermediate
> **Section:** 06-langgraph-fundamentals · **Prerequisites:** [State Graphs](./01-state-graphs.md), [Nodes](./02-nodes.md)
> **You'll be able to:** wire a graph's control flow with edges — connect `START`/`END`, build sequential and parallel paths, fan out to run nodes concurrently and fan back in, and explain how edges + state produce supersteps.

## 📌 What You'll Learn
- **Edges as control flow**: the wiring that decides *what runs next*.
- **`START` and `END`** — the virtual entry and exit of every graph.
- **Normal edges** (`add_edge`): "always go A → B."
- **Fan-out (parallel)** and **fan-in**: running independent nodes concurrently, then merging.
- **Sequential vs parallel** branches, and how to choose.
- How **edges + state together produce supersteps** — the link back to the execution model.

## 🧠 Intuition First (Why This Exists)

[Nodes](./02-nodes.md) are the *work*. **Edges are the wiring** — they decide the *order* and *shape* of the work. If nodes are the stations on an assembly line, edges are the conveyor belts connecting them: some belts run straight (do A, then B), some split a single item onto several belts at once (fan-out, parallel), and some merge several belts back into one (fan-in).

Here's the key realization: **in LangGraph, control flow is data, not code.** In ordinary Python you express "what happens next" with the *position* of statements and `if`/`while` blocks — control flow is implicit in the code's structure. In a graph, you express it *explicitly* as edges you `add` to a builder. That explicitness is what lets the runtime see the whole control-flow graph ahead of time and do clever things with it: run independent branches in parallel automatically, snapshot state at clean boundaries, draw the flow as a diagram, and (with conditional edges, [lesson 04](./04-conditional-edges.md)) loop and branch.

> 🧠 **Analogy — train tracks vs. trains.** Nodes are stations; edges are the **track layout**. A *normal edge* is a single track from one station to the next. A *fan-out* is a switch that sends trains down several parallel tracks at once. A *fan-in* is where those tracks rejoin at a single station. You lay the track once (build the graph); then any number of trains (runs) follow it. And because the track layout is fixed and visible, the dispatcher (the runtime) can schedule trains efficiently — sending several down parallel tracks simultaneously when they don't conflict.

This lesson covers the **static** edges — `START`, `END`, normal, and parallel. The **dynamic** edges that branch and loop on the state — the ones that turn a pipeline into an agent — get their own dedicated treatment in [conditional edges](./04-conditional-edges.md).

## 🏗️ Mental Model — The Kinds of Edges

```mermaid
flowchart TB
    subgraph KINDS["Edge types you'll wire"]
        direction TB

        subgraph T1["① Entry / Exit"]
            S((START)) --> n1["first node"]
            n2["last node"] --> E((END))
        end

        subgraph T2["② Normal edge — always A → B"]
            A["A"] --> B["B"]
        end

        subgraph T3["③ Fan-out — A triggers B, C, D in parallel"]
            FA["A"] --> FB["B"]
            FA --> FC["C"]
            FA --> FD["D"]
        end

        subgraph T4["④ Fan-in — B, C, D merge into E"]
            GB["B"] --> GE["E"]
            GC["C"] --> GE
            GD["D"] --> GE
        end
    end

    classDef term fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    class S,E term
    class n1,n2,A,B,FA,FB,FC,FD,GB,GC,GD,GE node
```

*Notice the four shapes you'll combine to build any (static) flow: **entry/exit** anchors the graph to `START`/`END`; a **normal edge** sequences two nodes; a **fan-out** runs several nodes concurrently from one source; a **fan-in** waits for several nodes and merges their results. Real graphs are just these shapes composed — e.g., `START → split → (A ∥ B ∥ C) → join → END`. The dynamic, state-dependent routing (branches and loops) is added on top via [conditional edges](./04-conditional-edges.md).*

> 🎯 **Edges decide *what runs next*; nodes decide *what the work is*; state decides *what data flows*.** Keeping these three responsibilities separate is the core design of LangGraph.

## ⚙️ How It Works

### `START` and `END`

Every graph has two **virtual nodes** — they aren't functions you write, they're markers:

- **`START`** — the entry point. An `add_edge(START, "first_node")` tells the graph where to begin when you call `invoke`. The graph's *input* is written into the state, then `START`'s successors run.
- **`END`** — the terminal. An `add_edge("last_node", END)` says "after this node, the run is finished." When all active paths reach `END`, the graph returns the final state.

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("work", work)
builder.add_edge(START, "work")   # where to begin
builder.add_edge("work", END)     # where to stop
```

> 🐛 A graph **must** have at least one edge from `START`, or compilation fails — the runtime wouldn't know where to begin. You usually also want a path to `END`; otherwise the graph either errors or (with a loop and no exit) runs until the recursion limit.

### Normal edges — `add_edge(a, b)`

A normal (a.k.a. "static" or "direct") edge means **unconditional flow**: when `a` finishes, `b` runs next. Always. No decision involved.

```python
builder.add_edge("classify", "retrieve")   # after classify, always retrieve
builder.add_edge("retrieve", "draft")       # after retrieve, always draft
```

This builds a **sequential pipeline**: `START → classify → retrieve → draft → END`. Each node runs in its own superstep, in order.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> classify
    classify --> retrieve
    retrieve --> draft
    draft --> [*]
    note right of retrieve
        Normal edges = a straight,
        sequential pipeline. One node
        per superstep, left to right.
    end note
```
*Notice: a chain of normal edges is essentially an [LCEL chain](../01-langchain-core/06-chains-and-lcel.md) expressed as a graph — useful when you'll later add a loop or a branch, but pure overkill if the flow stays linear forever.*

### Fan-out and fan-in (parallel branches)

Here's where graphs beat chains for *performance*. If you add **multiple edges out of one node**, all those targets run **in parallel** in the next superstep. That's a **fan-out**. When you then add edges from each of those into a single node, that node waits for *all* of them and runs once they've all completed — a **fan-in**.

```python
# FAN-OUT: after `split`, run three independent searches at once.
builder.add_edge("split", "search_web")
builder.add_edge("split", "search_docs")
builder.add_edge("split", "search_db")

# FAN-IN: `combine` runs only after ALL three searches finish.
builder.add_edge("search_web", "combine")
builder.add_edge("search_docs", "combine")
builder.add_edge("search_db", "combine")
```

```mermaid
flowchart TB
    START((START)) --> SP["split"]
    SP --> W["search_web"]
    SP --> D["search_docs"]
    SP --> B["search_db"]
    W --> C["combine"]
    D --> C
    B --> C
    C --> ENDN((END))

    classDef term fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    classDef par fill:#d4f4dd,stroke:#2e7d32,color:#000
    class START,ENDN term
    class SP,C node
    class W,D,B par
```

*Notice the diamond: one node fans out to three (green) that run **concurrently** in a single superstep, then a fan-in node waits for all three before running. If each search takes 2 seconds, running them in parallel costs ~2 s total instead of ~6 s sequentially. You wrote zero threading code — you just added edges, and the superstep model parallelized them for you.*

> ✅ **The parallel-write rule.** When `search_web`, `search_docs`, and `search_db` all run in the *same* superstep and all write to the *same* channel, that channel's **reducer** must be able to merge multiple writes (e.g. `operator.add` to concatenate lists). If they wrote to a channel with the default *overwrite* reducer, their writes would conflict and you'd get an error. **Parallel fan-out + an appending reducer = safe accumulation.** This is the bridge to [state & reducers](./05-state-management-and-reducers.md) — and the most important thing to get right about parallelism.

### Mapping the timing onto supersteps

This is the payoff of [lesson 01](./01-state-graphs.md)'s superstep model. Here's how the diamond above maps onto ticks:

```mermaid
flowchart TB
    SS0(["invoke → input in state"]) --> SS1
    subgraph SS1["Superstep 1"]
        a["split runs"]
    end
    SS1 --> SS2
    subgraph SS2["Superstep 2 (PARALLEL)"]
        direction LR
        b["search_web"]
        c["search_docs"]
        d["search_db"]
    end
    SS2 -->|"all 3 writes merged via reducer"| SS3
    subgraph SS3["Superstep 3"]
        e["combine runs (fan-in)"]
    end
    SS3 --> SS4(["END → final state"])

    classDef tick fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef par fill:#d4f4dd,stroke:#2e7d32,color:#000
    class a,e tick
    class b,c,d par
```

*Notice the mapping: **`split` is superstep 1**, **the three parallel searches share superstep 2**, and **`combine` is superstep 3** (it can't run until all of step 2's nodes finish and their writes merge). The number of supersteps equals the longest path through the graph, **not** the number of nodes — parallelism collapses independent nodes into one tick. And because a checkpoint is saved after each superstep ([persistence](../07-langgraph-advanced/02-persistence.md)), the parallel results become durable as a batch at the end of step 2.*

### Sequential vs parallel — choosing

```mermaid
flowchart LR
    Q{"Do the branches<br/>depend on each<br/>other's output?"}
    Q -->|"yes — B needs A's result"| SEQ["SEQUENTIAL<br/>A → B (normal edges)"]
    Q -->|"no — independent work"| PAR["PARALLEL<br/>fan-out A,B,C then fan-in<br/>(faster; needs merging reducer)"]

    classDef d fill:#fff3cd,stroke:#f57f17,color:#000
    class SEQ,PAR d
```

*Notice the deciding question is **data dependency**. If step B needs step A's output, they must be sequential (A → B). If two pieces of work are independent — three retrievers, three sub-questions, three validators — fan them out to run in parallel, then fan in to combine. Parallel is faster but requires a channel whose reducer merges concurrent writes; sequential is simpler and the right call whenever there's a real dependency.*

## 💻 Code Examples

> 💡 Requires `langgraph` (a model is optional for these structural examples) — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. A sequential pipeline with normal edges

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    text: str
    trace: Annotated[list[str], operator.add]   # append node names

def upper(state: State) -> dict:
    return {"text": state["text"].upper(), "trace": ["upper"]}

def exclaim(state: State) -> dict:
    return {"text": state["text"] + "!", "trace": ["exclaim"]}

builder = StateGraph(State)
builder.add_node("upper", upper)
builder.add_node("exclaim", exclaim)
builder.add_edge(START, "upper")
builder.add_edge("upper", "exclaim")   # sequential: exclaim depends on upper's output
builder.add_edge("exclaim", END)
graph = builder.compile()

print(graph.invoke({"text": "hi", "trace": []}))
# → {'text': 'HI!', 'trace': ['upper', 'exclaim']}   (2 supersteps, in order)
```

### 2. Fan-out / fan-in (parallel) — the diamond

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    query: str
    # CRITICAL: results is appended (operator.add) so parallel writes MERGE, not clobber.
    results: Annotated[list[str], operator.add]

def split(state: State) -> dict:
    return {}  # no-op: just a branch point

def search_web(state: State) -> dict:
    return {"results": [f"web: {state['query']}"]}

def search_docs(state: State) -> dict:
    return {"results": [f"docs: {state['query']}"]}

def search_db(state: State) -> dict:
    return {"results": [f"db: {state['query']}"]}

def combine(state: State) -> dict:
    return {"results": [f"combined {len(state['results'])} sources"]}

builder = StateGraph(State)
for name, fn in [("split", split), ("search_web", search_web),
                 ("search_docs", search_docs), ("search_db", search_db),
                 ("combine", combine)]:
    builder.add_node(name, fn)

builder.add_edge(START, "split")
# FAN-OUT: three searches run in parallel in one superstep
builder.add_edge("split", "search_web")
builder.add_edge("split", "search_docs")
builder.add_edge("split", "search_db")
# FAN-IN: combine waits for all three
builder.add_edge("search_web", "combine")
builder.add_edge("search_docs", "combine")
builder.add_edge("search_db", "combine")
builder.add_edge("combine", END)
graph = builder.compile()

out = graph.invoke({"query": "langgraph", "results": []})
print(out["results"])
# → ['web: langgraph', 'docs: langgraph', 'db: langgraph', 'combined 3 sources']
# The three search results were appended (order among parallel writes is not guaranteed),
# then combine ran once it saw all three.
```

> 🐛 **Try the failure on purpose.** Change `results` to a plain `list` (remove `operator.add`). Now the three parallel nodes each try to *overwrite* `results` in the same superstep, and LangGraph raises an `InvalidUpdateError` about concurrent writes. That error is the framework protecting you from a silent data race — the fix is a merging reducer. This is the single most common parallelism bug; we dissect it in [state & reducers](./05-state-management-and-reducers.md).

### 3. Parallel model calls (a real use of fan-out)

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.7)

class State(TypedDict):
    topic: str
    ideas: Annotated[list[str], operator.add]

# Three independent "brainstormer" nodes generate ideas concurrently.
def angle_technical(state: State) -> dict:
    r = model.invoke(f"One technical angle on: {state['topic']}")
    return {"ideas": [f"[tech] {r.content}"]}

def angle_business(state: State) -> dict:
    r = model.invoke(f"One business angle on: {state['topic']}")
    return {"ideas": [f"[biz] {r.content}"]}

def angle_user(state: State) -> dict:
    r = model.invoke(f"One user-experience angle on: {state['topic']}")
    return {"ideas": [f"[ux] {r.content}"]}

def synthesize(state: State) -> dict:
    joined = "\n".join(state["ideas"])
    r = model.invoke(f"Synthesize these angles into a thesis:\n{joined}")
    return {"ideas": [f"[thesis] {r.content}"]}

builder = StateGraph(State)
for n, f in [("tech", angle_technical), ("biz", angle_business),
             ("ux", angle_user), ("synthesize", synthesize)]:
    builder.add_node(n, f)
# Fan out from START to all three angles (START can have multiple successors):
builder.add_edge(START, "tech")
builder.add_edge(START, "biz")
builder.add_edge(START, "ux")
# Fan in to synthesize:
builder.add_edge("tech", "synthesize")
builder.add_edge("biz", "synthesize")
builder.add_edge("ux", "synthesize")
builder.add_edge("synthesize", END)
graph = builder.compile()

out = graph.invoke({"topic": "edge AI", "ideas": []})
print(out["ideas"][-1])   # the synthesized thesis
# The 3 model calls happened concurrently (one superstep) — ~1x latency, not 3x.
```

*This is the canonical reason to fan out: **three independent LLM calls run in the time of one**. With `ainvoke`/`astream` and `async def` nodes, the concurrency is real I/O concurrency. Note `START` itself can fan out to several first nodes.*

### 4. Visualizing edges

```python
# See your wiring — invaluable for confirming fan-out/fan-in is correct.
print(graph.get_graph().draw_mermaid())
```

## 🌍 Real-World Connection

A document-intelligence pipeline shows both edge styles in one graph. Stage one is **sequential** (normal edges): `load → ocr → clean` — each step needs the previous step's output, so they must run in order. Stage two **fans out**: from `clean`, the graph dispatches `extract_entities`, `classify_topic`, `detect_pii`, and `summarize` *in parallel* — they're independent analyses of the same cleaned text, so running them concurrently cuts latency roughly fourfold. Stage three **fans in**: a `compose_report` node waits for all four analyses and assembles the final structured output. The four parallel nodes all append to an `analyses` channel with a list-merging reducer, so their concurrent writes accumulate safely. The result: a pipeline that's both correct (sequential where there are dependencies) and fast (parallel where there aren't), expressed entirely as edges — no thread pools, no `asyncio.gather` by hand. Production RAG and ETL graphs lean on this pattern constantly ([advanced RAG](../02-rag/07-advanced-rag.md)).

## ✅ Best Practices
- **Use normal edges for true dependencies, fan-out for independence.** Let the data-dependency question decide.
- **Fan out independent LLM/tool calls** to slash latency — three independent model calls in one superstep cost ~1× time.
- **Always pair parallel fan-out with a merging reducer** (`operator.add`, `add_messages`, or a custom one) on any channel the parallel nodes write to. This is non-negotiable.
- **Keep fan-in nodes pure aggregators** where possible — they read the merged results and produce a combined output.
- **Visualize after wiring** (`draw_mermaid()`) to confirm your diamonds and pipelines look as intended.
- **Reach for conditional edges** ([lesson 04](./04-conditional-edges.md)) the moment "what runs next" depends on the state — don't try to fake branching with normal edges.

## ❌ Anti-Patterns
- **Fanning out into a channel with the default (overwrite) reducer.** Concurrent writes will conflict — use a merging reducer.
- **Forcing parallel work to be sequential** out of habit. Three independent retrievers chained with normal edges waste latency.
- **Forcing sequential work to be parallel.** If B needs A's output, a fan-out gives B a stale/empty input — keep it sequential.
- **A fan-in node that re-does work** instead of aggregating. Its job is to combine, not to recompute.
- **Omitting the `START` edge** (graph has no entry) or **the `END` path** (graph can't terminate).
- **Modeling branching/looping with clever normal edges.** That's what conditional edges are for; faking it is fragile and unreadable.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `InvalidUpdateError`: concurrent updates to a channel | Parallel (fan-out) nodes write the same channel with an overwrite reducer | Use a merging reducer (`operator.add` / `add_messages`) on that channel |
| Graph won't compile: no entry point | Missing `add_edge(START, ...)` | Add an edge from `START` to the first node |
| Fan-in node runs too early / with missing data | A branch wasn't actually wired into the fan-in node | Ensure every parallel branch has an edge into the fan-in node |
| Branches that should be parallel run one-by-one | They're chained with normal edges instead of fanned out | Add multiple edges out of the source node |
| Run takes N× longer than expected | Independent work serialized via normal edges | Fan out the independent nodes |
| "Next node never runs" | No edge from the current node (dead end before `END`) | Add the missing edge (to the next node or to `END`) |

## 🛠️ Exercise / Mini-Challenge

1. **Sequential → parallel refactor.** Build a graph that calls a model three times sequentially to get three "angles" on a topic, timing it. Then refactor to fan out all three in parallel (with an `operator.add` list channel) and a fan-in synthesizer. Compare wall-clock time.
2. **Break it, then fix it.** Take your parallel graph and change the results channel to a plain `list`. Observe the `InvalidUpdateError`. Explain in one sentence why parallel writes need a merging reducer, then restore it.
3. **Map the supersteps.** For a graph `START → A → (B ∥ C ∥ D) → E → END`, draw the superstep timeline and state how many supersteps run and why it's *not* five.
4. **Mixed pipeline.** Build `load → clean → (analyze1 ∥ analyze2) → report → END`, where the analyses append to a shared list. Verify `report` sees both analyses.

> **Solution sketch for #3:** Four supersteps. Step 1: A. Step 2: B, C, D in parallel (one tick). Step 3: E (fan-in). (`START` writing the input isn't a node superstep.) The count is the longest path, not the node count — parallelism collapses B/C/D into one tick.

## 🎯 Key Takeaways
- **Edges are control flow** — they decide *what runs next*. Nodes are the work; state is the data; edges are the wiring.
- **`START`/`END`** are virtual entry/exit markers; a graph needs an edge from `START`, and paths should reach `END`.
- **Normal edges** (`add_edge(a, b)`) mean unconditional sequencing → a linear pipeline, one node per superstep.
- **Fan-out** (multiple edges out of a node) runs targets **in parallel** in one superstep; **fan-in** (multiple edges into a node) waits for all of them and merges — the speed advantage over chains.
- **Parallel writes to a shared channel require a merging reducer**; otherwise you get a concurrent-update error.
- The **number of supersteps equals the longest path**, not the node count — parallelism collapses independent nodes into a single tick.

## 🔗 Related Topics
- [Conditional Edges](./04-conditional-edges.md) — dynamic, state-dependent routing: branching and loops (the agent maker).
- [State Graphs](./01-state-graphs.md) — the superstep model these edges drive.
- [Nodes](./02-nodes.md) — what's at each end of an edge.
- [State Management & Reducers](./05-state-management-and-reducers.md) — why parallel fan-out needs merging reducers.
- [Advanced RAG](../02-rag/07-advanced-rag.md) — parallel retrieval in practice.
- [Building Your First Graph](./06-building-your-first-graph.md) — edges in the capstone.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"What's the difference between a normal edge and a conditional edge?"* → A normal edge always flows A → B unconditionally; a conditional edge runs a function that inspects state and returns the next node name(s), enabling branching and loops.
- *"How do you run nodes in parallel in LangGraph?"* → Fan out: add multiple edges out of one node. Those targets run concurrently in the same superstep. Fan in by adding edges from each into a single downstream node.
- *"What's required for parallel branches to write the same state key safely?"* → A reducer that merges multiple concurrent writes (e.g. `operator.add` for lists, `add_messages` for messages). The default overwrite reducer raises a concurrent-update error.
- *"How many supersteps does `START → A → (B∥C∥D) → E → END` take?"* → Four (input write, then A, then B/C/D in one parallel tick, then E). The count tracks the longest path, not the node count.
- *"What are `START` and `END`?"* → Virtual entry and exit markers. `add_edge(START, n)` sets the entry; reaching `END` terminates the run and returns the final state.

**Further reading:** the LangGraph docs on [edges and branching / create branches](https://langchain-ai.github.io/langgraph/how-tos/graph-api/), and the [superstep/Pregel concepts](https://langchain-ai.github.io/langgraph/concepts/low_level/).
