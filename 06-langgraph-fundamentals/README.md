# 06 · LangGraph Fundamentals

> **This is the section where LangGraph clicks.** Everything before this taught you to *compose* (chains) and to *reason* (agents). Here you learn the one idea that powers durable agents, multi-agent systems, and every advanced pattern that follows: **model your application as a state machine — a graph of functions that share a typed state and pass control along edges.**

If [section 00](../00-foundations/) argued *why* a graph beats a chain, this section makes the graph **real**. You will build small, runnable graphs by hand, understand exactly what happens on each "tick" of execution, and finish by assembling a streaming, memory-backed chatbot that conditionally calls a tool — the canonical agent skeleton you will reuse forever.

> 🧠 **The whole section in one breath:** A LangGraph app is a **`StateGraph`**. You declare a **state schema** (what data flows), add **nodes** (functions that read state and return a partial update), and wire them with **edges** (which decide what runs next — including loops). You **compile** that blueprint into a runnable graph and call `.invoke` / `.stream`. **Reducers** decide how each node's update merges into the shared state. That's it. The rest is detail and power.

---

## 🗺️ The Building Blocks — How They Fit Together

```mermaid
flowchart TB
    subgraph INGREDIENTS["The three ingredients you declare"]
        direction LR
        STATE["🗃️ STATE<br/>a typed schema (TypedDict)<br/>the shared 'workbench'<br/><i>lesson 01 · 05</i>"]
        NODES["⚙️ NODES<br/>functions: state → partial update<br/>the 'work' (call a model, a tool…)<br/><i>lesson 02</i>"]
        EDGES["➡️ EDGES<br/>control flow: what runs next<br/>normal · parallel · conditional · loops<br/><i>lesson 03 · 04</i>"]
    end

    STATE --> COMPILE
    NODES --> COMPILE
    EDGES --> COMPILE

    COMPILE["🛠️ builder.compile()<br/>validate + produce a runnable graph"]
    COMPILE --> GRAPH["🚀 CompiledStateGraph (a Runnable)<br/>.invoke() · .stream() · get_state() · draw_mermaid()<br/><i>lesson 06</i>"]

    REDUCERS["🔀 REDUCERS<br/>how updates MERGE into state<br/>(append vs overwrite vs custom)<br/><i>lesson 05</i>"] -.->|govern every write to| STATE

    classDef state fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    classDef edge fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef build fill:#f8d7da,stroke:#c62828,color:#000
    class STATE state
    class NODES node
    class EDGES,REDUCERS edge
    class COMPILE,GRAPH build
```

*Notice the shape of the whole section: you declare three things — **State** (green), **Nodes** (yellow), **Edges** (blue) — and **reducers** quietly govern how every write lands in the state. You `compile()` the blueprint (red) into a runnable graph. Lessons 01–05 teach each ingredient; lesson 06 assembles them into a real app. Read left-to-right, bottom-up: state holds the data, nodes do the work, edges route the flow, reducers merge the writes, compile makes it run.*

---

## 📂 Files in This Section

| # | File | One-line description | Level |
|---|------|----------------------|-------|
| 01 | [State Graphs](./01-state-graphs.md) | The core mental model: shared **state** flows between **nodes** along **edges**. `StateGraph`, the state schema, add nodes/edges, compile, invoke — and the **superstep** execution loop, intuitively. A complete tiny runnable graph. | 🟢 |
| 02 | [Nodes](./02-nodes.md) | Nodes as functions `state → partial update`. What a node receives and returns, sync vs async, nodes that call models/tools/chains, runnables as nodes, runtime config injection, multiple return keys. | 🟢 |
| 03 | [Edges](./03-edges.md) | Edges as control flow. `START`/`END`, normal edges, **fan-out (parallel)** and **fan-in**, sequential vs parallel branches, and how edges + state produce supersteps. | 🟡 |
| 04 | [Conditional Edges](./04-conditional-edges.md) | **Dynamic routing** — the key to agents. `add_conditional_edges` with a routing function; building branches and **loops** (with a counter guard); the modern **`Command`** object (state-update + routing in one); mapping dictionaries. | 🟡 |
| 05 | [State Management & Reducers](./05-state-management-and-reducers.md) | How state **channels** work; default overwrite vs **reducers**; `add_messages` and `operator.add`; writing **custom reducers**; avoiding **concurrent-write conflicts** in parallel branches; `TypedDict` vs Pydantic vs dataclass; input/output schema separation. | 🟡 |
| 06 | [Building Your First Graph](./06-building-your-first-graph.md) | **Capstone.** An end-to-end, line-by-line build of a chatbot that conditionally calls a tool — then run it with **streaming** and a **checkpointer** for memory, and **visualize** it with `draw_mermaid()`. | 🟡 |

---

## 🛤️ Recommended Reading Order

Read these **in order** — each builds directly on the last, and the running examples accumulate.

```mermaid
flowchart LR
    L1["01 · State Graphs<br/>the mental model"] --> L2["02 · Nodes<br/>the work"]
    L2 --> L3["03 · Edges<br/>the wiring"]
    L3 --> L4["04 · Conditional Edges<br/>branches + LOOPS"]
    L4 --> L5["05 · State & Reducers<br/>how writes merge"]
    L5 --> L6["06 · First Graph<br/>capstone build"]

    classDef a fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef b fill:#fff3cd,stroke:#f57f17,color:#000
    classDef c fill:#f8d7da,stroke:#c62828,color:#000
    class L1,L2 a
    class L3,L4,L5 b
    class L6 c
```

1. **[01 — State Graphs](./01-state-graphs.md).** Get the mental model first: state + nodes + edges + supersteps. Everything else is a zoom-in on one of these. Build the tiny graph and run it.
2. **[02 — Nodes](./02-nodes.md).** Now zoom into the *work*: what a node is, the partial-update contract, and how nodes call models and tools.
3. **[03 — Edges](./03-edges.md).** Zoom into *control flow*: how nodes are wired, and how parallel branches map onto supersteps.
4. **[04 — Conditional Edges](./04-conditional-edges.md).** The pivotal lesson — **branching and loops**. This is what turns a pipeline into an agent. Build the router *and* the loop.
5. **[05 — State Management & Reducers](./05-state-management-and-reducers.md).** Go deep on *how state merges*. This is the subtlest topic; understanding reducers is what separates "it works" from "I know why."
6. **[06 — Building Your First Graph](./06-building-your-first-graph.md).** Tie it all together into one real, streaming, memory-backed graph. This is your reference implementation.

> 💡 **Prerequisite check.** This section assumes you've read [00 · Foundations](../00-foundations/) — especially [Why LangGraph Exists](../00-foundations/03-why-langgraph-exists.md) and [LangGraph Architecture](../00-foundations/05-langgraph-architecture.md) — and that you're comfortable with [LangChain messages, models, and tools](../01-langchain-core/). We build *on* those; we don't re-teach them. If terms like `HumanMessage`, `bind_tools`, or `@tool` are unfamiliar, detour through [section 03](../03-tools-and-agents/) first.

---

## 🎯 By the End You Can Build...

A **tool-using chatbot as an explicit graph** that:

- holds a conversation in a **shared `messages` state** that accumulates correctly (via the `add_messages` reducer);
- runs an **agent node** (calls a model) and a **tool node**, wired in a **loop** by a **conditional edge** (`agent → tools → agent → … → END`) with a guard so it can't loop forever;
- **streams** its progress token-by-token and step-by-step (`.stream(...)`) instead of blocking on a spinner;
- **remembers across turns** using a `MemorySaver` checkpointer and a `thread_id`;
- can **draw itself** as a Mermaid diagram for docs and debugging.

That graph is the seed of everything in [07 · LangGraph Advanced](../07-langgraph-advanced/) (checkpointing, durable execution, reflection/planning loops) and [08 · Multi-Agent Systems](../08-multi-agent-systems/) (supervisors and swarms are just graphs whose nodes are *other graphs*).

```mermaid
stateDiagram-v2
    direction LR
    [*] --> agent: user message
    agent --> route
    route --> tools: tool call requested
    route --> [*]: final answer (END)
    tools --> agent: results merged into state
    note right of route
        A conditional edge — the
        single idea that turns a
        chain into an agent.
    end note
```

*Notice: this little cycle — `agent → tools → agent`, with a conditional exit — is the destination of this entire section. By lesson 06 you will have built it, streamed it, and given it memory.*

---

## 🔗 Where to Go Next

- ⬅️ **Came from:** [05 · Reasoning Patterns](../05-reasoning-patterns/) (planning, reflection, self-correction — the *behaviors* you'll now express as graphs) and [00 · Foundations](../00-foundations/05-langgraph-architecture.md).
- ➡️ **Next section:** [07 · LangGraph Advanced](../07-langgraph-advanced/) — checkpointing, persistence, memory architectures, retry/eval/reflection/planning loops, human approval, and durable long-running execution.
- 🤝 **Then:** [08 · Multi-Agent Systems](../08-multi-agent-systems/) — supervisor, swarm, and routing architectures built from the primitives here.
- 📋 Quick reference: [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md).
- 🧯 When something breaks: [Common Pitfalls](../troubleshooting/common-pitfalls.md) · [Debugging Guide](../troubleshooting/debugging-guide.md).
- 📐 Authoring standards & full file manifest: [CONVENTIONS.md](../CONVENTIONS.md) · 🏠 [Handbook home](../README.md).
