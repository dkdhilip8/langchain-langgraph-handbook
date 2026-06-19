# LangGraph Architecture

> **Level:** 🟡 Intermediate
> **Section:** 00-foundations · **Prerequisites:** [Why LangGraph Exists](./03-why-langgraph-exists.md), [LangChain Architecture](./04-langchain-architecture.md)
> **You'll be able to:** explain LangGraph's core building blocks — `StateGraph`, nodes, edges, channels/reducers, the superstep execution model, checkpointers, and the store — and how they sit on top of LangChain.

## 📌 What You'll Learn
- The core objects: **`StateGraph`, nodes, edges (normal & conditional), START/END**.
- **State as channels**, and how **reducers** decide how updates merge.
- The **Pregel / superstep** execution model — how a graph actually *runs*.
- **Compiled graphs** — why you compile before running.
- **Checkpointers** (short-term, thread-scoped persistence) and the **store** (long-term, cross-thread memory).
- How LangGraph **complements and builds on** LangChain.

## 🧠 Intuition First (Why This Exists)

[Lesson 03](./03-why-langgraph-exists.md) made the case for *why* you'd want a graph over a chain — loops, state, branching, persistence, human-in-the-loop, durability. This lesson shows you *what LangGraph actually is*: the small set of concepts that make those capabilities real.

Here's the whole thing in one sentence: **LangGraph is a way to describe a stateful program as a graph of functions ("nodes") that read from and write to a shared "state," with "edges" deciding what runs next — and a runtime that executes it in discrete steps, saving its progress as it goes.**

Three ideas carry everything:

1. **State** — a shared, typed object every node can read and update. It's the agent's workbench.
2. **Nodes & edges** — nodes are *functions that update the state*; edges decide *which node runs next* (and can branch on the state). A back-edge is a loop.
3. **A stepwise runtime with checkpoints** — the graph runs in "ticks," and after each tick it can **save** the state, which is what gives you durability, resumability, memory, and the ability to pause for a human.

> 🧠 **Analogy:** Picture a board game. The **state** is the board — pieces, scores, whose turn it is — visible to everyone. Each **node** is a player who, on their turn, looks at the board and makes a move (updates the state). The **edges** are the rules that say who goes next, possibly depending on what just happened ("if you rolled a 6, go again" — a loop). The **superstep** is one full turn of the dial; the runtime takes a **photo of the board after every turn** (a checkpoint), so if the game is interrupted you can set the board back up and continue exactly where you left off. LangGraph is that board-game engine for LLM workflows.

**What life was like before it.** Before LangGraph, building this yourself meant a hand-written `while` loop, a manually managed dict of state, ad-hoc `if`/`else` for control flow, and no clean way to persist or resume. LangGraph turns those informal patterns into named, inspectable primitives — `StateGraph`, reducers, conditional edges, checkpointers — built on the **Pregel** model (the same "think in supersteps over shared channels" idea behind Google's large-scale graph processing system), and integrated with LangChain so your nodes can freely call models, chains, and tools.

## 🏗️ Mental Model

```mermaid
flowchart TB
    subgraph DEF["1 · Define"]
        SS["StateGraph(State)<br/>declare the state schema"]
        N["add_node('agent', fn)<br/>add_node('tools', fn)"]
        E["add_edge / add_conditional_edges<br/>wire START → ... → END"]
    end
    subgraph BUILD["2 · Compile"]
        C["graph = builder.compile(checkpointer=..., store=...)<br/>→ a runnable, validated graph"]
    end
    subgraph RUN["3 · Run"]
        I["graph.invoke(input, config)<br/>graph.stream(...) — executes supersteps,<br/>checkpoints state each step"]
    end

    DEF --> BUILD --> RUN

    classDef def fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef build fill:#fff3cd,stroke:#f57f17,color:#000
    classDef run fill:#f8d7da,stroke:#c62828,color:#000
    class SS,N,E def
    class C build
    class I run
```

*Notice the three-phase lifecycle: **define** the state and wire nodes/edges; **compile** into a validated, runnable graph (optionally attaching a checkpointer and store); then **run** it with `invoke`/`stream`. The compiled graph is itself a Runnable — it speaks the same [LangChain interface](./04-langchain-architecture.md) you already know, so it slots into the broader ecosystem.*

## ⚙️ How It Works

### `StateGraph`, nodes, edges

You build a graph with a **`StateGraph`**, parameterized by a **state schema** (typically a `TypedDict`). Then you add:

- **Nodes** — Python functions (or Runnables) that take the current state and return a *partial* update to it.
- **Edges** — connections that determine flow. A **normal edge** always goes A → B. A **conditional edge** runs a function that inspects the state and returns the name of the next node — this is how you branch and loop.
- **`START` and `END`** — the virtual entry and exit points.

```mermaid
stateDiagram-v2
    [*] --> agent: START
    agent --> route: agent updates state
    route --> tools: state says "tool call needed"
    route --> [*]: state says "done" (END)
    tools --> agent: tool results merged into state
    note right of route
        A conditional edge: a function
        reads the state and returns the
        name of the next node.
    end note
```

*Notice the cycle `agent → tools → agent` (the loop from [lesson 03](./03-why-langgraph-exists.md)) and the conditional edge `route` that branches to either `tools` or `END` based on state. Nodes mutate state; edges decide flow. That's the entire control-flow model.*

### State as channels, and reducers

The state isn't a plain dict you overwrite — each key is a **channel**, and each channel has a **reducer** that decides *how* a node's update combines with the existing value. This is the subtlest and most important LangGraph concept.

```mermaid
flowchart LR
    subgraph S["State (channels)"]
        K1["messages<br/>reducer: add_messages (APPEND)"]
        K2["step_count<br/>reducer: default (OVERWRITE)"]
    end

    NA["Node A returns<br/>{messages: [AIMessage], step_count: 1}"] --> R{"apply reducers"}
    R -->|"append to existing list"| K1
    R -->|"replace existing value"| K2

    classDef ch fill:#d4f4dd,stroke:#2e7d32,color:#000
    class K1,K2 ch
```

*Notice the two channels behave differently on the **same** update. `messages` uses the `add_messages` reducer, so the node's new message is **appended** to the running conversation (you don't lose history). `step_count` has the default reducer, so the value is **overwritten**. Reducers are why you can have a node return just `{"messages": [new_msg]}` and trust the framework to accumulate the conversation correctly — without them, every node would clobber the whole list.*

In code, a reducer is attached to a channel via `Annotated`:

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]  # APPEND new messages
    step_count: int                          # default: OVERWRITE
```

> 🎯 **The mental shortcut:** *a node returns a partial update; the reducer for each updated channel decides how that update is merged into the state.* Append vs. overwrite vs. a custom merge — you choose per channel. Reducers are also what make **parallel** nodes safe: if two branches update the same channel in one step, the reducer defines how their writes combine. Covered in depth in [state management & reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md).

### The Pregel / superstep execution model

LangGraph executes a graph as a series of **supersteps** (the Pregel model). One superstep is a single "tick" of the graph: **all nodes scheduled for that step run** (potentially in parallel), their updates are merged into the state via reducers, and then the runtime figures out which nodes to schedule next.

```mermaid
flowchart TB
    START(["START — input written to state"]) --> SS1
    subgraph SS1["Superstep 1"]
        A["node 'agent' runs<br/>→ writes its update"]
    end
    SS1 --> CP1[("checkpoint<br/>(state saved)")]
    CP1 --> SS2
    subgraph SS2["Superstep 2"]
        B["node 'tools' runs<br/>→ writes its update"]
    end
    SS2 --> CP2[("checkpoint")]
    CP2 --> SS3
    subgraph SS3["Superstep 3"]
        A2["node 'agent' runs again<br/>(the loop)"]
    end
    SS3 --> CP3[("checkpoint")]
    CP3 --> ENDN(["END"])

    classDef cp fill:#e3f2fd,stroke:#1565c0,color:#000
    class CP1,CP2,CP3 cp
```

*Notice two things. First, the boundaries: a **checkpoint is saved after every superstep** — that's the unit of durability and the resume point for [time travel](../07-langgraph-advanced/02-persistence.md). Second, parallelism happens **within** a superstep: if a step schedules three independent nodes, they run together, and their writes are merged by reducers before the next step. For a simple `START → A → B → END` graph there's a superstep per node; for a fan-out, one superstep runs several nodes at once.*

> 🐛 LangGraph also persists each node's writes at the **task level** *within* a superstep. So if one node in a parallel step fails, the successful nodes' writes are already durable and don't need to re-run on resume. (Time travel itself resumes from the full checkpoints at superstep boundaries, not from these intra-step task writes.)

### Compiled graphs

You don't run a `StateGraph` directly — you **compile** it. Compilation validates the structure (every node reachable, edges well-formed) and produces a **`CompiledStateGraph`**, which is a **Runnable**. Compilation is where you attach the checkpointer and store.

```mermaid
flowchart LR
    B["StateGraph<br/>(the blueprint)"] -->|".compile(checkpointer=, store=)"| C["CompiledStateGraph<br/>(runnable + validated)"]
    C --> M1["invoke / stream / batch<br/>(LangChain Runnable interface)"]
    C --> M2["get_state / update_state<br/>(inspect & edit checkpointed state)"]
    C --> M3["get_graph().draw_mermaid()<br/>(visualize)"]

    classDef build fill:#fff3cd,stroke:#f57f17,color:#000
    class C build
```

*Notice the compiled graph exposes **both** the familiar Runnable methods (`invoke`/`stream`/`batch`) **and** graph-specific ones like `get_state`/`update_state` (read or modify the checkpointed state — the basis of human-in-the-loop) and visualization. Compiling is the line between "I described a graph" and "I have something I can run, inspect, and persist."*

### Checkpointers (short-term) vs. the store (long-term)

These are the two persistence layers, and confusing them is a classic mistake. They answer different questions.

```mermaid
flowchart TB
    subgraph CKPT["Checkpointer — SHORT-TERM, per-thread"]
        direction TB
        CK["Snapshots the full graph state<br/>after each superstep,<br/>scoped to a thread_id"]
        CKU["Enables: multi-turn memory within a<br/>conversation · durability/resume ·<br/>human-in-the-loop · time travel"]
    end
    subgraph STORE["Store — LONG-TERM, cross-thread"]
        direction TB
        ST["A key-value (and optionally vector-searchable)<br/>store for facts that outlive any one thread"]
        STU["Enables: user preferences, learned facts,<br/>knowledge shared across conversations"]
    end

    Q1["'What did we say<br/>5 turns ago in THIS chat?'"] --> CKPT
    Q2["'What do I know about<br/>this USER, across all chats?'"] --> STORE

    classDef ck fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef st fill:#d4f4dd,stroke:#2e7d32,color:#000
    class CK,CKU ck
    class ST,STU st
```

*Notice the dividing line is **scope**. A **checkpointer** is **thread-scoped**: it persists the evolving state of one conversation/run (identified by a `thread_id`), so the graph can remember within that thread, resume after a crash, and be paused for human review. The **store** is **cross-thread**: it holds long-lived facts (a user's preferences, things the agent learned) that should be available in *any* future thread. Short-term memory = checkpointer; long-term memory = store. Both are covered in [persistence](../07-langgraph-advanced/02-persistence.md) and [memory architectures](../07-langgraph-advanced/03-memory-architectures.md).*

Checkpointers come in flavors: `MemorySaver` (in-process, for dev/tests), and durable backends like SQLite and Postgres savers for production.

### How LangGraph sits on top of LangChain

LangGraph doesn't replace LangChain — it **orchestrates** LangChain components. Your nodes typically call LangChain models, chains, and tools; the conversation lives in LangChain **Messages**; and the compiled graph is a LangChain **Runnable**.

```mermaid
flowchart TB
    subgraph LG["LangGraph (orchestration)"]
        direction TB
        SG["StateGraph · nodes · edges · reducers"]
        RT["Superstep runtime · checkpointer · store"]
    end
    subgraph LC["LangChain (components & interface)"]
        direction TB
        CM["ChatModels · Prompts · Parsers · Tools · Retrievers"]
        DT["Messages · Documents — the shared data types"]
        RUN["The Runnable interface"]
    end

    SG -->|"nodes call"| CM
    SG -->|"state carries"| DT
    LG -->|"compiled graph IS a"| RUN

    classDef lg fill:#f8d7da,stroke:#c62828,color:#000
    classDef lc fill:#d4f4dd,stroke:#2e7d32,color:#000
    class SG,RT lg
    class CM,DT,RUN lc
```

*Notice the relationship is **layered, not competitive**: LangGraph adds the stateful/cyclic control plane *on top of* LangChain's components and data types, and the result is still a Runnable. That's why everything you learned in [LangChain Architecture](./04-langchain-architecture.md) carries directly into your graph nodes.*

## 💻 Code Examples

> 💡 Requires `langgraph` and a provider package — see [Environment Setup](./06-environment-setup.md).

### 1. A tiny state machine (the smallest meaningful graph)

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

# 1) Define the STATE. `messages` appends (reducer); everything else overwrites.
class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# 2) A NODE: reads state, returns a PARTIAL update. The reducer appends it.
def chatbot(state: State) -> dict:
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}  # append, thanks to add_messages

# 3) BUILD the graph: one node, START → chatbot → END.
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# 4) COMPILE into a runnable graph.
graph = builder.compile()

# 5) RUN it.
out = graph.invoke({"messages": [HumanMessage("Say hi in 3 words.")]})
print(out["messages"][-1].content)  # → "Hi there, friend!"
```

### 2. Branching + a loop (conditional edges)

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode  # runs tool calls found in the last message
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools([add])

def agent(state: State) -> dict:
    return {"messages": [model.invoke(state["messages"])]}

# CONDITIONAL EDGE: inspect the last message; loop to tools or finish.
def route(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode([add]))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")   # the BACK-EDGE — this is the loop
graph = builder.compile()

result = graph.invoke({"messages": [HumanMessage("What is 17 + 25?")]})
print(result["messages"][-1].content)  # → "17 + 25 = 42."
# The graph LOOPED: agent asked for the tool, ToolNode ran it, the result flowed
# back to agent, which then produced the final answer — supersteps in action.
```

### 3. Add a checkpointer → durable, multi-turn memory

```python
from langgraph.checkpoint.memory import MemorySaver
# (reuse `builder` from example 2)

checkpointer = MemorySaver()  # swap for SqliteSaver/PostgresSaver in production
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "conv-1"}}  # identifies THIS conversation

graph.invoke({"messages": [HumanMessage("What is 17 + 25?")]}, config)
# Same thread_id → the checkpointer replays this thread's state, so it "remembers":
followup = graph.invoke({"messages": [HumanMessage("Add 8 to that.")]}, config)
print(followup["messages"][-1].content)  # → "42 + 8 = 50."

# Inspect the checkpointed state (the basis of human-in-the-loop & time travel):
snapshot = graph.get_state(config)
print(len(snapshot.values["messages"]), "messages persisted in this thread")
```

*Notice the checkpointer is what upgrades the graph from a one-shot function into a **stateful, resumable** system — directly answering the statelessness problem from [lesson 01](./01-llm-application-fundamentals.md). `get_state` lets you read (and `update_state` lets you edit) the persisted state, which is exactly the hook for pausing on a human's approval.*

### 4. Visualize the graph

```python
# A compiled graph can draw itself — great for docs and debugging:
print(graph.get_graph().draw_mermaid())
# Paste the output into any Mermaid renderer to see your state machine.
```

## 🌍 Real-World Connection

A long-running research assistant maps cleanly onto these primitives. Its **state** holds the user's question, a running list of messages, gathered sources, and a draft. A **planner node** decides what to search; a **search node** calls tools; a **reflect node** judges whether the evidence is sufficient; a **conditional edge** loops back to search or proceeds to a **write node** — a textbook cycle expressed with reducers and conditional edges. A **checkpointer** (Postgres in production) snapshots state after each superstep, so a 10-minute research run survives a deploy or crash and resumes from the last completed step rather than re-paying for dozens of searches. A **store** remembers, across sessions, that *this analyst* prefers primary sources and concise summaries. And because each node just calls ordinary LangChain models and tools, the team reused their existing components wholesale. The [research agent project](../12-projects/04-research-agent.md) builds exactly this.

## ✅ Best Practices
- **Model your state deliberately.** Choose channels and reducers up front; use `add_messages` for the conversation channel so history accumulates correctly.
- **Keep nodes small and single-purpose,** each returning a *partial* state update. Small nodes are testable and make the graph readable.
- **Compile once, run many.** Build and compile at startup; reuse the compiled graph across requests.
- **Add a checkpointer for anything stateful** (conversations, long-running tasks) and reuse a stable `thread_id` per conversation.
- **Use the store for facts that must outlive a thread**; use the checkpointer for within-thread state. Don't conflate them.
- **Visualize and inspect.** Use `draw_mermaid()` and `get_state` to understand and debug behavior.

## ❌ Anti-Patterns
- **Returning the entire state from a node** instead of a partial update — you'll fight the reducers and risk clobbering channels.
- **Overwriting the messages channel** by not using an append reducer — you'll lose conversation history.
- **Skipping compilation concerns** — forgetting to attach a checkpointer, then wondering why state doesn't persist.
- **Cramming all logic into one giant node** — you lose the benefits of branching, parallelism, and per-step checkpoints.
- **Using `MemorySaver` in production** — it's in-process and not durable; use a SQLite/Postgres saver.
- **Reusing one `thread_id` for unrelated conversations** — they'll bleed state into each other.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Conversation history disappears between nodes | Messages channel overwrites instead of appends | Annotate it with `add_messages` (or a list-appending reducer) |
| `GraphRecursionError` / runs forever | A conditional edge never routes to `END`; no step cap | Ensure a termination branch; raise/limit `recursion_limit`; verify the exit condition |
| State doesn't persist across requests | No checkpointer, or a different `thread_id` each call | Compile with a checkpointer; reuse a stable `thread_id` |
| Parallel nodes "lose" each other's updates | Same channel written by both with an overwrite reducer | Use a reducer that merges (e.g. append) for that channel |
| "Long-term" memory vanishes when the thread ends | Storing cross-session facts in the checkpointer (thread-scoped) | Put durable facts in the **store**, not the checkpointer |
| Edits to state via `update_state` don't take effect | Updating the wrong thread/config, or not re-invoking | Pass the matching `config`; resume the graph after updating |

## 🛠️ Exercise / Mini-Challenge

1. **Build the smallest graph.** Recreate example 1 from scratch: a `State` with an `add_messages` channel, one node that calls a model, `START → node → END`, compile, and invoke. Then print `graph.get_graph().draw_mermaid()`.
2. **Make it loop.** Add a tool and a conditional edge so the graph loops `agent → tools → agent` until there are no tool calls (example 2). Ask a question that forces the tool to run, and confirm the loop happened by inspecting the message list.
3. **Prove durability.** Add a `MemorySaver` and a `thread_id`, run two turns where the second depends on the first, and confirm the graph "remembered." Then explain, in one sentence, what a checkpoint *is* and when it's written.

> **Solution sketch for #3:** A checkpoint is a saved snapshot of the full graph state, written **after each superstep**; with a checkpointer + stable `thread_id`, the runtime replays the thread's state so the second turn sees the first turn's context.

## 🎯 Key Takeaways
- A LangGraph app is a **`StateGraph`**: **nodes** are functions that return partial updates to a shared **state**; **edges** (normal and conditional) decide flow, and a back-edge is a loop.
- State is made of **channels**, each with a **reducer** that decides how updates merge (append vs. overwrite vs. custom) — reducers are what make accumulation and parallel writes safe.
- The runtime executes **supersteps** (the **Pregel** model): all scheduled nodes run per step, updates merge, and a **checkpoint is saved after each step** — the basis of durability and time travel.
- You **compile** a `StateGraph` into a `CompiledStateGraph` (a Runnable) that also exposes `get_state`/`update_state` and visualization.
- **Checkpointers** = short-term, **thread-scoped** persistence (multi-turn memory, resume, human-in-the-loop); the **store** = long-term, **cross-thread** memory (user facts, learned knowledge).
- LangGraph **builds on LangChain**: nodes call LangChain components, state carries Messages, and the compiled graph is a Runnable.

## 🔗 Related Topics
- [Why LangGraph Exists](./03-why-langgraph-exists.md) — the motivation for these primitives.
- [LangChain Architecture](./04-langchain-architecture.md) — the components and data types your nodes use.
- [State Graphs](../06-langgraph-fundamentals/01-state-graphs.md) · [Nodes](../06-langgraph-fundamentals/02-nodes.md) · [Edges](../06-langgraph-fundamentals/03-edges.md) · [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) · [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) · [Building Your First Graph](../06-langgraph-fundamentals/06-building-your-first-graph.md).
- [Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [Persistence](../07-langgraph-advanced/02-persistence.md) · [Memory Architectures](../07-langgraph-advanced/03-memory-architectures.md) · [Durable Execution](../07-langgraph-advanced/10-durable-execution.md).
- [Research Agent project](../12-projects/04-research-agent.md) — these concepts in a full build.
- [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md) — quick reference.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"What is a `StateGraph` made of?"* → A state schema (channels), nodes (functions returning partial state updates), and edges (normal + conditional) wired between `START` and `END`.
- *"What is a reducer?"* → A function attached to a state channel that decides how a node's update merges with the existing value (e.g. `add_messages` appends; the default overwrites). It also defines how parallel writes to the same channel combine.
- *"Explain the superstep model."* → LangGraph runs in discrete supersteps; all nodes scheduled for a step execute (possibly in parallel), their updates merge via reducers, and a checkpoint is saved at each superstep boundary.
- *"Checkpointer vs. store?"* → Checkpointer = short-term, thread-scoped state (multi-turn memory, durability/resume, human-in-the-loop, time travel); store = long-term, cross-thread memory (user preferences, learned facts).
- *"What does `compile()` do?"* → Validates the graph and produces a runnable `CompiledStateGraph` (a Runnable) — where you attach the checkpointer/store and which exposes `get_state`/`update_state`.
- *"How does LangGraph relate to LangChain?"* → It's the stateful/cyclic orchestration layer built on LangChain's components and data types; nodes call LangChain models/tools, state carries Messages, and the compiled graph is a Runnable.

**Further reading:** the [LangGraph concepts docs](https://langchain-ai.github.io/langgraph/concepts/) on low-level architecture (state, channels, Pregel) and [persistence/checkpointers](https://langchain-ai.github.io/langgraph/concepts/persistence/).
