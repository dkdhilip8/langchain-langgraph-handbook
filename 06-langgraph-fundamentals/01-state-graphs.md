# State Graphs

> **Level:** 🟡 Intermediate
> **Section:** 06-langgraph-fundamentals · **Prerequisites:** [Why LangGraph Exists](../00-foundations/03-why-langgraph-exists.md), [LangGraph Architecture](../00-foundations/05-langgraph-architecture.md), [Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** model an application as a `StateGraph` — define a state schema, add nodes and edges, compile it, and run it — and explain how the graph executes in discrete supersteps.

## 📌 What You'll Learn
- The **one mental model** that powers all of LangGraph: *shared state flows between nodes along edges*.
- **Why** you'd model an app as a graph instead of a linear chain — and when you wouldn't.
- The **`StateGraph` API**: defining a state schema, `add_node`, `add_edge`, `START`/`END`, `.compile()`, `.invoke()`.
- The **build → compile → run** lifecycle, and why compilation is a distinct step.
- The **superstep** execution loop — what actually happens on each "tick" of the graph.
- A complete, tiny, **runnable** graph you can paste and execute.

## 🧠 Intuition First (Why This Exists)

You already know how to build a **chain**: `prompt | model | parser`. Data flows in one direction, start to finish. That's perfect for linear work — but [as we saw in foundations](../00-foundations/03-why-langgraph-exists.md), real agents *loop*, *branch*, hold *evolving state*, and need to *pause and resume*. A straight line can't express any of that.

LangGraph's answer is to stop thinking of your app as a **pipeline** and start thinking of it as a **state machine**: a small set of **nodes** (units of work) connected by **edges** (rules for what happens next), all reading from and writing to one **shared state**.

> 🧠 **Analogy — the board game.** Picture a board game. The **state** is the board: everyone can see the pieces, the scores, whose turn it is. Each **node** is a player who, on their turn, looks at the board and makes a move — they don't rebuild the board, they just *update the part they touched*. The **edges** are the rules of the game: "after the banker moves, it's the trader's turn"; "if you landed on GO, take another turn" (a loop). The whole thing advances one **turn** at a time, and you could snapshot the board between any two turns and resume later. **LangGraph is a board-game engine for software**, and your app is the board, the players, and the rules.

The reason this matters: **once your control flow is data (a graph) instead of code (nested `if`/`while`), the framework can do powerful things to it** — run independent nodes in parallel, snapshot state after every step for durability, pause at a node for human approval, stream progress, visualize the whole thing. You get all of that *for free* the moment you express your app as a graph. That's the trade you're making in this section: a little structure up front, in exchange for capabilities that are painful to hand-roll.

**What life was like before it.** Without a graph, you'd write a hand-rolled `while` loop around an LLM call, thread a mutable `dict` of state through your functions by hand, sprinkle `if`/`else` to decide what runs next, and have no clean way to persist, resume, parallelize, or pause. LangGraph turns all of that informal scaffolding into **named, inspectable primitives**. You stop writing the engine and start describing the game.

## 🏗️ Mental Model — Anatomy of a State Graph

Here is the entire conceptual surface of LangGraph in one picture. Burn this in; everything else is a zoom-in.

```mermaid
flowchart TB
    subgraph GRAPH["A StateGraph"]
        direction TB
        START((START)) --> N1
        N1["Node A<br/>reads state → returns partial update"]
        N2["Node B<br/>reads state → returns partial update"]
        N1 -->|edge| N2
        N2 --> ENDN((END))
    end

    STATE["🗃️ Shared State<br/>(a typed schema — every node<br/>reads from and writes to it)"]
    N1 -.->|reads & writes| STATE
    N2 -.->|reads & writes| STATE

    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    classDef state fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef term fill:#e3f2fd,stroke:#1565c0,color:#000
    class N1,N2 node
    class STATE state
    class START,ENDN term
```

*Notice the three pieces and one relationship. **Nodes** (yellow) do the work. **Edges** (the solid arrows) decide order and flow — including the virtual `START` and `END` (blue) endpoints. The **shared state** (green) is the one thing every node reads and writes; the dotted lines say "this node touches the state." A node never passes its output *directly* to the next node like a chain does — it writes to the **state**, and the next node reads from the **state**. The state is the bus; nodes are passengers getting on and off.*

Three sentences capture the model:

1. **State** is a single, typed object (usually a `TypedDict`) shared by every node — the workbench.
2. **Nodes** are functions that take the current state and return a **partial update** to it. They never see each other; they only see the state.
3. **Edges** decide which node runs next. A normal edge is "always go A → B." (Branches and loops come from *conditional* edges — [lesson 04](./04-conditional-edges.md).)

> 🎯 **The single most important shift:** in a chain, *step N's output is step N+1's input*. In a graph, *every node reads and writes the same shared state*, and edges decide ordering. Decoupling "what runs" (nodes) from "what runs next" (edges) from "the data" (state) is exactly what unlocks loops, branching, parallelism, and persistence.

### Why a graph instead of a chain?

| You need... | Chain (LCEL DAG) | Graph (`StateGraph`) |
|---|---|---|
| Linear, one-pass flow (summarize, classify) | ✅ Ideal — simplest tool | Overkill |
| A **loop** (reason → act → observe → repeat) | ❌ A DAG can't cycle | ✅ Back-edges = loops |
| **Branching** on runtime conditions | ⚠️ `RunnableBranch` is limited | ✅ Conditional edges |
| **Shared, evolving state** across steps | ❌ No shared workbench | ✅ First-class state |
| **Parallel** fan-out then fan-in | ⚠️ Awkward | ✅ Native supersteps |
| **Persistence / resume / human-in-the-loop** | ❌ No mechanism | ✅ Checkpointers |

*The rule of thumb from [foundations](../00-foundations/03-why-langgraph-exists.md): reach for a graph the moment you need a **loop**, **shared mutable state**, or a **pause for a human**. Otherwise, a chain is simpler — don't model a one-pass summarizer as a graph.*

## ⚙️ How It Works

### The `StateGraph` API in five moves

Building a graph is always the same five moves. We'll show each, then assemble a complete example.

**Move 1 — Define the state schema.** A `TypedDict` declares what data flows through the graph. Each key is a **channel**.

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    # `messages` uses the add_messages reducer → new messages are APPENDED.
    messages: Annotated[list, add_messages]
    # `step_count` has no reducer → updates OVERWRITE the previous value.
    step_count: int
```

> The `Annotated[list, add_messages]` part attaches a **reducer** — a rule for *how* updates to this channel merge. `add_messages` appends; a plain `int` overwrites. This is the heart of [lesson 05](./05-state-management-and-reducers.md); for now, just know that `messages` accumulates and ordinary fields replace.

**Move 2 — Define nodes** as functions `state -> partial update`:

```python
def my_node(state: State) -> dict:
    # Read whatever you need from state...
    n = state.get("step_count", 0)
    # ...do work, and return ONLY the keys you want to update.
    return {"step_count": n + 1}
```

**Move 3 — Create a builder and add nodes/edges:**

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)        # parameterized by the state schema
builder.add_node("my_node", my_node)
builder.add_edge(START, "my_node") # entry point
builder.add_edge("my_node", END)   # exit point
```

**Move 4 — Compile** the blueprint into a runnable graph:

```python
graph = builder.compile()
```

**Move 5 — Run it** with the familiar Runnable interface:

```python
result = graph.invoke({"step_count": 0, "messages": []})
print(result["step_count"])  # → 1
```

That's the whole loop. `StateGraph(...)` → `add_node` / `add_edge` → `compile()` → `invoke()`.

### The build → compile → run lifecycle

Compilation is a *distinct, deliberate* step — not boilerplate. Here's why it exists and what each phase does:

```mermaid
flowchart LR
    subgraph BUILD["1 · BUILD (the blueprint)"]
        direction TB
        B1["StateGraph(State)"]
        B2["add_node(...) ×N"]
        B3["add_edge / add_conditional_edges(...)"]
        B1 --> B2 --> B3
    end
    subgraph COMPILE["2 · COMPILE (validate & freeze)"]
        C1["builder.compile(checkpointer=?, store=?)<br/>• checks every node is reachable<br/>• validates edges & entry/exit<br/>• returns a CompiledStateGraph (a Runnable)"]
    end
    subgraph RUN["3 · RUN (execute many times)"]
        R1["graph.invoke(input, config)<br/>graph.stream(input, config)<br/>graph.get_graph().draw_mermaid()"]
    end

    BUILD --> COMPILE --> RUN
    RUN -.->|reuse the same compiled graph| RUN

    classDef build fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef compile fill:#fff3cd,stroke:#f57f17,color:#000
    classDef run fill:#f8d7da,stroke:#c62828,color:#000
    class B1,B2,B3 build
    class C1 compile
    class R1 run
```

*Notice the boundary that compilation draws. **Before** compile, you have a mutable blueprint — a `StateGraph` you're still editing. **Compile** validates the structure once (catching dangling edges, unreachable nodes, a missing entry point) and produces an immutable, runnable `CompiledStateGraph`. **After** compile, you have something you `invoke`/`stream` — and crucially, you **compile once and run many times** (e.g. once at server startup, reused across thousands of requests). Compilation is also where you attach a **checkpointer** and **store** (covered in [section 07](../07-langgraph-advanced/01-checkpointing.md)).*

> ✅ **Compiled graphs are Runnables.** A `CompiledStateGraph` implements the same [LangChain Runnable interface](../00-foundations/04-langchain-architecture.md) as a chain — `invoke`, `stream`, `batch`, `ainvoke`, `astream`. So a graph can be a node inside another graph, or a step inside an LCEL chain. The abstraction composes all the way down.

### The superstep execution loop (intuitively)

When you call `graph.invoke(...)`, how does the graph actually *run*? LangGraph uses the **Pregel** model: execution proceeds in discrete **supersteps**, where a superstep is one "tick" of the graph.

One superstep does three things:

1. **Run** every node scheduled for this step (if several are scheduled, they run *in parallel*).
2. **Merge** each node's returned update into the shared state, using that channel's **reducer**.
3. **Schedule** the next nodes by following the outgoing edges of the nodes that just ran.

The loop repeats until no nodes are scheduled (everything has reached `END`).

```mermaid
flowchart TB
    START(["invoke(input) → input written to state"]) --> T1

    subgraph T1["Superstep 1 (tick)"]
        direction TB
        S1A["① RUN scheduled node(s)"]
        S1B["② MERGE updates into state<br/>(apply reducers)"]
        S1C["③ SCHEDULE next nodes<br/>(follow outgoing edges)"]
        S1A --> S1B --> S1C
    end

    T1 --> Q{"any nodes<br/>scheduled?"}
    Q -->|yes| T2["Superstep 2 (tick)<br/>run → merge → schedule"]
    T2 --> Q
    Q -->|no| DONE(["return final state"])

    classDef tick fill:#e3f2fd,stroke:#1565c0,color:#000
    class S1A,S1B,S1C,T2 tick
```

*Notice the rhythm: **run → merge → schedule**, repeat. Two consequences fall out of this design. First, **parallelism is automatic**: if a step schedules three independent nodes, they run together in one superstep and their writes are merged before the next tick — no threads to manage (see [edges](./03-edges.md)). Second, the **state is always consistent between ticks**: nodes within a step never see each other's half-finished writes; they all read the state as it was at the start of the step, and updates are applied as a batch. That clean boundary is exactly what makes checkpointing possible — the runtime can snapshot the state after every superstep (the basis of durability and time travel in [section 07](../07-langgraph-advanced/02-persistence.md)).*

> 🧠 **How many supersteps?** For a simple linear graph `START → A → B → END`, each node runs in its own superstep (A in step 1, B in step 2). For a fan-out where one node triggers three parallel nodes, those three share *one* superstep. For a loop, the looping nodes run again in later supersteps. You rarely count them by hand — but knowing the *unit* of execution explains parallelism, checkpoint timing, and the `recursion_limit` (a cap on supersteps that prevents runaway loops — [lesson 04](./04-conditional-edges.md)).

## 💻 Code Examples

> 💡 Requires `langgraph` and a provider package. See [Environment Setup](../00-foundations/06-environment-setup.md). All examples assume your API keys are loaded (e.g. via `python-dotenv`).

### 1. The smallest meaningful graph — no model, just state

Before bringing in an LLM, let's prove the mechanics with pure Python so nothing is hidden. This graph just increments a counter through two nodes.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1) STATE: a plain TypedDict. No reducers → every field OVERWRITES on update.
class State(TypedDict):
    value: int
    log: str

# 2) NODES: each reads state and returns a PARTIAL update (only the keys it changes).
def increment(state: State) -> dict:
    return {"value": state["value"] + 1, "log": "incremented"}

def double(state: State) -> dict:
    return {"value": state["value"] * 2, "log": "doubled"}

# 3) BUILD: wire START → increment → double → END
builder = StateGraph(State)
builder.add_node("increment", increment)
builder.add_node("double", double)
builder.add_edge(START, "increment")
builder.add_edge("increment", "double")
builder.add_edge("double", END)

# 4) COMPILE
graph = builder.compile()

# 5) RUN
result = graph.invoke({"value": 10, "log": ""})
print(result)
# → {'value': 22, 'log': 'doubled'}
# Walkthrough: input value=10 → increment → 11 → double → 22.
# Each node returned ONLY {'value': ..., 'log': ...}; LangGraph merged it into state.
```

The point: **no LLM is required to be a graph.** A graph is a control-flow construct. Nodes are just functions; the model only shows up when a node *chooses* to call one.

### 2. A tiny chatbot graph — one node that calls a model

Now the canonical first LangGraph: a single-node graph whose node calls a chat model. Note the `messages` channel and its `add_messages` reducer.

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

# STATE: the conversation lives in `messages`, which APPENDS (add_messages reducer).
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Pick a model available in YOUR account (swap provider/model freely).
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# NODE: read the running conversation, call the model, return the reply.
# Because of add_messages, returning {"messages": [reply]} APPENDS the reply —
# it does NOT clobber the history.
def chatbot(state: State) -> dict:
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}

# BUILD → COMPILE
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

# RUN
out = graph.invoke({"messages": [HumanMessage("Say hi in exactly three words.")]})
print(out["messages"][-1].content)   # e.g. → "Hi there, friend!"
print(len(out["messages"]))          # → 2  (your HumanMessage + the model's AIMessage)
```

> 🐛 **The #1 beginner bug, avoided.** If `messages` did *not* use `add_messages`, the node's `return {"messages": [reply]}` would **overwrite** the channel — wiping out the user's message and leaving only the reply. The reducer is what makes the conversation *accumulate*. We dig into exactly this in [state & reducers](./05-state-management-and-reducers.md).

### 3. Inspecting structure and streaming

A compiled graph isn't a black box — you can visualize it and watch it run step by step.

```python
# Draw the graph as Mermaid (paste the output into any Mermaid renderer):
print(graph.get_graph().draw_mermaid())

# Stream node-by-node updates instead of waiting for the final result.
# stream_mode="updates" yields {node_name: partial_update} after each node runs.
for step in graph.stream(
    {"messages": [HumanMessage("Name two primary colors.")]},
    stream_mode="updates",
):
    print(step)
# → {'chatbot': {'messages': [AIMessage(content='Red and blue.')]}}
# With one node you get one chunk; multi-node graphs emit one per superstep.
```

*Streaming is one of the capabilities you got "for free" by expressing the app as a graph — the runtime knows the step boundaries, so it can surface progress. We use streaming heavily in [building your first graph](./06-building-your-first-graph.md).*

### 4. Multiple channels, mixed reducers

A realistic state usually mixes an appending channel (messages) with overwriting scalars and a custom-merged list.

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage

class State(TypedDict):
    messages: Annotated[list, add_messages]   # APPEND messages
    visited: Annotated[list[str], operator.add]  # APPEND node names (operator.add concatenates lists)
    turn: int                                  # OVERWRITE (no reducer)

def node_a(state: State) -> dict:
    return {"messages": [AIMessage("from A")], "visited": ["a"], "turn": state["turn"] + 1}

def node_b(state: State) -> dict:
    return {"messages": [AIMessage("from B")], "visited": ["b"], "turn": state["turn"] + 1}

builder = StateGraph(State)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)
graph = builder.compile()

out = graph.invoke({"messages": [HumanMessage("go")], "visited": [], "turn": 0})
print(out["visited"])  # → ['a', 'b']   (appended via operator.add)
print(out["turn"])     # → 2            (overwritten each time: 0→1→2)
print(len(out["messages"]))  # → 3      (human + A + B, appended via add_messages)
```

*This single example previews the whole reducer story: `messages` and `visited` **accumulate**, while `turn` is **replaced**. Same partial-update mechanism; different merge rule per channel.*

## 🌍 Real-World Connection

A customer-support assistant is a textbook `StateGraph`. Its **state** holds the message history (`add_messages`), the resolved customer record, a classification of the request, and a draft reply. A **classify** node tags the ticket; a **retrieve** node pulls relevant docs into state; a **draft** node writes a response; a **conditional edge** routes high-risk actions (refunds, cancellations) to a **human-approval** node before sending. Each node is a small function calling ordinary [LangChain models and tools](../01-langchain-core/), and because the whole flow is a compiled graph, the team gets streaming progress in the UI, a checkpoint after every step (so a crash mid-ticket resumes cleanly), and a `draw_mermaid()` diagram that doubles as living documentation. None of that required leaving the five-move pattern you just learned — they simply added more nodes and a conditional edge. The [AI assistant project](../12-projects/03-ai-assistant.md) builds exactly this.

## ✅ Best Practices
- **Design the state schema first.** Before any node, write the `TypedDict`. Ask: what data must flow, and how should each channel *merge* (append vs overwrite)? The state is your architecture.
- **Keep nodes small and single-purpose.** One node, one responsibility (classify, retrieve, draft). Small nodes are testable, readable, and make the graph diagram meaningful.
- **Return partial updates, never the whole state.** A node should return only the keys it changes — let reducers handle merging.
- **Compile once, reuse the compiled graph.** Build and compile at startup; don't rebuild per request.
- **Use `add_messages` for the conversation channel** so history accumulates correctly.
- **Visualize early and often.** `print(graph.get_graph().draw_mermaid())` catches wiring mistakes faster than reading code.

## ❌ Anti-Patterns
- **Modeling a strictly linear, one-pass flow as a graph.** If there's no loop, no shared mutable state, and no pause, an [LCEL chain](../01-langchain-core/06-chains-and-lcel.md) is simpler. Don't over-engineer.
- **Returning the entire `State` object from a node.** You'll fight the reducers and risk clobbering channels you didn't mean to touch.
- **Mutating the state object in place** (`state["messages"].append(...)`) instead of returning an update. Treat the incoming state as read-only; return a *new* partial dict.
- **Putting all logic in one giant node.** You forfeit branching, parallelism, per-step checkpoints, and a readable diagram — i.e., the entire reason to use LangGraph.
- **Forgetting `START`/`END` edges.** A graph with no entry point won't know where to begin; compilation will complain.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError`: graph must have an entry point | No `add_edge(START, ...)` | Add an edge from `START` to your first node |
| Conversation history disappears between nodes | `messages` channel overwrites instead of appends | Annotate it: `Annotated[list, add_messages]` |
| `KeyError` reading a state field in a node | Field wasn't in the input and has no default | Provide it in the input dict, or read with `state.get("key", default)` |
| Node's update seems ignored | Returned the wrong key name, or returned `None` | Return a `dict` whose keys exactly match the state schema |
| "Graph isn't doing anything in parallel" | Linear edges force sequential supersteps | Use fan-out edges from one node to several (see [edges](./03-edges.md)) |
| Edits to a node don't take effect when running | You're invoking an *old* compiled graph | Re-`compile()` after changing the builder |

## 🛠️ Exercise / Mini-Challenge

1. **Pure-Python pipeline.** Build a `StateGraph` with state `{"text": str, "steps": Annotated[list, operator.add]}` and three nodes: `upper` (uppercases `text`), `reverse` (reverses `text`), and `exclaim` (appends `"!"`). Each node should also append its name to `steps`. Wire `START → upper → reverse → exclaim → END`, compile, and invoke with `{"text": "graph", "steps": []}`. Verify the final `text` and that `steps == ["upper", "reverse", "exclaim"]`.
2. **One-node chatbot.** Recreate example 2 from scratch with a model available in your account. Invoke it, then print `graph.get_graph().draw_mermaid()` and confirm the diagram shows `START → chatbot → END`.
3. **Explain the supersteps.** For your pipeline in #1, state how many supersteps run and why. Then change `reverse` to *also* fan out (you'll learn how in [edges](./03-edges.md)) and predict how the superstep count changes.

> **Solution sketch for #1:** Each node returns e.g. `{"text": state["text"].upper(), "steps": ["upper"]}`. Because `steps` uses `operator.add`, the names concatenate into a list; `text` overwrites each time. Final: `text="GRAPH!"` reversed appropriately, `steps=["upper","reverse","exclaim"]`. Three nodes in a line → three supersteps.

## 🎯 Key Takeaways
- A LangGraph app is a **`StateGraph`**: **nodes** (functions returning partial updates) read from and write to a **shared state**, and **edges** decide what runs next.
- The defining shift from a chain: **nodes communicate through the shared state**, not by passing output directly down a pipe. This decoupling is what enables loops, branching, parallelism, and persistence.
- The lifecycle is **build → compile → run**. Compilation validates the blueprint and yields a **`CompiledStateGraph` (a Runnable)**; compile once, run many.
- The graph executes in **supersteps** (Pregel): each tick **runs** scheduled nodes (parallel if several), **merges** their updates via reducers, then **schedules** the next nodes — repeating until everything reaches `END`.
- Use a **graph** for loops, shared evolving state, or human pauses; use a **chain** for linear one-pass work.

## 🔗 Related Topics
- [Nodes](./02-nodes.md) — the next zoom-in: what a node receives and returns.
- [Edges](./03-edges.md) · [Conditional Edges](./04-conditional-edges.md) — control flow, parallelism, branching, and loops.
- [State Management & Reducers](./05-state-management-and-reducers.md) — how updates merge (the `add_messages`/`operator.add` story).
- [Building Your First Graph](./06-building-your-first-graph.md) — the end-to-end capstone.
- [LangGraph Architecture](../00-foundations/05-langgraph-architecture.md) — the foundations view of these same primitives.
- [Why LangGraph Exists](../00-foundations/03-why-langgraph-exists.md) — chain-vs-graph motivation.
- [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"What is a `StateGraph` made of?"* → A state schema (typed channels), nodes (functions returning partial state updates), and edges (normal + conditional) wired between `START` and `END`.
- *"How do nodes in a graph communicate?"* → Indirectly, through the shared state. A node returns a partial update; the next node reads the merged state. They never call each other directly.
- *"Why is there a separate `compile()` step?"* → To validate the graph structure once and produce an immutable, runnable `CompiledStateGraph` (a Runnable), and to attach the checkpointer/store. You compile once and run many times.
- *"Explain the superstep model."* → Execution proceeds in discrete supersteps; each step runs all scheduled nodes (in parallel if independent), merges their updates via reducers, then schedules the next nodes via outgoing edges — until everything reaches `END`. Checkpoints are saved at superstep boundaries.
- *"When would you choose a chain over a graph?"* → For strictly linear, one-pass work with no loop, no shared mutable state, and no human pause — a chain is simpler and the right tool.

**Further reading:** the [LangGraph low-level concepts / graph API docs](https://langchain-ai.github.io/langgraph/concepts/low_level/), and the foundations lesson [LangGraph Architecture](../00-foundations/05-langgraph-architecture.md).
