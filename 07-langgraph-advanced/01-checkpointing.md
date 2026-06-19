# Checkpointing

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [State Graphs](../06-langgraph-fundamentals/01-state-graphs.md), [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md), [Building Your First Graph](../06-langgraph-fundamentals/06-building-your-first-graph.md)
> **You'll be able to:** make any LangGraph stateful and resumable, inspect and edit its history, and *time-travel* through past executions.

## 📌 What You'll Learn

- What a **checkpoint** is, what it contains, and *when* LangGraph writes one.
- The three built-in checkpointers — `MemorySaver`, `SqliteSaver`, `PostgresSaver` — and when to use each.
- **Threads** and the `thread_id` config that ties checkpoints to a conversation.
- How to read history with `get_state` and `get_state_history`, and edit it with `update_state`.
- **Replay** and **time travel**: re-running from any past checkpoint, and forking alternate timelines.
- Why checkpointing is the single foundation under memory, human-in-the-loop, and fault tolerance.

---

## 🧠 Intuition First (Why This Exists)

Picture a long board game. Without saving, if the power goes out you start over. With a **save point at the end of every turn**, you can quit, come back tomorrow, reload yesterday's position, or even rewind three turns and try a different move.

A LangGraph graph is that board game. Each **super-step** (one tick of execution — see below) is a turn. A **checkpointer** writes a save point after every turn. That one capability is deceptively powerful, because *four* features people usually think of as separate are all just consequences of having save points:

```mermaid
flowchart LR
    CP["💾 Checkpointing<br/>(save state per super-step)"]
    CP --> M["🧠 Memory<br/>resume the same thread later"]
    CP --> H["🙋 Human-in-the-loop<br/>pause at a checkpoint, wait for input"]
    CP --> T["⏪ Time travel<br/>replay / fork from any checkpoint"]
    CP --> F["🛡️ Fault tolerance<br/>resume after a crash"]
    classDef root fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef leaf fill:#e3f2fd,stroke:#1565c0,color:#000
    class CP root
    class M,H,T,F leaf
```

*Notice: there is no separate "memory engine" or "HITL engine." There is one mechanism — saved state — and everything else is built on it.*

**Before checkpointing**, a graph ran top to bottom in one process and forgot everything the moment it returned. A crash meant redoing work (and re-paying for LLM calls). A multi-turn chatbot had to re-send the entire history every call and hold it in app memory. Pausing for human approval was impossible without writing your own state store.

**After checkpointing**, the graph's state lives in durable storage keyed by a thread. The graph becomes a *resumable state machine*.

---

## 🏗️ Mental Model

Think of the persistence layer as three nested concepts:

```mermaid
flowchart TD
    subgraph Backend["Checkpointer backend (Memory / SQLite / Postgres)"]
        subgraph T1["Thread: thread_id = 'user-42-chat'"]
            C0["Checkpoint 0<br/>(initial)"]
            C1["Checkpoint 1<br/>after node A"]
            C2["Checkpoint 2<br/>after node B"]
            C3["Checkpoint 3<br/>after node C ← latest"]
            C0 --> C1 --> C2 --> C3
        end
        subgraph T2["Thread: thread_id = 'user-99-chat'"]
            D0["Checkpoint 0"] --> D1["Checkpoint 1"]
        end
    end
    classDef cp fill:#fff3cd,stroke:#f57f17,color:#000
    class C0,C1,C2,C3,D0,D1 cp
```

- A **checkpointer** is the storage engine.
- A **thread** is one independent conversation/session, identified by a `thread_id` you choose.
- A **checkpoint** is one immutable snapshot of state within a thread. They form an append-only chain; the last one is the "current" state.

When you invoke a graph with a `thread_id`, LangGraph **loads the latest checkpoint** for that thread, runs, and **appends new checkpoints**. Use a *new* `thread_id` to start a fresh conversation; reuse one to continue.

---

## ⚙️ How It Works

### Super-steps: when a checkpoint is written

LangGraph executes in **super-steps** (a concept borrowed from the Pregel model). In one super-step, all nodes that are ready run "together"; their state updates are then applied via reducers. A checkpoint is saved at **super-step boundaries** — *not* mid-node.

```mermaid
sequenceDiagram
    participant App
    participant Graph as Graph runtime
    participant CP as Checkpointer

    App->>Graph: invoke(input, {thread_id})
    Graph->>CP: load latest checkpoint (or empty)
    Note over Graph: super-step 1 — run node A
    Graph->>CP: 💾 write checkpoint 1
    Note over Graph: super-step 2 — run node B
    Graph->>CP: 💾 write checkpoint 2
    Note over Graph: super-step 3 — run node C
    Graph->>CP: 💾 write checkpoint 3
    Graph-->>App: final state
```

*Notice: there is one checkpoint **per super-step**, written at its boundary. This is why **node granularity matters** — a crash resumes from the start of the node that was running, so smaller nodes mean less repeated work. (See [10 · Durable Execution](./10-durable-execution.md).)*

### What a checkpoint contains

A checkpoint (`StateSnapshot`) is more than just your state dict. It captures everything needed to resume exactly:

| Field | What it is |
|---|---|
| `values` | Your current channel/state values (the `TypedDict` you defined). |
| `next` | The tuple of nodes scheduled to run next (empty `()` means finished). |
| `config` | The config locating this checkpoint — `thread_id` **and** a unique `checkpoint_id`. |
| `metadata` | Source (`input`/`loop`/`update`), step number, writes. |
| `created_at` | Timestamp. |
| `parent_config` | Pointer to the previous checkpoint — this is what links the chain. |
| `tasks` | Pending tasks, including any **interrupts** waiting for input. |

### The three built-in checkpointers

```mermaid
flowchart LR
    M["MemorySaver<br/>(in-process dict)"] -->|"prototyping, tests, notebooks"| U1["✅ zero setup<br/>❌ lost on restart"]
    S["SqliteSaver<br/>(single file / :memory:)"] -->|"local apps, single-node"| U2["✅ durable, simple<br/>❌ not for concurrency"]
    P["PostgresSaver<br/>(managed DB)"] -->|"production, multi-node"| U3["✅ concurrent, scalable<br/>✅ the production choice"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class M,S,P a
```

```python
# --- MemorySaver: prototyping / tests (state lives only in RAM) ---
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()

# --- SqliteSaver: a durable single file (great for local apps) ---
# pip install langgraph-checkpoint-sqlite
from langgraph.checkpoint.sqlite import SqliteSaver
# Context-manager form ensures the connection is closed cleanly:
# with SqliteSaver.from_conn_string("checkpoints.sqlite") as checkpointer:
#     graph = builder.compile(checkpointer=checkpointer)

# --- PostgresSaver: production, multi-node, concurrent ---
# pip install langgraph-checkpoint-postgres psycopg
from langgraph.checkpoint.postgres import PostgresSaver
# with PostgresSaver.from_conn_string("postgresql://user:pass@host:5432/db") as cp:
#     cp.setup()                      # creates tables on first use — run once
#     graph = builder.compile(checkpointer=cp)
```

> 🐛 **`SqliteSaver`/`PostgresSaver` are context managers.** `from_conn_string(...)` returns an object you must enter with `with` (or use the async variants `AsyncSqliteSaver` / `AsyncPostgresSaver`). Forgetting `cp.setup()` on Postgres the first time is the most common "table does not exist" error.

### Compile with a checkpointer and pass a `thread_id`

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

class State(TypedDict):
    # add_messages is a reducer: it appends/merges messages instead of overwriting
    messages: Annotated[list, add_messages]

def chat(state: State) -> dict:
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

# 🔑 The ONLY change that makes the graph stateful: pass a checkpointer.
graph = builder.compile(checkpointer=MemorySaver())

# A thread_id makes turns part of ONE conversation:
config = {"configurable": {"thread_id": "user-42"}}

graph.invoke({"messages": [HumanMessage("Hi, I'm Ada.")]}, config)
# Second call on the SAME thread — the model remembers "Ada" because the
# checkpointer reloaded the prior messages. You did NOT resend them.
out = graph.invoke({"messages": [HumanMessage("What's my name?")]}, config)
print(out["messages"][-1].content)   # -> "Your name is Ada."
```

*The same input on a **different** `thread_id` would have no memory of "Ada" — threads are isolated.*

### Inspecting state: `get_state` and `get_state_history`

```python
# Current snapshot for the thread
snap = graph.get_state(config)
print(snap.values["messages"])   # current messages
print(snap.next)                 # () if finished, else nodes scheduled next

# Full history — newest first. Each item is a StateSnapshot with its own
# checkpoint_id (in .config["configurable"]["checkpoint_id"]).
for state in graph.get_state_history(config):
    step = state.metadata.get("step")
    print(step, state.values.get("messages", []), "next:", state.next)
```

`get_state_history` is your audit log and your time-travel index in one.

### Editing state: `update_state`

`update_state` writes a *new* checkpoint that applies an update **through your reducers**, exactly as if a node had returned it. It's how you inject corrections, seed state, or implement human edits.

```python
# Manually append a message (goes through add_messages, so it appends)
graph.update_state(
    config,
    {"messages": [HumanMessage("Actually, call me Dr. Lovelace.")]},
)
# You can also attribute the write to a node with as_node=...
# graph.update_state(config, {...}, as_node="chat")
```

---

## ⏪ Replay & Time Travel

Because every checkpoint has a unique `checkpoint_id` and links to its parent, you can **rewind** to any point and re-run from there.

```mermaid
stateDiagram-v2
    [*] --> C0
    C0 --> C1: node A
    C1 --> C2: node B
    C2 --> C3: node C (latest)

    note right of C2
      Resume from C2 (rewind one step).
      Re-running re-executes node C.
    end note

    C2 --> C4: re-run node C (after update_state) → NEW branch
    C4 --> C5: continues on the fork
    note right of C4
      Editing state at C2 then resuming
      FORKS a new timeline. The original
      C3 still exists — nothing is destroyed.
    end note
```

*Notice: time travel is non-destructive. Forking creates a new chain; the old checkpoints remain for inspection or comparison.*

```python
# 1) Find a past checkpoint you want to return to
history = list(graph.get_state_history(config))
target = history[2]                       # some earlier snapshot
target_cfg = target.config                # contains the checkpoint_id

# 2) REPLAY: pass that checkpoint's config (with input=None) to re-run forward
#    from exactly that point. Steps already completed are replayed from the
#    saved values; only the remaining steps actually re-execute.
graph.invoke(None, target_cfg)

# 3) FORK an alternate timeline: edit state at that checkpoint, then resume.
forked_cfg = graph.update_state(
    target_cfg,
    {"messages": [HumanMessage("Try a different approach.")]},
)
graph.invoke(None, forked_cfg)            # runs forward on the new branch
```

This powers debugging ("what if node C had seen different input?"), human-in-the-loop edits ([09 · Human Approval](./09-human-approval-flows.md)), and A/B exploration of agent decisions.

---

## 🌍 Real-World Connection

A customer-support copilot keeps **one thread per ticket** (`thread_id = ticket_id`). When an agent reopens a ticket days later, `get_state` reloads the full conversation and the model's working notes — no re-ingestion. When the bot proposes a refund, the graph pauses at a checkpoint for human approval. If the worker process is redeployed mid-run, the next request resumes from the last checkpoint instead of re-charging the LLM for everything done so far. And when QA asks "why did the bot say that?", `get_state_history` is the replayable audit trail. All of it is one `checkpointer=PostgresSaver(...)` line plus disciplined `thread_id` usage.

---

## ✅ Best Practices

- **Pick `thread_id` deliberately** and make it meaningful (`user_id:session`, `ticket_id`). It is your conversation key and your isolation boundary.
- **Use `MemorySaver` only for prototypes/tests.** Move to `SqliteSaver` for local single-process apps and `PostgresSaver` for anything multi-node or production.
- **Run `setup()` once** for SQL checkpointers (idempotent) before first use, e.g. in a migration step.
- **Keep nodes reasonably small.** Checkpoints are per super-step, so smaller nodes = finer resume granularity and less repeated work.
- **Treat `get_state_history` as your audit log** — surface it in admin/debug tooling.

## ❌ Anti-Patterns

- ❌ **Manually threading full history into every call** while *also* using a checkpointer — you'll duplicate messages. Let the checkpointer hold history; send only the new input.
- ❌ **Reusing one `thread_id` for every user.** All conversations bleed together and you leak data across tenants.
- ❌ **Storing huge blobs in state** (whole PDFs, base64 images). Every super-step re-serializes state; put big artifacts in object storage and keep a reference.
- ❌ **Compiling with `MemorySaver` in production** and wondering why memory vanishes on deploy.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Graph doesn't remember previous turns | No checkpointer, or a new `thread_id` each call | Compile with a checkpointer; reuse the `thread_id`. |
| `ValueError: Checkpointer requires ... thread_id` | Invoked a checkpointed graph without `configurable.thread_id` | Always pass `{"configurable": {"thread_id": ...}}`. |
| Postgres: relation/table does not exist | `setup()` never ran | Call `checkpointer.setup()` once before use. |
| State persists only within one process run | Using `MemorySaver` | Switch to `SqliteSaver`/`PostgresSaver`. |
| Messages duplicated | Resending full history *and* relying on the checkpointer | Send only new input; let the reducer accumulate. |
| `update_state` seems to overwrite, not append | The channel's reducer is last-value, not `add_messages` | Use the right reducer; remember `update_state` goes *through* reducers. |

## 🛠️ Exercise / Mini-Challenge

1. **Stateful chatbot.** Build the `chat` graph above with `MemorySaver`. Have a 3-turn conversation on `thread_id="A"`, then ask "what did I first say?" Confirm it remembers. Start `thread_id="B"` and confirm it does *not*.
2. **Inspect.** Print `get_state_history` for thread A. Identify the `checkpoint_id` and `step` of each snapshot.
3. **Time travel.** Rewind to the snapshot after turn 1, use `update_state` to inject a different user message, resume with `graph.invoke(None, forked_cfg)`, and observe a forked conversation. *Hint:* the original turn-3 checkpoint still exists in history.
4. **Durability.** Swap `MemorySaver` for `SqliteSaver.from_conn_string("cp.sqlite")` (inside a `with`). Restart your script and confirm thread A's history survived.

## 🎯 Key Takeaways

- **Checkpointing = a save point per super-step.** It is the one mechanism under memory, HITL, time travel, and fault tolerance.
- A **thread** (`thread_id`) is one conversation; a **checkpoint** is one immutable snapshot in that thread's append-only chain.
- A checkpoint stores `values`, `next`, `config` (incl. `checkpoint_id`), `metadata`, and `parent_config`.
- `get_state` / `get_state_history` read; `update_state` writes a new checkpoint *through reducers*.
- **Replay** re-runs from a checkpoint; editing-then-resuming **forks** a new, non-destructive timeline.
- `MemorySaver` → prototype, `SqliteSaver` → local durable, `PostgresSaver` → production.

## 🔗 Related Topics

- ➡️ [02 · Persistence](./02-persistence.md) — backends, serialization, multi-tenant, retention.
- 🧠 [03 · Memory Architectures](./03-memory-architectures.md) — pairing the checkpointer with a long-term Store.
- 🙋 [09 · Human Approval Flows](./09-human-approval-flows.md) — pausing at checkpoints with `interrupt`.
- 🛡️ [10 · Durable Execution](./10-durable-execution.md) — durability modes and idempotent resume.
- ⬅️ [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — how `update_state` applies through reducers.

## 📚 Interview Notes / Further Reading

- **"What is a LangGraph checkpoint and when is it written?"** A snapshot of graph state (`values`, `next`, metadata, parent pointer) written at each **super-step boundary** by the configured checkpointer.
- **"How do you give a chatbot memory in LangGraph?"** Compile with a checkpointer and reuse a `thread_id`; the checkpointer reloads prior state automatically.
- **"How does time travel work?"** Every checkpoint has an id and parent; you can resume from any past checkpoint (replay) or edit it and resume (fork) — non-destructively.
- Docs: [LangGraph Persistence / Checkpointers](https://docs.langchain.com/oss/python/langgraph/persistence).
