# Persistence

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Checkpointing](./01-checkpointing.md), [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md)
> **You'll be able to:** choose and operate the right persistence backend, reason about serialization and schemas, resume cleanly after a crash, and isolate tenants safely.

## 📌 What You'll Learn

- The two layers of persistence: **short-term** (thread/checkpointer) vs **long-term** (`Store`).
- How to **choose a backend** and what it costs operationally.
- **Serialization**, schema evolution, and migrations.
- **Resuming after a crash** — the exact mechanics and what gets re-run.
- **Multi-tenant threading** — isolating users safely.
- **Operational concerns**: retention/TTL, checkpoint size, and growth.

---

## 🧠 Intuition First (Why This Exists)

[Checkpointing](./01-checkpointing.md) gave you save points. **Persistence** is the broader discipline of deciding *where those bytes live, how long they live, who can see them, and how they survive upgrades.* It's the difference between "my notebook remembers within one run" and "my service remembers correctly for ten thousand users across deploys, for as long as the law and the budget allow."

There are two distinct kinds of memory a graph app needs, and conflating them is the #1 architecture mistake:

```mermaid
flowchart TD
    subgraph ST["🧵 Short-term persistence — the Checkpointer"]
        direction LR
        S1["Scope: ONE thread<br/>(one conversation/session)"]
        S2["Lifetime: this task / session"]
        S3["Keyed by: thread_id"]
        S4["Holds: the working state<br/>(messages, scratchpad, next nodes)"]
    end
    subgraph LT["🗄️ Long-term persistence — the Store"]
        direction LR
        L1["Scope: ACROSS threads<br/>(per user / per org)"]
        L2["Lifetime: durable / forever"]
        L3["Keyed by: namespace + key"]
        L4["Holds: facts, preferences,<br/>past episodes, learned procedures"]
    end
    ST -. different jobs .-> LT
    classDef st fill:#fff3cd,stroke:#f57f17,color:#000
    classDef lt fill:#d4f4dd,stroke:#2e7d32,color:#000
    class S1,S2,S3,S4 st
    class L1,L2,L3,L4 lt
```

*Notice: the checkpointer is "what we're doing right now in this conversation"; the Store is "what we know about this user, always." [03 · Memory Architectures](./03-memory-architectures.md) shows how to combine them.*

---

## 🏗️ Mental Model: The Persistence Stack

```mermaid
flowchart TB
    App["Your graph app"]
    App --> CP["Checkpointer (short-term)"]
    App --> ST["Store (long-term)"]
    CP --> B1["MemorySaver · SqliteSaver · PostgresSaver"]
    ST --> B2["InMemoryStore · PostgresStore · (vector-indexed)"]
    B1 --> DB[("Durable storage<br/>file / Postgres")]
    B2 --> DB
    classDef layer fill:#e3f2fd,stroke:#1565c0,color:#000
    class App,CP,ST,B1,B2 layer
```

Both layers ultimately rest on durable storage. In production they usually share one Postgres instance (different tables). You compile the graph with **both**:

```python
graph = builder.compile(
    checkpointer=checkpointer,   # short-term, per-thread
    store=store,                 # long-term, cross-thread
)
```

---

## ⚙️ How It Works

### Choosing a backend

```mermaid
flowchart TD
    Q1{"Need it to survive<br/>process restart?"}
    Q1 -- No --> MEM["MemorySaver<br/>(tests, demos, notebooks)"]
    Q1 -- Yes --> Q2{"Multiple processes /<br/>concurrent writers?"}
    Q2 -- No --> SQL["SqliteSaver<br/>(single-node app, edge, CLI)"]
    Q2 -- Yes --> PG["PostgresSaver<br/>(production, horizontally scaled)"]
    PG --> Q3{"Need semantic<br/>recall of memories?"}
    Q3 -- Yes --> VEC["PostgresStore with<br/>vector index for long-term"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class MEM,SQL,PG,VEC a
```

| Backend | Durable? | Concurrency | Best for | Cost/ops |
|---|---|---|---|---|
| `MemorySaver` | ❌ | single process | tests, prototypes | none |
| `SqliteSaver` | ✅ (file) | single writer | local apps, single node | trivial |
| `PostgresSaver` | ✅ | many readers/writers | production, multi-node | run/operate Postgres |

```python
# Production wiring (sync). Async variants: AsyncPostgresSaver / AsyncPostgresStore.
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

DB = "postgresql://user:pass@db-host:5432/app"

with PostgresSaver.from_conn_string(DB) as checkpointer, \
     PostgresStore.from_conn_string(DB) as store:
    checkpointer.setup()   # idempotent: creates checkpoint tables on first use
    store.setup()          # idempotent: creates store tables
    graph = builder.compile(checkpointer=checkpointer, store=store)
    # ... serve requests ...
```

> 🐛 In a long-lived web server you typically create the connection pool **once at startup** (not per request). Use the async savers with an async pool (e.g. `psycopg_pool.AsyncConnectionPool`) and keep the compiled graph around.

### Serialization

LangGraph serializes your state to store it. By default it uses a JSON-oriented serializer that understands LangChain objects (messages, etc.). The rules of thumb:

- **State should be JSON-serializable-ish.** `TypedDict`s of strings, numbers, lists, dicts, LangChain messages, and Pydantic models serialize cleanly.
- **Avoid putting non-serializable objects in state** — open file handles, DB connections, threads, lambdas. Keep those in module scope, not in state.
- **Large binary data** (images, PDFs) should not live in state. Store them externally and keep a URI/key in state.

```python
# ✅ serializable, compact state
class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    doc_ref: str            # "s3://bucket/key.pdf" — NOT the bytes

# ❌ do not do this
class BadState(TypedDict):
    db_conn: object         # connection — not serializable, ties checkpoint to a process
    pdf_bytes: bytes        # huge; re-serialized every super-step
```

### Schemas & migrations

Two kinds of "schema" matter:

1. **The checkpointer's own tables** — managed by `setup()`. When you upgrade LangGraph, newer versions may add columns/indexes; re-running `setup()` (or the library's migration) handles it. Treat it like any DB migration in your deploy pipeline.
2. **Your state schema** (the `TypedDict`/Pydantic shape). Old checkpoints were written with the old shape. Strategies:
   - **Additive changes are safe** — add an optional key with a default; nodes reading old checkpoints just see it missing.
   - **Renames/removals are breaking** — old threads may fail to resume. Prefer additive evolution; if you must break, version your state or drain/expire old threads first.

> 💡 **Graph structure can change freely.** You can add/remove nodes and edges and existing threads still resume — they use saved state and run whatever graph you compile now. The strict-determinism caveat applies only to `@task`/`interrupt` order inside the functional API (see [10 · Durable Execution](./10-durable-execution.md)).

### Resuming after a crash

This is the payoff. A checkpointed graph is a resumable state machine: on restart, point at the same `thread_id` and invoke with `None` input to continue.

```mermaid
sequenceDiagram
    participant Client
    participant W1 as Worker (process #1)
    participant CP as Checkpointer (Postgres)
    participant W2 as Worker (process #2)

    Client->>W1: invoke(input, {thread_id: T})
    W1->>CP: 💾 checkpoint after node A
    W1->>CP: 💾 checkpoint after node B
    Note over W1: 💥 crash during node C
    Note over CP: latest durable checkpoint = after B
    Client->>W2: invoke(None, {thread_id: T})  (retry / new worker)
    W2->>CP: load latest checkpoint (after B)
    Note over W2: re-runs node C from its start
    W2->>CP: 💾 checkpoint after C
    W2-->>Client: final state
```

*Notice: work up to node B is **not** repeated. Node C re-runs from the start because checkpoints are per super-step, not mid-node — which is exactly why **node side effects must be idempotent** (covered in [10](./10-durable-execution.md)). The durability of "after B" depends on the `durability` mode; the default `async` writes in the background, `sync` writes before the next step.*

### Multi-tenant threading

Isolation is achieved entirely through how you choose keys:

```mermaid
flowchart LR
    subgraph Tenants
        U1["Tenant A · user 7"]
        U2["Tenant A · user 9"]
        U3["Tenant B · user 7"]
    end
    U1 --> T1["thread_id = 'A:7:sess-1'"]
    U2 --> T2["thread_id = 'A:9:sess-1'"]
    U3 --> T3["thread_id = 'B:7:sess-1'"]
    T1 --> CP[("Checkpointer")]
    T2 --> CP
    T3 --> CP
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class U1,U2,U3,T1,T2,T3 a
```

- **Namespace `thread_id`** with tenant + user + session so threads can never collide.
- For the **Store**, namespace by tenant/user too (e.g. `(tenant_id, user_id, "memories")`).
- **Enforce authorization at the app layer**: never let a request read a `thread_id` it doesn't own. The checkpointer does not authorize for you. On LangGraph Platform you can use custom auth to scope resources.

### Operational concerns: retention & size

Checkpoints accumulate — every super-step of every thread. Left unbounded, storage grows forever.

| Concern | What happens | What to do |
|---|---|---|
| **Growth** | Tables grow with traffic × steps | Set TTL/retention; archive cold threads |
| **Retention** | Old conversations linger (cost + privacy/GDPR) | Configure checkpoint TTL (e.g. delete after 30 days); offer user delete |
| **Checkpoint size** | Big state = slow writes, big rows | Keep state lean; reference large artifacts externally |
| **Hot threads** | Very long conversations bloat | Summarize/trim message history in a node; offload to long-term Store |

On **LangGraph Platform**, checkpoint and store TTLs are configured declaratively in `langgraph.json` (e.g. `checkpointer.ttl.default_ttl` in minutes with a `delete` strategy; `store.ttl` for memories). Self-hosted, you implement retention as a scheduled cleanup job against the checkpoint tables.

---

## 💻 Code Example: A Production-Flavored Setup

```python
import os
from contextlib import ExitStack
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str

def build_app():
    db = os.environ["DATABASE_URL"]
    stack = ExitStack()
    checkpointer = stack.enter_context(PostgresSaver.from_conn_string(db))
    store = stack.enter_context(PostgresStore.from_conn_string(db))
    checkpointer.setup()      # run-once, idempotent
    store.setup()

    builder = StateGraph(State)
    # ... add nodes/edges ...
    graph = builder.compile(checkpointer=checkpointer, store=store)
    return graph, stack       # keep `stack` alive for the server's lifetime

# Per request — isolate by tenant + user + session:
def thread_config(tenant, user, session):
    return {"configurable": {"thread_id": f"{tenant}:{user}:{session}"}}
```

---

## 🌍 Real-World Connection

A SaaS writing assistant runs one Postgres instance holding both checkpoints and the long-term store. Each customer org is a tenant; `thread_id` is `org:user:doc`. Checkpoints have a 30-day TTL (drafts are ephemeral), while the long-term store keeps each user's tone/style preferences indefinitely. When a deploy rolls pods, in-flight document sessions resume from their last checkpoint instead of losing the user's place. A nightly job archives threads older than 90 days to cold storage for compliance, then deletes them from the hot tables.

## ✅ Best Practices

- **Separate short-term and long-term** explicitly: checkpointer for the session, Store for durable knowledge.
- **Create connection pools once** at startup; reuse the compiled graph.
- **Namespace keys** (`thread_id`, store namespaces) by tenant/user to guarantee isolation.
- **Keep state lean and JSON-friendly**; reference large blobs externally.
- **Plan retention from day one** — TTLs, archival, and a user-facing delete path.
- **Treat `setup()`/schema changes as migrations** in your deploy pipeline.

## ❌ Anti-Patterns

- ❌ Using the **checkpointer as long-term memory** (cross-session facts belong in the Store).
- ❌ **Per-request DB connections** for the checkpointer — exhausts the pool under load.
- ❌ **Shared/guessable `thread_id`s** — cross-tenant data leakage.
- ❌ **Unbounded retention** — cost balloons and you violate data-deletion obligations.
- ❌ Putting **non-serializable objects** (connections, handles) in state.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `TypeError: object is not serializable` | Non-serializable value in state | Remove it from state; keep references only |
| Resume fails on old threads after a deploy | Breaking state-schema change | Make changes additive; version state; drain old threads |
| DB connection exhaustion under load | New connection per request | Use a pool created once at startup |
| Storage grows without bound | No retention policy | Configure TTL/archival/cleanup |
| Cross-user data appears in a thread | Reused or unscoped `thread_id` | Namespace `thread_id` per tenant+user; authorize at app layer |
| Slow checkpoint writes | Bloated state (large blobs) | Trim/summarize; offload artifacts |

## 🛠️ Exercise / Mini-Challenge

1. **Backend swap.** Take the chatbot from [01](./01-checkpointing.md). Run it with `MemorySaver`, then `SqliteSaver` (a file), then (if available) `PostgresSaver`. Restart between runs and observe which survive.
2. **Multi-tenant.** Build a `thread_config(tenant, user, session)` helper. Show that `A:7:s1` and `B:7:s1` are fully isolated.
3. **Schema evolution.** Add an optional `locale: str` key to state with a default. Resume an *old* thread created before the field existed and confirm it still works.
4. **Retention.** Sketch (pseudocode or SQL) a cleanup job that deletes checkpoints older than 30 days. What index would make it efficient?

## 🎯 Key Takeaways

- Persistence has **two layers**: short-term (checkpointer, per-thread) and long-term (Store, cross-thread). Don't conflate them.
- Choose the backend by **durability + concurrency**: Memory → Sqlite → Postgres.
- **Keep state serializable and lean**; reference big artifacts externally.
- **Crash recovery** is built in: resume the same `thread_id`; only the in-progress node re-runs (so make side effects idempotent).
- **Isolate tenants** via namespaced keys + app-layer authorization.
- **Plan retention** (TTL/archival/delete) from the start — cost and compliance depend on it.

## 🔗 Related Topics

- ⬅️ [01 · Checkpointing](./01-checkpointing.md) — the mechanism this lesson operationalizes.
- ➡️ [03 · Memory Architectures](./03-memory-architectures.md) — combining checkpointer + Store into a memory system.
- 🛡️ [10 · Durable Execution](./10-durable-execution.md) — durability modes & idempotent resume.
- 🏭 [11 · Production](../11-production/) — deployment, scaling, security of the storage layer.

## 📚 Interview Notes / Further Reading

- **"Short-term vs long-term persistence in LangGraph?"** Checkpointer = thread-scoped working state; Store = cross-thread durable knowledge keyed by namespace.
- **"How does a graph recover from a crash?"** Resume the same `thread_id`; it reloads the last checkpoint and re-runs the interrupted node — hence idempotency matters.
- **"How do you isolate tenants?"** Namespace `thread_id`/store keys per tenant+user and authorize at the application layer.
- Docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence), [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers).
