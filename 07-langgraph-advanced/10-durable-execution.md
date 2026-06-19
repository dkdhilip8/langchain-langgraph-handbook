# Durable Execution

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Checkpointing](./01-checkpointing.md), [Persistence](./02-persistence.md), [Workflow Orchestration](./04-workflow-orchestration.md)
> **You'll be able to:** build graphs that survive crashes and restarts, reason about exactly-once-*ish* semantics and idempotency, choose the right `durability` mode, and safely handle non-deterministic side effects.

## 📌 What You'll Learn

- What **durable execution** means and why agentic workflows need it.
- The **replay model**: what re-runs on resume, and why "exactly-once" is really "exactly-once-*ish*."
- **Idempotency** — the contract that makes replay safe — and how to design for it.
- The three **`durability` modes** (`exit` / `async` / `sync`) and their performance/safety trade-offs.
- Handling **non-deterministic side effects** by wrapping them in `@task`.
- **Retries vs replays** — two different recovery mechanisms.

---

## 🧠 Intuition First (Why This Exists)

An LLM agent isn't a 200ms request. It's a long sequence of expensive, side-effecting steps: call a model ($), hit a tool/API, write a row, call the model again. Across minutes, *something will fail* — a network blip, a rate limit, a pod eviction, a deploy. Without durability, a failure on step 8 means redoing steps 1–7: re-paying for tokens, re-sending emails, re-charging cards.

**Durable execution** means the workflow can be **interrupted at any point and resume from where it left off**, as if the interruption never happened. The engine for this is checkpointing ([01](./01-checkpointing.md)): state is saved at each super-step, so on resume the graph reloads the last good checkpoint and continues.

```mermaid
flowchart LR
    subgraph No["❌ Without durability"]
        n1["step1 $"] --> n2["step2 $"] --> n3["step3 💥"]
        n3 -->|retry| n1
    end
    subgraph Yes["✅ With durability"]
        y1["step1 $ ✓saved"] --> y2["step2 $ ✓saved"] --> y3["step3 💥"]
        y3 -->|resume| y3b["step3 (only this re-runs)"]
    end
    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    class n1,n2,n3 bad
    class y1,y2,y3,y3b good
```

*Notice: durability turns "redo everything" into "redo only the in-flight step." That step still re-runs — which is the crux of the idempotency requirement below.*

---

## 🏗️ Mental Model: The Replay Model

LangGraph saves checkpoints **at super-step boundaries, not mid-node**. So on resume, the **node that was running re-executes from the start of its function**. Everything before that node is restored from saved state and *not* recomputed.

```mermaid
stateDiagram-v2
    [*] --> A
    A --> B: ✓ checkpoint
    B --> C: ✓ checkpoint
    C --> Crash: 💥 mid-C
    Crash --> ResumeC: reload checkpoint(after B)
    ResumeC --> C2: re-run C from start
    C2 --> D: ✓ checkpoint
    D --> [*]
    note right of ResumeC
      State up to B is restored, not recomputed.
      Node C runs AGAIN from its first line.
    end note
```

This is why LangGraph offers **exactly-once-*ish*** semantics, not strict exactly-once:

- **State transitions** are effectively exactly-once — the checkpoint records the committed result of each super-step.
- **Side effects inside a node** (DB writes, emails, API calls, payments) may run **more than once**, because the node can re-execute on resume.

The bridge between "may run twice" and "behaves as if once" is **idempotency**.

---

## ⚙️ How It Works

### Idempotency: the contract that makes replay safe

A node's side effects should be **idempotent**: running them twice produces the same result as running them once.

```mermaid
flowchart TD
    N["node re-runs on resume"]
    N --> Q{"is the side effect<br/>idempotent?"}
    Q -- Yes --> OK["✅ safe: no duplicate row,<br/>no double email, no double charge"]
    Q -- No --> BAD["❌ duplicate inserts,<br/>double charges, double sends"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class N,Q a
```

Techniques:

```python
# ❌ Non-idempotent: re-running inserts a duplicate row / sends a 2nd email
def charge_node(state):
    db.insert("charges", amount=state["amount"])          # duplicate on replay!
    email.send(state["user"], "Receipt")                   # second receipt on replay!
    return {"charged": True}

# ✅ Idempotent: an idempotency key makes the effect safe to repeat
def charge_node(state):
    key = state["request_id"]                              # stable, deterministic key
    # Upsert / conditional: the provider de-dupes on the key
    payments.charge(amount=state["amount"], idempotency_key=key)
    db.execute(
        "INSERT INTO charges(id, amount) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
        (key, state["amount"]),
    )
    return {"charged": True}
```

Rules of thumb:
- Use **idempotency keys** (Stripe-style) for external mutations.
- Use **upserts / `ON CONFLICT DO NOTHING`** for DB writes.
- **Read-before-write** when no natural key exists.
- Prefer **smaller nodes** so less re-runs and the idempotent surface is smaller.

### Durability modes — tuning the safety/perf dial

When you run a graph you can choose *when* checkpoints are written:

```mermaid
flowchart LR
    EX["exit<br/>persist only at the end<br/>(success/error/interrupt)"]
    AS["async (default)<br/>persist in background<br/>while next step runs"]
    SY["sync<br/>persist BEFORE next step starts"]
    EX -->|"fastest · least safe"| AS -->|"balanced"| SY
    SY -->|"safest · slowest"| done["highest durability"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class EX,AS,SY,done a
```

| Mode | When it writes | Crash mid-run? | Use when |
|---|---|---|---|
| `"exit"` | only when execution exits (done/error/interrupt) | ❌ intermediate state lost | long graphs where intra-run crash recovery doesn't matter; max throughput |
| `"async"` *(default)* | asynchronously while the next step runs | ⚠️ small window if it crashes *during* the write | the default — good durability, minimal perf hit |
| `"sync"` | synchronously **before** the next step starts | ✅ every step is committed | high-stakes flows where you must never lose a step |

```python
# Set per run on any execution method (invoke/stream/...).
graph.invoke(input, config, durability="sync")     # safest
graph.stream(input, config, durability="async")    # default
graph.invoke(input, config, durability="exit")     # fastest
```

> 💡 More nodes does **not** mean slower: with the default `async` mode, checkpoints are written in the background, so you get frequent save points with minimal overhead. Switch to `sync` only where a lost step is unacceptable, or `exit` for throughput-critical long runs.

### Non-deterministic side effects → wrap in `@task`

On resume, a graph **replays**. If a node (or a functional-API `@entrypoint` body) calls something non-deterministic — `time.time()`, `random`, `uuid4()`, a network call — replay can produce a *different* value than the first run, corrupting control flow or matching the wrong cached result.

The fix: encapsulate the non-determinism in a **`@task`**. LangGraph **caches each task's result** in the checkpoint, so on replay the *same* value comes back instead of being recomputed.

```mermaid
flowchart LR
    subgraph Bad["❌ inline nondeterminism"]
        b1["rand() → 5"] --> b2["interrupt"] --> b3["resume: rand() → 7 (!)"]
    end
    subgraph Good["✅ wrapped in @task"]
        g1["task rand() → 5 (cached)"] --> g2["interrupt"] --> g3["resume: returns 5 (cached)"]
    end
    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    class b1,b2,b3 bad
    class g1,g2,g3 good
```

```python
import uuid, time
from langgraph.func import entrypoint, task
from langgraph.checkpoint.memory import MemorySaver

@task
def new_request_id() -> str:        # cached → same id on replay
    return str(uuid.uuid4())

@task
def now() -> float:                 # cached → same timestamp on replay
    return time.time()

@task
def call_external_api(payload: dict) -> dict:
    return external.post(payload)   # result cached; not repeated on replay

@entrypoint(checkpointer=MemorySaver())
def workflow(inp: dict) -> dict:
    rid = new_request_id().result()           # deterministic on resume
    started = now().result()
    result = call_external_api({**inp, "rid": rid}).result()
    return {"rid": rid, "started": started, "result": result}
```

> 🐛 **Determinism rule (functional API):** an `@entrypoint` compiles to one node that replays from the top. Don't **add, remove, or reorder** `@task`/`interrupt` calls *before* the resume point of an in-flight run — LangGraph matches cached results to calls by position. Wrap new logic in a *new* task, drain in-flight runs, or route new threads to a new entrypoint. Plain Graph API nodes are looser: they re-run wholesale, so you only need idempotency, not stable task order — unless a node itself uses `@task`/`interrupt`.

### Retries vs replays — two different mechanisms

These are often confused. They solve different problems and compose.

```mermaid
flowchart TB
    F["a node fails (transient: 429, timeout)"]
    F --> RP{"transient & in same run?"}
    RP -- "RetryPolicy on the node" --> RT["🔁 RETRY: re-attempt the node\nimmediately, with backoff,\nwithin the same execution"]
    RP -- "process crashed / pod died" --> RE["⏪ REPLAY: resume the thread later\nfrom the last checkpoint\n(new process)"]
    RT --> ok["state advances"]
    RE --> ok
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class F,RP,RT,RE,ok a
```

| | **Retry** | **Replay (resume)** |
|---|---|---|
| Trigger | a node raised a (retryable) error | process restart / explicit resume |
| Scope | re-runs that node now | reloads thread, re-runs the in-flight node |
| Configured by | `RetryPolicy` per node | the checkpointer + re-invoking with same `thread_id` |
| For | transient flakiness | crash/restart durability |

```python
from langgraph.types import RetryPolicy

builder.add_node(
    "call_api",
    call_api,
    retry_policy=RetryPolicy(max_attempts=3, backoff_factor=2.0),  # transient errors
)
# Both rely on idempotency: a retried/replayed node may repeat side effects.
```

*Deep-dive on retry tuning lives in [05 · Retry Loops](./05-retry-loops.md).*

---

## 💻 End-to-End: A Crash-Safe Payment Step

```mermaid
sequenceDiagram
    participant Client
    participant G as Graph
    participant CP as Checkpointer
    participant Pay as Payment API

    Client->>G: invoke(order, {thread_id}, durability="sync")
    G->>CP: 💾 after validate
    G->>Pay: charge(idempotency_key=order_id)
    Pay-->>G: ok (charge #abc)
    Note over G: 💥 crash before checkpoint of "charge" node
    Client->>G: invoke(None, {thread_id})  (resume)
    G->>CP: reload (last checkpoint = after validate)
    G->>Pay: charge(idempotency_key=order_id)   (re-run!)
    Pay-->>G: ok — SAME charge #abc (deduped by key)
    G->>CP: 💾 after charge
    G-->>Client: receipt
```

*Even though the charge node re-ran, the idempotency key meant the customer was charged exactly once. Durability + idempotency together deliver exactly-once-*ish* behavior.*

## 🌍 Real-World Connection

An onboarding workflow provisions a cloud account: create user → allocate resources → send welcome email → bill. It runs with `durability="sync"` because each step is expensive and externally visible. Every external call carries an idempotency key derived from the (deterministic) request id. When a deploy evicts the pod between "allocate resources" and "send email," the workflow resumes on a new pod: it re-runs the "allocate" node, but the cloud provider dedupes on the key, so no second VM is created; then it continues to email and billing. The customer sees one clean onboarding despite an infrastructure failure mid-flight.

## ✅ Best Practices

- **Make every node side-effect idempotent** (keys, upserts, read-before-write). Assume any node can run twice.
- **Wrap non-determinism** (time, randomness, ids, network) in `@task` so replay returns cached values.
- **Pick the durability mode deliberately:** `sync` for high-stakes irreversible effects, `async` (default) for most, `exit` for throughput-critical long runs.
- **Keep nodes small** to shrink the replay/idempotency surface.
- **Use `RetryPolicy` for transient errors** and rely on checkpoint resume for crashes — they're complementary.
- **Derive idempotency keys deterministically** (request id, content hash) — not from `uuid4()` inside the node.

## ❌ Anti-Patterns

- ❌ Non-idempotent writes/charges/emails in a node ("it only runs once" — it doesn't on resume).
- ❌ `time.time()` / `random` / `uuid4()` **inline** in an entrypoint or in a node that uses `@task`/`interrupt`.
- ❌ Reordering/adding `@task` calls before the resume point of in-flight functional-API runs.
- ❌ Using `durability="exit"` for a flow with irreversible mid-run side effects.
- ❌ Treating retries as a substitute for crash durability (or vice-versa).

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Duplicate rows / double emails after a restart | Non-idempotent node side effect re-ran on replay | Idempotency keys, upserts, `ON CONFLICT DO NOTHING` |
| Different result each resume | Inline non-determinism | Wrap in `@task` (cached on replay) |
| Functional-API resume returns wrong values | `@task`/`interrupt` order changed before resume point | Don't reorder; add new tasks at the end; drain old runs |
| Lost work after pod eviction | `durability="exit"` (or crash during async write) | Use `sync` for critical steps |
| Node never stops retrying | RetryPolicy retries a non-transient error | Restrict retried exception types; cap `max_attempts` |
| Charge happened twice | Idempotency key generated *inside* the node (`uuid4`) | Derive the key deterministically from input |

## 🛠️ Exercise / Mini-Challenge

1. **Prove replay.** Build a 3-node graph where node 2 raises an exception *the first time* (use a module counter). Run with a checkpointer, catch the error, re-invoke with `None`. Confirm node 1 did **not** re-run but node 2 did.
2. **Idempotency.** Add a `charge` node that appends to a list. Show it duplicates on resume; then add an idempotency key and show it doesn't.
3. **Determinism.** In a functional-API entrypoint, generate an id with inline `uuid4()` across an `interrupt`; observe it change on resume. Wrap it in `@task`; observe it stay stable.
4. **Modes.** Run the same graph with `durability="exit"`, `"async"`, `"sync"`. Kill the process mid-run for each and compare how much resumes.

## 🎯 Key Takeaways

- **Durable execution** = interrupt anywhere, resume from the last checkpoint — powered by checkpointing.
- Semantics are **exactly-once-*ish***: state transitions are committed once, but **node side effects can repeat on resume**.
- **Idempotency** (keys, upserts, read-before-write) is the contract that makes replay safe.
- **`durability` modes**: `exit` (fast/risky) → `async` (default) → `sync` (safe/slow).
- **Wrap non-determinism in `@task`** so replay returns cached values; keep `@task`/`interrupt` order stable in the functional API.
- **Retry** (transient errors, same run) and **replay** (crash recovery, later run) are complementary.

## 🔗 Related Topics

- ⬅️ [01 · Checkpointing](./01-checkpointing.md) · [02 · Persistence](./02-persistence.md)
- 🔁 [05 · Retry Loops](./05-retry-loops.md) — tuning `RetryPolicy` and backoff.
- ⏳ [11 · Long-Running Workflows](./11-long-running-workflows.md) — durability over hours/days.
- 🧩 [04 · Workflow Orchestration](./04-workflow-orchestration.md) — the functional API and `@task`.
- 🏭 [12 · Production Graph Architectures](./12-production-graph-architectures.md) — where this lands in production.

## 📚 Interview Notes / Further Reading

- **"Does LangGraph give exactly-once execution?"** Exactly-once-*ish*: committed state transitions are once, but node side effects can re-run on resume — so design idempotent effects.
- **"What re-runs after a crash?"** The node that was in flight (checkpoints are per super-step), not the steps before it.
- **"What do the durability modes do?"** `exit`/`async`/`sync` control when checkpoints are written, trading performance for crash-safety.
- **"Why wrap non-determinism in a task?"** So replay returns the cached value instead of recomputing a different one.
- Docs: [Durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution), [Functional API determinism](https://docs.langchain.com/oss/python/langgraph/functional-api#determinism).
