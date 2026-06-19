# Long-Running Workflows

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Durable Execution](./10-durable-execution.md), [Human Approval Flows](./09-human-approval-flows.md), [Persistence](./02-persistence.md)
> **You'll be able to:** design workflows that run for minutes, hours, or days — pausing, waiting on external events, surviving restarts, and resuming on a signal — and place them on the LangGraph Platform conceptually.

## 📌 What You'll Learn

- Why "long-running" breaks the request/response model and what replaces it.
- **Background runs** — kicking off work that outlives the HTTP request.
- **Pausing & resuming** over long spans (minutes → days) with checkpoints and `interrupt`.
- **Waiting on external events / webhooks**, and **polling vs callbacks**.
- **Human approval over long spans** — keeping a thread parked safely.
- The **LangGraph Platform / Server** angle: assistants, runs, crons (conceptual).

---

## 🧠 Intuition First (Why This Exists)

Most web code assumes: request comes in, you compute, you respond — all in one process, in under a few seconds. Agentic and human-gated workflows shatter that assumption:

- A research agent runs **40 minutes** across dozens of tool calls.
- A contract review **waits 3 days** for a lawyer to approve.
- A data pipeline **polls** an external job that finishes "sometime tonight."
- A reminder workflow **wakes up next Tuesday**.

You cannot hold an HTTP connection (or a process, or RAM) open for days. The work must become **a durable, parkable state machine** that lives in storage, not in a process. That's exactly what checkpointing ([01](./01-checkpointing.md)) + durable execution ([10](./10-durable-execution.md)) give you: a workflow you can **start, walk away from, and resume on a signal** — possibly on a different machine, possibly much later.

```mermaid
flowchart LR
    subgraph Short["⚡ Short request"]
        s1["request"] --> s2["compute"] --> s3["respond"]
    end
    subgraph Long["🐢 Long-running"]
        l1["start (background)"] --> l2["run a while"]
        l2 --> l3["⏸️ park at checkpoint<br/>(wait: human / event / time)"]
        l3 -. signal arrives .-> l4["resume"]
        l4 --> l5["...repeat / finish"]
    end
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class s1,s2,s3,l1,l2,l3,l4,l5 a
```

*Notice: the long-running workflow spends most of its life **parked in storage**, consuming no compute, waiting for a signal to resume.*

---

## 🏗️ Mental Model: The Long-Running Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Queued
    Queued --> Running: worker picks up
    Running --> Interrupted: interrupt() / awaiting input
    Running --> Waiting: awaiting external event
    Running --> Failed: error (retry/replay later)
    Interrupted --> Running: Command(resume=...)
    Waiting --> Running: webhook / poll completes
    Failed --> Running: resume same thread_id
    Running --> Done
    Done --> [*]

    note right of Interrupted
      State is checkpointed.
      Nothing runs while parked.
    end note
    note right of Waiting
      External world must call back
      (or we poll) to wake it.
    end note
```

Every "parked" state corresponds to a **durable checkpoint**. Resuming = re-invoking the same `thread_id` (with a `Command(resume=...)` for interrupts, or with `None`/new input to continue).

---

## ⚙️ How It Works

### 1. Background runs — decouple the work from the request

The caller should *start* the run and get an id back immediately, then check on it or be notified — not block.

```mermaid
sequenceDiagram
    participant Client
    participant API as Your API / LangGraph Server
    participant Q as Queue / worker
    participant CP as Checkpointer

    Client->>API: POST /start (input)
    API->>Q: enqueue run(thread_id)
    API-->>Client: 202 Accepted {thread_id}
    Note over Q: worker runs in background
    Q->>CP: 💾 checkpoints as it goes
    Client->>API: GET /status?thread_id (poll)
    API->>CP: get_state(thread_id)
    API-->>Client: {status, partial output}
```

Self-hosted, you put a queue (Celery/RQ/Arq/SQS) in front of workers that call `graph.invoke(...)`/`astream(...)`. On **LangGraph Platform**, this is built in: `POST /runs` creates a **background run** and returns immediately; the server persists everything and exposes status/stream endpoints. (The Platform run API even accepts a `durability` mode and an `after_seconds` to *schedule* a future start.)

```python
# Conceptual: start in the background, return a handle, resume later.
config = {"configurable": {"thread_id": "review-7842"}}

# Kick off (in a worker). astream lets you persist progress as it runs.
async def run_in_background(graph, payload, config):
    async for _ in graph.astream(payload, config, stream_mode="values"):
        pass   # progress is checkpointed; client polls/streams separately

# Later — anywhere, any process — inspect or resume by thread_id:
snapshot = graph.get_state(config)        # where is it now?
```

### 2. Pausing & resuming with `interrupt` (the long-span pause)

`interrupt()` ([09 · Human Approval](./09-human-approval-flows.md)) is the primary "park here until a value arrives" primitive. The graph stops, the checkpoint records the pending interrupt, and **the process is free** — nothing is held open. Hours or days later you resume with `Command(resume=value)`.

```python
from langgraph.types import interrupt, Command

def await_legal_approval(state: dict) -> dict:
    # Parks the thread. Could resume in 5 minutes or 5 days — identical code.
    decision = interrupt({"contract": state["contract_id"], "ask": "approve?"})
    return {"approved": decision == "approve"}

# ... days later, from a webhook handler that the lawyer's action triggered:
graph.invoke(Command(resume="approve"), {"configurable": {"thread_id": "review-7842"}})
```

*The same mechanism that powers a 5-second HITL prompt powers a 5-day approval — because "parked" just means "a checkpoint with a pending interrupt."*

### 3. Waiting on external events / webhooks

Two ways to wait for the outside world:

```mermaid
flowchart TB
    subgraph Poll["Polling (you ask repeatedly)"]
        p1["node kicks off external job"] --> p2["return job_id, end run"]
        p2 --> p3["cron/worker polls: done?"]
        p3 -->|no| p3
        p3 -->|yes| p4["resume thread with result"]
    end
    subgraph CB["Callback / webhook (it tells you)"]
        c1["node kicks off external job"] --> c2["interrupt / park"]
        c2 --> c3["external system calls our webhook"]
        c3 --> c4["handler resumes thread with payload"]
    end
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class p1,p2,p3,p4,c1,c2,c3,c4 a
```

| | **Polling** | **Callback / Webhook** |
|---|---|---|
| Who initiates resume | you (a cron/worker checks status) | the external system (calls your endpoint) |
| Latency | bounded by poll interval | near-instant |
| Cost | wasted checks | none until event |
| Reliability | simple; you control retries | needs a reachable, idempotent endpoint |
| Use when | external system has *no* callback | webhooks available (Stripe, GitHub, etc.) |

**Webhook resume pattern** (most efficient): the node parks via `interrupt`; when the event fires, your webhook handler looks up the `thread_id` and calls `graph.invoke(Command(resume=event_payload), config)`. On LangGraph Platform you can also pass a `webhook` URL when creating a run so the Platform calls you when the run finishes.

> 🐛 **Webhook handlers must be idempotent.** Providers retry webhooks; resuming the same thread twice must be safe (the second resume after completion should be a no-op or guarded). See idempotency in [10](./10-durable-execution.md).

### 4. Human approval over long spans

A parked-for-days approval is just an interrupt that you surface in a UI and resume from an action handler.

```mermaid
sequenceDiagram
    participant G as Graph
    participant CP as Checkpointer
    participant UI as Approval inbox
    participant H as Human (later)

    G->>CP: interrupt → 💾 parked (pending approval)
    Note over G: process exits; nothing running
    UI->>CP: list threads with pending interrupts
    H->>UI: clicks "Approve" (3 days later)
    UI->>G: invoke(Command(resume="approve"), {thread_id})
    G->>CP: resume → continue → 💾
```

Operational must-haves for long human waits: a **queryable list of pending approvals** (scan `get_state` per thread, or use a DB index/Platform thread search), **reminders/escalation** (a cron that nudges or auto-rejects after N days), and **idempotent resume**.

### 5. The LangGraph Platform / Server angle (conceptual)

Building all of the above yourself — queue, persistence, status API, streaming, scheduling, retries — is real work. **LangGraph Platform / Server** provides it as managed infrastructure:

```mermaid
flowchart TB
    subgraph Platform["LangGraph Server / Platform"]
        AsstA["Assistant<br/>(a graph + config/version)"]
        Runs["Runs API<br/>background · stream · wait · schedule"]
        Threads["Threads + checkpointer (durable)"]
        Store["Long-term Store (DB-backed)"]
        Crons["Crons<br/>(scheduled recurring runs)"]
    end
    Client["Client / app"] --> Runs
    Runs --> AsstA --> Threads
    AsstA --> Store
    Crons --> Runs
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class AsstA,Runs,Threads,Store,Crons,Client a
```

- **Assistants** — a deployed graph plus a named configuration/version you can invoke.
- **Runs** — start as **background** (`POST /runs`), **streaming** (`/runs/stream`), or **wait** (`/runs/wait`); pass `Command(resume=...)`, a `webhook`, `after_seconds` to schedule, and a `durability` mode. Disconnect behavior (`cancel`/`continue`) is configurable.
- **Threads** — durable conversation state with the checkpointer managed for you; thread search to find pending interrupts.
- **Crons** — recurring scheduled runs (e.g. "every morning, run the briefing agent on each user's thread").

You can adopt these incrementally: keep your graph code identical and let the Platform handle the long-running plumbing, or self-host the open-source server.

---

## 🌍 Real-World Connection

A procurement copilot drafts a purchase order, then must wait for (a) a manager approval and (b) a vendor's external quote system. It `interrupt`s for the manager (parked, possibly for days) and kicks off the vendor job, parking again until the vendor's **webhook** fires. Both resumes land on the same thread. A nightly **cron** scans threads parked > 48h and pings approvers. Because every wait is just a durable checkpoint, the workflow consumes zero compute while idle, survives multiple deploys, and resumes exactly where it left off — whether that's 10 minutes or 10 days later. Running on LangGraph Platform, the team wrote none of the queue/status/scheduling code.

## ✅ Best Practices

- **Never block a request on a long run.** Start it in the background, return a handle, and poll/stream/notify.
- **Model every wait as a checkpoint** (`interrupt` or "kick off + park"), so idle workflows cost nothing.
- **Prefer webhooks over polling** when available; fall back to bounded-interval polling otherwise.
- **Make resume idempotent** — webhooks and retries can fire twice.
- **Add timeouts/escalation** for human waits (reminders, auto-reject after N days).
- **Use a durable backend** (`PostgresSaver`) — long waits *will* cross restarts and deploys.
- **Externalize discovery of parked work** (thread search / a pending-approvals table).

## ❌ Anti-Patterns

- ❌ `sleep()`-ing or busy-waiting inside a node to "wait" for an event — pins a worker for the whole duration.
- ❌ Holding the HTTP connection open for the entire run.
- ❌ Using `MemorySaver` for multi-day workflows — a restart erases everything.
- ❌ Non-idempotent webhook resume — double-firing corrupts state or double-acts.
- ❌ No escalation path — threads park forever waiting on a human who never returns.
- ❌ Tight polling loops that hammer an external API.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Worker stuck for hours on one task | `sleep`/busy-wait inside a node | Park via `interrupt`/checkpoint; resume on signal |
| Workflow lost after deploy | `MemorySaver` / `durability="exit"` mid-run | Use `PostgresSaver`; `sync`/`async` durability |
| Webhook resumes twice → duplicate effects | Non-idempotent handler | Guard with idempotency key / completed-state check |
| Can't find which threads await approval | No discovery mechanism | Thread search / index pending interrupts in a table |
| Approval never happens | No escalation/timeout | Cron to remind/auto-decide after N days |
| Client times out waiting | Synchronous long call | Switch to background run + status/stream endpoint |

## 🛠️ Exercise / Mini-Challenge

1. **Background + poll.** Wrap a multi-step graph so a "start" function returns a `thread_id` and a separate "status" function returns `get_state(...).next` and partial output. Simulate a client polling until `next == ()`.
2. **Webhook resume.** Build a node that `interrupt`s ("awaiting external job"). Write a fake "webhook handler" function that calls `graph.invoke(Command(resume=payload), config)`. Call it twice; make the second call a safe no-op.
3. **Escalation cron.** Write a function that scans a list of `thread_id`s, finds those parked on an interrupt for "too long," and auto-resumes them with a default decision.
4. **Platform mapping.** For your design in (1)–(3), write a sentence each on which LangGraph Platform primitive (assistant / background run / webhook / cron / thread search) would replace your hand-rolled piece.

## 🎯 Key Takeaways

- Long-running workflows are **durable, parkable state machines** — they live in storage, not in a process.
- **Background runs** decouple work from the request; clients poll, stream, or get notified.
- Every wait — human or external — is a **checkpoint**; idle workflows consume no compute.
- **Webhooks beat polling** when available; make all resumes **idempotent**.
- Use a **durable backend** and add **timeouts/escalation** for human waits.
- **LangGraph Platform** (assistants, runs, webhooks, crons, durable threads/store) provides this plumbing so your graph code stays the same.

## 🔗 Related Topics

- ⬅️ [10 · Durable Execution](./10-durable-execution.md) — the durability/idempotency foundation.
- 🙋 [09 · Human Approval Flows](./09-human-approval-flows.md) — the `interrupt`/`Command` pause primitive.
- 💾 [02 · Persistence](./02-persistence.md) — durable backends for long waits.
- 🏭 [12 · Production Graph Architectures](./12-production-graph-architectures.md) — deploying long-running graphs.
- 📦 [12 · Projects · Long-Running Agent Workflow](../12-projects/09-long-running-agent-workflow.md) — an end-to-end build.

## 📚 Interview Notes / Further Reading

- **"How do you run a workflow that takes hours?"** Run it in the background; persist state with a durable checkpointer; park on waits via `interrupt` or "kick-off + poll/webhook"; resume by `thread_id`.
- **"Polling vs webhooks?"** Polling = you ask repeatedly (simple, latency-bounded); webhooks = the system tells you (instant, but handler must be idempotent).
- **"What does LangGraph Platform add?"** Managed assistants, background/streaming/scheduled runs, durable threads + store, webhooks, and crons.
- Docs: [Durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution), [Agent Server runs API](https://docs.langchain.com/langsmith/agent-server-api), [Crons](https://docs.langchain.com/langsmith).
