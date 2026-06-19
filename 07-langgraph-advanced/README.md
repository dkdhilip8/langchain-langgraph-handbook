# 07 · LangGraph Advanced

> **Section:** 07-langgraph-advanced
> **Prerequisites:** [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/) (state, nodes, edges, reducers) and [04 · Memory & Context](../04-memory-and-context/)
> **You'll be able to:** build **durable, resumable, memory-rich, production-grade** LangGraph applications — graphs that survive crashes, pause for humans, run for days, and remember across sessions.

---

## 🧠 Why This Section Exists

In [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/) you learned to model a workflow as a graph: state, nodes, edges, reducers. That gives you a program that *runs*. But a graph that only runs is a script with extra steps.

Real systems need more than "it ran once":

- A user closes the tab mid-conversation — the assistant must **remember** when they return.
- A node calls a flaky API and the process is killed — the workflow must **resume** without redoing paid LLM calls.
- An agent wants to wire $50,000 — a human must **approve** before it acts.
- A research agent works for 40 minutes across dozens of tool calls — it must **survive** restarts and stream progress.
- An agent gets a bad answer — it should **retry**, **reflect**, **re-plan**, or **self-correct** in a controlled loop, not spin forever.

Every one of those needs is unlocked by **one foundational capability: persistence (checkpointing)**. Once a graph can save its state at every step, it can resume, remember, time-travel, pause, and loop. This section teaches that foundation and then everything it enables.

---

## 🗺️ How the Topics Relate

```mermaid
flowchart TD
    subgraph FOUND["🧱 Foundation — Persistence"]
        C1["01 · Checkpointing<br/>save state per super-step"]
        C2["02 · Persistence<br/>backends · resume · multi-tenant"]
        C3["03 · Memory Architectures<br/>short-term + long-term Store"]
    end

    subgraph ORCH["🧩 Orchestration"]
        C4["04 · Workflow Orchestration<br/>parallel · Send · subgraphs · functional API"]
    end

    subgraph LOOPS["🔁 Control Loops (sibling-owned)"]
        L5["05 · Retry Loops"]
        L6["06 · Evaluation Loops"]
        L7["07 · Reflection Loops"]
        L8["08 · Planning Loops"]
    end

    subgraph HUMAN["🙋 Human-in-the-Loop"]
        H9["09 · Human Approval Flows<br/>interrupt · Command(resume)"]
    end

    subgraph DUR["⏳ Durability & Scale"]
        D10["10 · Durable Execution<br/>crash-safe · idempotency · durability modes"]
        D11["11 · Long-Running Workflows<br/>background runs · waits · webhooks · crons"]
    end

    subgraph PROD["🏭 Production"]
        P12["12 · Production Graph Architectures<br/>reference design · guardrails · streaming"]
    end

    C1 --> C2 --> C3
    C1 --> C4
    C3 --> C4
    C4 --> L5 & L6 & L7 & L8
    C1 --> H9
    L5 & L6 & L7 & L8 --> H9
    H9 --> D10
    C2 --> D10
    D10 --> D11
    D11 --> P12
    H9 --> P12
    C3 --> P12

    classDef found fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef orch fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef loops fill:#fff3cd,stroke:#f57f17,color:#000
    classDef human fill:#e1d5f5,stroke:#6a1b9a,color:#000
    classDef dur fill:#ffe0b2,stroke:#e65100,color:#000
    classDef prod fill:#f8d7da,stroke:#c62828,color:#000
    class C1,C2,C3 found
    class C4 orch
    class L5,L6,L7,L8 loops
    class H9 human
    class D10,D11 dur
    class P12 prod
```

*Notice: **checkpointing (01) is the root**. Persistence, memory, human-approval, durable execution, and long-running workflows are all downstream of "the graph can save and restore its state."*

---

## 📚 Files in This Section

The advanced section has **12 lessons** plus this README. They split into five themes:

### 🧱 Persistence Foundation

| # | File | What it covers |
|---|---|---|
| 01 | [`01-checkpointing.md`](./01-checkpointing.md) | The core mechanism: checkpointers (`MemorySaver`/`SqliteSaver`/`PostgresSaver`), threads, `thread_id`, what a checkpoint contains, super-step boundaries, `get_state` / `get_state_history` / `update_state`, **replay & time travel**. |
| 02 | [`02-persistence.md`](./02-persistence.md) | Persistence in depth: short-term (thread) vs long-term (Store), choosing a backend, schemas/migrations, serialization, resume-after-crash, multi-tenant threading, retention & size ops. |
| 03 | [`03-memory-architectures.md`](./03-memory-architectures.md) | Designing memory: checkpointer (short-term) **+** `BaseStore` (long-term semantic/episodic/procedural), per-user namespacing, writing & retrieving memories inside nodes, a reference memory architecture. |

### 🧩 Orchestration

| # | File | What it covers |
|---|---|---|
| 04 | [`04-workflow-orchestration.md`](./04-workflow-orchestration.md) | Sequential, parallel (map-reduce / fan-out with `Send`), subgraphs & nested graphs, conditional branching at scale, and the `@entrypoint`/`@task` **functional API** vs the graph API. |

### 🔁 Control Loops *(owned by the sibling agent — referenced by manifest path)*

| # | File | What it covers |
|---|---|---|
| 05 | [`05-retry-loops.md`](./05-retry-loops.md) | Retrying flaky nodes — retry policies, backoff, retry-vs-replay. |
| 06 | [`06-evaluation-loops.md`](./06-evaluation-loops.md) | Generate → evaluate → regenerate loops with quality gates. |
| 07 | [`07-reflection-loops.md`](./07-reflection-loops.md) | Self-reflection / critique loops to improve outputs. |
| 08 | [`08-planning-loops.md`](./08-planning-loops.md) | Plan → execute → replan loops for multi-step tasks. |

### 🙋 Human-in-the-Loop

| # | File | What it covers |
|---|---|---|
| 09 | [`09-human-approval-flows.md`](./09-human-approval-flows.md) | Pausing for human approval/edit/review with `interrupt()` and `Command(resume=...)`. |

### ⏳ Durability, Scale & Production

| # | File | What it covers |
|---|---|---|
| 10 | [`10-durable-execution.md`](./10-durable-execution.md) | Why durability matters, exactly-once-ish semantics, **idempotency**, crash-safe resume, **`durability` modes** (`exit`/`async`/`sync`), wrapping non-deterministic side effects in tasks, retries vs replays. |
| 11 | [`11-long-running-workflows.md`](./11-long-running-workflows.md) | Workflows over minutes/hours/days: background runs, pause/resume, waiting on external events/webhooks, long-span human approval, polling vs callbacks, the LangGraph Platform angle (assistants, runs, crons). |
| 12 | [`12-production-graph-architectures.md`](./12-production-graph-architectures.md) | Reference architectures: structuring large graphs, error/retry/guardrail nodes, observability hooks, streaming to clients, deployment shapes, an annotated production graph. Ties the section together. |

---

## 🛤️ Recommended Reading Order

```mermaid
flowchart LR
    A["01 Checkpointing"] --> B["02 Persistence"]
    B --> C["03 Memory<br/>Architectures"]
    C --> D["04 Orchestration"]
    D --> E["05–08 Loops"]
    E --> F["09 Human Approval"]
    F --> G["10 Durable<br/>Execution"]
    G --> H["11 Long-Running"]
    H --> I["12 Production<br/>Architectures"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class A,B,C,D,E,F,G,H,I a
```

1. **Start with 01–03** — persistence is the spine. Nothing else makes sense without it.
2. **Then 04** — orchestration patterns you'll reuse in every later file.
3. **Then 05–09** — the control-loop and human-in-the-loop patterns (loops are sibling-owned; read them in order).
4. **Then 10–11** — durability and long-running execution lift everything into the real world.
5. **Finish with 12** — the reference architecture that assembles all of it.

> 💡 If you only read three files, read **01 (Checkpointing)**, **03 (Memory Architectures)**, and **12 (Production Graph Architectures)** — foundation, memory, and the production assembly.

---

## 🎯 What You'll Walk Away With

- A precise mental model of **what a checkpoint is** and why it's the foundation of memory, HITL, time-travel, and fault tolerance.
- The ability to choose and operate a **persistence backend** (`MemorySaver` → `SqliteSaver` → `PostgresSaver`) and a **long-term `Store`**.
- Patterns for **orchestration** (parallel `Send`, subgraphs, functional API) and **control loops** (retry/eval/reflect/plan).
- Confidence with **human-in-the-loop** (`interrupt`/`Command`), **durable execution** (idempotency + durability modes), and **long-running** workflows.
- A **production reference architecture** you can adapt to ship real graphs.

---

## 🔗 Related Sections

- ⬅️ [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/) — the primitives this section builds on.
- 🧠 [04 · Memory & Context](../04-memory-and-context/) — conceptual memory background for file 03.
- 🤝 [05 · Reasoning Patterns](../05-reasoning-patterns/05-human-in-the-loop.md) — HITL reasoning that file 09 operationalizes.
- ➡️ [08 · Multi-Agent Systems](../08-multi-agent-systems/) — multiple graphs/agents coordinating.
- 🏭 [11 · Production](../11-production/) — deployment, scaling, cost, and security that file 12 points toward.
- 🔭 [10 · Observability & Evaluation](../10-observability-and-evaluation/) — tracing & eval for the loops here.
