# Production Graph Architectures

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Checkpointing](./01-checkpointing.md), [Memory Architectures](./03-memory-architectures.md), [Workflow Orchestration](./04-workflow-orchestration.md), [Durable Execution](./10-durable-execution.md), [Long-Running Workflows](./11-long-running-workflows.md)
> **You'll be able to:** structure a large LangGraph into a production-grade system — with error/retry/guardrail nodes, observability, streaming, and a deployment shape — and read an annotated reference architecture.

## 📌 What You'll Learn

- How to **structure large graphs** so they stay readable, testable, and resilient.
- **Cross-cutting nodes**: error handling, retries, **guardrails** (input & output).
- **Observability hooks** (tracing, metrics, structured logs) wired into the graph.
- **Streaming to clients** — which stream mode for which UX.
- **Deployment shapes** — from a single service to the LangGraph Platform.
- An **annotated production reference architecture** that ties the whole section together.

---

## 🧠 Intuition First (Why This Exists)

A prototype graph is happy-path: input → model → tools → answer. A **production** graph assumes the world is hostile: inputs are malicious, models hallucinate, tools time out, processes die, and someone will ask "why did it say that?" six weeks later. The difference between a demo and a system is the *scaffolding around* the core logic — the parts that handle failure, enforce safety, emit telemetry, and stream results.

This file is the **assembly point** for the whole advanced section. Everything you learned — checkpointing, persistence, memory, orchestration, loops, human approval, durability, long-running execution — composes into one reference design.

```mermaid
flowchart LR
    Core["🎯 Core agent logic<br/>(model + tools + loops)"]
    Core --> S1["💾 persistence<br/>(01–02)"]
    Core --> S2["🧠 memory (03)"]
    Core --> S3["🧩 orchestration (04)"]
    Core --> S4["🔁 control loops (05–08)"]
    Core --> S5["🙋 human approval (09)"]
    Core --> S6["🛡️ durability (10–11)"]
    Core --> S7["🔭 guardrails + observability"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class Core,S1,S2,S3,S4,S5,S6,S7 a
```

*The core is small. Production is mostly the ring of scaffolding around it.*

---

## 🏗️ Mental Model: Production Reference Architecture

```mermaid
flowchart TB
    Client["🌐 Client (web/app)"] -->|stream| API["API / LangGraph Server"]
    API --> IG["🛡️ input_guardrail<br/>PII · injection · policy"]
    IG -->|blocked| REJECT["return safe refusal"]
    IG -->|ok| RECALL["🧠 recall_memory (Store)"]
    RECALL --> AGENT

    subgraph AGENT["Agent core (loop)"]
        direction LR
        REASON["reason (LLM)"] --> ROUTE{"act?"}
        ROUTE -->|tool| TOOLS["🔧 tools (retry policy)"]
        TOOLS --> REASON
        ROUTE -->|need human| HITL["🙋 interrupt → approval"]
        HITL --> REASON
        ROUTE -->|done| OUT["draft answer"]
    end

    OUT --> OG["🛡️ output_guardrail<br/>hallucination · safety · schema"]
    OG -->|fix/regenerate| AGENT
    OG -->|ok| WRITE["🧠 write_memory (Store)"]
    WRITE --> RESP["stream final answer"]
    RESP --> Client

    AGENT -. errors .-> ERR["⚠️ error_handler<br/>fallback / escalate"]
    API -. all nodes .-> OBS["🔭 tracing + metrics<br/>(LangSmith callbacks)"]
    AGENT -. each super-step .-> CP[("💾 checkpointer + store<br/>Postgres")]

    classDef guard fill:#ffe0b2,stroke:#e65100,color:#000
    classDef mem fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef core fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef infra fill:#e1d5f5,stroke:#6a1b9a,color:#000
    class IG,OG guard
    class RECALL,WRITE mem
    class REASON,ROUTE,TOOLS,HITL,OUT,AGENT core
    class CP,OBS,ERR,API infra
```

*Read it as concentric rings: **guardrails** at the boundary, **memory** just inside, the **agent loop** at the center, with **persistence** and **observability** underneath everything.*

---

## ⚙️ How It Works

### 1. Structuring large graphs

As a graph grows past ~10 nodes, flat structure becomes unreadable. Tame it with:

- **Subgraphs per capability** ([04](./04-workflow-orchestration.md)) — `research`, `writing`, `billing` as composable, independently tested units.
- **A thin top-level graph** that wires subgraphs + cross-cutting nodes (guardrails, memory, error handling).
- **`Command`-based routing** inside nodes to co-locate decisions with work.
- **Clear state schema** with reducers; avoid one giant blob — group related fields.

```mermaid
flowchart TB
    subgraph Top["Top-level graph (thin)"]
        I["input_guardrail"] --> R["recall"] --> D{"router"}
        D --> SGR["[[ research_subgraph ]]"]
        D --> SGC["[[ coding_subgraph ]]"]
        SGR --> O["output_guardrail"]
        SGC --> O
        O --> W["write_memory"] --> END2["respond"]
    end
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class I,R,D,SGR,SGC,O,W,END2 a
```

### 2. Guardrail nodes (input & output)

Guardrails are dedicated nodes at the boundary — never trust the model to police itself.

```python
from typing import Literal
from langgraph.types import Command

def input_guardrail(state: State) -> Command[Literal["recall", "blocked"]]:
    text = state["messages"][-1].content
    if detect_prompt_injection(text) or contains_disallowed(text):
        return Command(goto="blocked",
                       update={"refusal": "I can't help with that request."})
    return Command(goto="recall")

def output_guardrail(state: State) -> Command[Literal["respond", "agent", "blocked"]]:
    draft = state["draft"]
    if not grounded_in_sources(draft, state["sources"]):   # hallucination check
        if state["regen_count"] < 2:
            return Command(goto="agent",
                           update={"regen_count": state["regen_count"] + 1})
        return Command(goto="blocked", update={"refusal": "Insufficient evidence."})
    if unsafe(draft):
        return Command(goto="blocked", update={"refusal": "Removed unsafe content."})
    return Command(goto="respond")
```

*Input guardrails block injection/PII/policy violations; output guardrails check grounding, safety, and schema — and can route back into the agent to regenerate (an [evaluation loop](./06-evaluation-loops.md)).* See [10 · Guardrails](../10-observability-and-evaluation/05-guardrails.md).

### 3. Error-handling & retry nodes

Two layers: **per-node retry** for transient errors ([05 · Retry Loops](./05-retry-loops.md), [10 · Durable Execution](./10-durable-execution.md)) and a **fallback/escalation** path for unrecoverable ones.

```python
from langgraph.types import RetryPolicy

# Transient errors → retry the node automatically with backoff.
builder.add_node("tools", tool_node,
                 retry_policy=RetryPolicy(max_attempts=3, backoff_factor=2.0))

# Unrecoverable → route to a handler that degrades gracefully.
def error_handler(state: State) -> dict:
    # log, emit a metric, return a safe fallback or escalate to a human queue
    return {"messages": [AIMessage("I hit an issue and have flagged this for a human.")],
            "escalated": True}
```

> 🐛 Because a failing node **re-runs** on retry/replay, every tool/side-effect must be **idempotent** ([10](./10-durable-execution.md)).

### 4. Observability hooks

Production graphs must be **traceable**. LangGraph integrates with LangSmith via callbacks/env vars; pass tags/metadata in config to slice runs.

```python
import os
os.environ["LANGSMITH_TRACING"] = "true"     # auto-traces every node + LLM/tool call

config = {
    "configurable": {"thread_id": "user-42:sess-1"},
    "tags": ["prod", "support-agent"],
    "metadata": {"tenant": "acme", "user_id": "u-42", "release": "2026.06"},
}
graph.invoke(payload, config)   # full trace tree appears in LangSmith
```

Wire in three telemetry layers: **traces** (LangSmith — the node/LLM/tool tree), **metrics** (latency, token cost, error rate, loop counts → Prometheus/OTel), and **structured logs** keyed by `thread_id` for correlation. The `metadata`/`tags` you set become your filters. See [10 · Observability](../10-observability-and-evaluation/02-observability.md) and [03 · Tracing](../10-observability-and-evaluation/03-tracing.md).

### 5. Streaming to clients

A 30-second agent run feels broken if the user stares at a spinner. Stream. Pick the mode by UX:

| `stream_mode` | Emits | Use for |
|---|---|---|
| `"values"` | full state after each step | progress dashboards, debugging |
| `"updates"` | only the delta each node returns | step-by-step "agent is doing X" UI |
| `"messages"` | LLM tokens as they generate | token-by-token chat (the chat UX) |
| `"custom"` | data you emit via `get_stream_writer()` | custom progress ("Searched 12 docs…") |
| `"debug"` | detailed events incl. checkpoints | deep debugging |

```mermaid
sequenceDiagram
    participant C as Client (SSE/WebSocket)
    participant A as API
    participant G as Graph

    C->>A: POST /chat (stream)
    A->>G: astream(input, config, stream_mode=["messages","updates"])
    loop as the graph runs
        G-->>A: token / node-update event
        A-->>C: SSE chunk
    end
    G-->>A: final + interrupt? 
    A-->>C: done (or "awaiting approval")
```

```python
async for mode, chunk in graph.astream(
    payload, config, stream_mode=["messages", "updates"]
):
    if mode == "messages":
        token, meta = chunk
        await sse.send(token.content)          # token-by-token to the UI
    elif mode == "updates":
        await sse.send_event("progress", chunk) # "tool: search done", etc.
```

*Combine modes: stream tokens for the answer **and** updates for "what the agent is doing." If a node `interrupt`s, the stream surfaces the pending approval ([09](./09-human-approval-flows.md)).*

### 6. Deployment shapes

```mermaid
flowchart TB
    subgraph A["Shape 1 · Embedded"]
        a1["Your web service<br/>imports the compiled graph"]
        a1 --> a2[("Postgres<br/>checkpointer + store")]
    end
    subgraph B["Shape 2 · Worker + Queue"]
        b1["API (enqueue)"] --> b2["Queue"]
        b2 --> b3["Worker pool runs graph"]
        b3 --> b4[("Postgres")]
    end
    subgraph C["Shape 3 · LangGraph Server/Platform"]
        c1["Managed assistants + runs API"]
        c1 --> c2[("Managed threads + store")]
    end
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class a1,a2,b1,b2,b3,b4,c1,c2 a
```

| Shape | When | Trade-off |
|---|---|---|
| **Embedded** | simple, short runs, one service | easiest; long/background runs awkward |
| **Worker + Queue** | background/long runs, scale-out | you operate queue + workers |
| **LangGraph Server/Platform** | want managed runs/threads/crons/streaming | least ops; adopt a platform |

Choose based on run length, scale, and how much infra you want to own. See [11 · Production](../11-production/).

---

## 💻 Annotated Production Graph (skeleton)

```python
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from langgraph.types import RetryPolicy, Command
from langgraph.store.base import BaseStore
from langchain_core.runnables import RunnableConfig

class State(TypedDict):
    messages: Annotated[list, add_messages]
    sources: list
    draft: str
    refusal: str
    regen_count: int
    escalated: bool

builder = StateGraph(State)

# --- boundary: guardrails ---
builder.add_node("input_guardrail", input_guardrail)     # block injection/PII
builder.add_node("blocked", lambda s: {"messages": [AIMessage(s["refusal"])]})

# --- memory ring (03) ---
builder.add_node("recall", recall_memory)                # reads Store (injected)
builder.add_node("write_memory", write_memory)           # writes Store

# --- agent core (04 + loops 05–08) ---
builder.add_node("agent", agent_reason)                  # LLM + routing via Command
builder.add_node("tools", tool_node,                     # transient-safe (05/10)
                 retry_policy=RetryPolicy(max_attempts=3, backoff_factor=2.0))
builder.add_node("human_review", human_review)           # interrupt() (09)

# --- output ring ---
builder.add_node("output_guardrail", output_guardrail)   # grounding/safety/schema
builder.add_node("respond", respond)
builder.add_node("error_handler", error_handler)         # graceful degradation

builder.add_edge(START, "input_guardrail")
builder.add_edge("blocked", END)
builder.add_edge("recall", "agent")
builder.add_edge("output_guardrail", "write_memory")     # (when ok; Command routes the rest)
builder.add_edge("write_memory", "respond")
builder.add_edge("respond", END)
# (input_guardrail/agent/output_guardrail use Command to route dynamically)

# --- persistence + long-term memory (01–03), durable (10) ---
db = os.environ["DATABASE_URL"]
with PostgresSaver.from_conn_string(db) as cp, PostgresStore.from_conn_string(db) as st:
    cp.setup(); st.setup()
    graph = builder.compile(checkpointer=cp, store=st)
    # run with: graph.astream(payload, config, stream_mode=["messages","updates"],
    #                          durability="async")
```

*Every ring maps to a lesson in this section. The core (`agent`/`tools`) is small; the production value is the guardrails, memory, retries, persistence, and streaming around it.*

## 🌍 Real-World Connection

An enterprise support copilot ships exactly this shape on LangGraph Platform. Input guardrails strip PII and block jailbreaks before any model call. A recall node pulls the customer's history from the Store; the agent loop reasons and calls tools (with retry policies) to look up orders. Refund proposals `interrupt` for human approval. An output guardrail verifies every claim is grounded in retrieved sources, regenerating up to twice or refusing. Everything is traced in LangSmith with `tenant`/`user`/`release` metadata, streamed token-by-token to the agent's screen, and checkpointed in Postgres so a redeploy never loses a ticket mid-conversation. The "AI" is a few nodes; the *product* is the architecture around them.

## ✅ Best Practices

- **Guardrails at both boundaries** — never let the model self-police; block input, verify output.
- **Compose with subgraphs**; keep the top-level graph thin and the state schema grouped.
- **Per-node retry for transient errors + a fallback/escalation path** for the rest; keep effects idempotent.
- **Trace everything** with rich `metadata`/`tags`; add metrics and `thread_id`-keyed logs.
- **Stream** (`messages` + `updates`) for responsive UX; surface interrupts in the stream.
- **Use a durable backend** and choose a deployment shape matching run length/scale.
- **Version graphs/assistants** and drain in-flight runs before breaking changes ([10](./10-durable-execution.md)).

## ❌ Anti-Patterns

- ❌ One monolithic node holding the entire agent — unobservable, untestable, no resume granularity.
- ❌ No output guardrail — shipping ungrounded/unsafe model text straight to users.
- ❌ Catch-all `except: pass` instead of a real error path → silent failures, no telemetry.
- ❌ No streaming on long runs — users assume it's broken.
- ❌ `MemorySaver` / no tracing in production — no recovery, no debuggability.
- ❌ Stuffing everything into one giant state blob with no reducers — concurrent-write errors and bloat.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Graph unreadable / untestable | Flat, monolithic structure | Refactor into capability subgraphs + thin top graph |
| Hallucinations reach users | No output guardrail | Add grounding/safety check node; regenerate or refuse |
| Can't explain a past answer | No tracing | Enable LangSmith; persist `thread_id`; use `get_state_history` |
| UI feels frozen on long runs | No streaming | `astream` with `messages`/`updates`; SSE/WebSocket |
| Transient tool errors fail the run | No retry policy | `RetryPolicy` on flaky nodes |
| Lost state on deploy | `MemorySaver` / `exit` durability | `PostgresSaver`; `async`/`sync` durability |
| Concurrent-write crash | Shared state key without reducer | Add reducer / split keys ([04](./04-workflow-orchestration.md)) |

## 🛠️ Exercise / Mini-Challenge

1. **Add the rings.** Take any agent graph from [03 · Tools & Agents](../03-tools-and-agents/) and wrap it: add `input_guardrail`, `output_guardrail`, a `RetryPolicy` on the tool node, and an `error_handler` fallback.
2. **Stream it.** Serve it over `astream` with `stream_mode=["messages","updates"]`; print tokens and progress separately.
3. **Trace it.** Enable LangSmith tracing with `tenant`/`user` metadata; run several requests and filter the traces.
4. **Refactor.** If your graph has > 8 nodes, extract a cohesive slice into a subgraph and re-wire the top-level graph around it.
5. **Deployment choice.** Write a short justification: embedded vs worker+queue vs Platform — for a 2-minute research agent serving 1k users/day.

## 🎯 Key Takeaways

- A production graph = a **small core** wrapped in **guardrails, memory, retries, persistence, observability, and streaming**.
- **Structure large graphs with subgraphs** and a thin top-level graph; group state and use reducers.
- **Guardrail both boundaries**; verify output grounding/safety and regenerate or refuse.
- **Retry transient errors per node + escalate** the rest; keep all side effects idempotent.
- **Trace, meter, and log** with rich metadata; **stream** for responsive UX.
- **Match the deployment shape** to run length and scale; **LangGraph Platform** provides the long-running plumbing.
- This file is the **assembly** of the entire advanced section.

## 🔗 Related Topics

- ⬅️ Everything in this section (01–11) — they compose here.
- 🛡️ [10 · Observability & Evaluation](../10-observability-and-evaluation/) — tracing, eval, guardrails in depth.
- 🏭 [11 · Production](../11-production/) — deployment, scaling, performance, cost, security, enterprise.
- 🤝 [08 · Multi-Agent Systems](../08-multi-agent-systems/) — scaling this pattern to many agents.
- 📦 [12 · Projects · Enterprise Copilot](../12-projects/07-enterprise-copilot.md) — a full build of this architecture.

## 📚 Interview Notes / Further Reading

- **"What separates a prototype graph from a production one?"** The scaffolding: input/output guardrails, retry/error nodes, durable persistence, observability, and streaming around a small core.
- **"Where do guardrails go?"** Dedicated boundary nodes — input (injection/PII/policy) and output (grounding/safety/schema), with the output guardrail able to trigger regeneration.
- **"Which stream mode for a chat UI?"** `messages` for tokens; add `updates` to show what the agent is doing.
- **"How do you deploy a long-running graph?"** Worker+queue or LangGraph Server/Platform with durable Postgres; never block the request.
- Docs: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming), [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [Agent Server](https://docs.langchain.com/langsmith/agent-server-api).
