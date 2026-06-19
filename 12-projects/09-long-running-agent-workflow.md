# Project 09 — A Durable, Long-Running Agent Workflow

> **Level:** 🔴 Advanced
> **Section:** 12-projects · **Prerequisites:** [Durable Execution](../07-langgraph-advanced/10-durable-execution.md), [Long-Running Workflows](../07-langgraph-advanced/11-long-running-workflows.md), [Checkpointing](../07-langgraph-advanced/01-checkpointing.md), [Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md)
> **You'll be able to:** build a multi-step pipeline that pauses for human approval *and* an external event, resumes via a checkpointer, survives process restarts, and retries flaky steps — all deterministically.

## 📌 What You'll Build

A **content-publishing pipeline** that may run for minutes, hours, or days because it has to *wait on the real world*: a human editor's approval and an external "media rendered" webhook. This is the archetypal long-running agent workflow — most of its wall-clock time is spent **suspended**, not computing.

The pipeline: `draft → human approval → render media (external event) → publish`, with retries on the flaky steps.

The two superpowers that make this possible:
- **Durable execution** — the graph's progress is checkpointed after every step, so a crash/restart resumes exactly where it left off (no re-running completed work, no double-charging the LLM).
- **`interrupt()`** — a node can *pause the whole graph* and persist its state, then resume later with `Command(resume=...)` when the human/event arrives, possibly in a different process.

```mermaid
flowchart TD
    S([Start]) --> D["draft<br/>(LLM, retried)"]
    D --> A["⏸ approval<br/>interrupt → wait for editor"]
    A --> AD{"Approved?"}
    AD -- "reject" --> D
    AD -- "approve" --> R["⏸ render<br/>interrupt → wait for webhook"]
    R --> P["publish<br/>(external API, retried)"]
    P --> E([Done])

    classDef pause fill:#fde68a,stroke:#b45309,color:#000
    classDef work fill:#dbeafe,stroke:#1e40af,color:#000
    class A,R pause
    class D,P work
```
*Notice: two of the four steps are **pauses**, not computation. The interesting state of this system is "waiting."*

---

## 🔄 Control Flow (state machine)

```mermaid
stateDiagram-v2
    [*] --> Drafting
    Drafting --> AwaitingApproval: draft done
    AwaitingApproval --> Drafting: rejected (revise)
    AwaitingApproval --> AwaitingRender: approved
    AwaitingRender --> Publishing: render webhook received
    Publishing --> Done: published
    Publishing --> Publishing: retry on transient error
    Done --> [*]

    note right of AwaitingApproval
        Graph is SUSPENDED here.
        State persisted by checkpointer.
        Survives process restart.
    end note
```

---

## 📁 Project File Tree

```
durable-workflow/
├── .env
├── pyproject.toml
├── workflow/
│   ├── __init__.py
│   ├── state.py          # PipelineState
│   ├── nodes.py          # draft / approval / render / publish (+ retries)
│   ├── graph.py          # StateGraph + SqliteSaver (durable) + interrupts
│   └── driver.py         # start / approve / signal-event / inspect CLI
└── checkpoints.sqlite    # durable store (survives restarts)
```

---

## 💻 Build It — Step by Step

### Step 1 — State

```python
# workflow/state.py
from __future__ import annotations
from typing import Literal, TypedDict


class PipelineState(TypedDict):
    topic: str
    draft: str
    approved: bool
    revision_notes: str
    media_url: str            # filled when the render webhook arrives
    published_url: str
    attempts: int             # for observability of retries
    status: Literal["running", "done"]
```

### Step 2 — Nodes, with `interrupt` for the pauses and retry-aware work

The two `interrupt()` calls are the heart of this project. Each suspends the graph and returns control to the caller; the value passed to `Command(resume=...)` becomes the return value of `interrupt()` when execution continues.

```python
# workflow/nodes.py
from __future__ import annotations
import random
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import interrupt

from .state import PipelineState

LLM = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.4)


def draft_node(state: PipelineState) -> dict:
    """Generate (or revise) a draft. Idempotent w.r.t. revision notes."""
    notes = state.get("revision_notes", "")
    prompt = (f"Write a short blog post on: {state['topic']}."
              + (f"\nRevise per editor notes: {notes}" if notes else ""))
    msg = LLM.invoke([SystemMessage("You are a content writer."),
                      HumanMessage(prompt)])
    return {"draft": msg.content, "revision_notes": ""}


def approval_node(state: PipelineState) -> dict:
    """⏸ Pause until a human editor approves or rejects the draft."""
    decision = interrupt({
        "type": "editor_approval",
        "draft_preview": state["draft"][:400],
        "instructions": "Reply 'approve' or provide revision notes.",
    })
    # `decision` is whatever the caller passes to Command(resume=...).
    if isinstance(decision, dict) and decision.get("action") == "approve":
        return {"approved": True}
    notes = decision.get("notes", "needs work") if isinstance(decision, dict) else str(decision)
    return {"approved": False, "revision_notes": notes}


def render_node(state: PipelineState) -> dict:
    """⏸ Pause until an EXTERNAL render service signals completion.

    The graph emits a render request, then suspends. Hours later, a webhook
    handler resumes it with the finished media URL.
    """
    media = interrupt({
        "type": "render_request",
        "topic": state["topic"],
        "instructions": "Resume with {'media_url': '<url>'} when render done.",
    })
    url = media.get("media_url") if isinstance(media, dict) else str(media)
    return {"media_url": url}


def publish_node(state: PipelineState) -> dict:
    """Publish via an external API. Simulated flaky call to show retries."""
    attempts = state.get("attempts", 0) + 1
    # Simulate a transient failure ~40% of the time on early attempts.
    if random.random() < 0.4 and attempts < 4:
        raise ConnectionError("publish API 503 (transient)")
    slug = state["topic"].lower().replace(" ", "-")[:40]
    return {"published_url": f"https://blog.example.com/{slug}",
            "attempts": attempts, "status": "done"}
```

> **Why `interrupt` over polling?** A polling loop burns compute and tokens while waiting. `interrupt()` makes "waiting" *free* — the process can exit entirely. State lives in the checkpointer until something resumes it. See [Long-Running Workflows](../07-langgraph-advanced/11-long-running-workflows.md).

### Step 3 — The graph: durable checkpointer + retry policy

Two things make this durable: a **persistent checkpointer** (`SqliteSaver`, not `MemorySaver`) and a **`RetryPolicy`** on the flaky nodes. The checkpointer is what lets the workflow survive a restart; the retry policy handles transient errors *within* a run.

```python
# workflow/graph.py
from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import RetryPolicy

from .state import PipelineState
from .nodes import draft_node, approval_node, render_node, publish_node


def route_after_approval(state: PipelineState) -> str:
    return "render" if state["approved"] else "draft"   # reject loops back


# Retry transient failures with backoff; don't retry on logic errors.
PUBLISH_RETRY = RetryPolicy(max_attempts=4, retry_on=(ConnectionError,))


def build_workflow(db_path: str = "checkpoints.sqlite"):
    # SqliteSaver persists every checkpoint to disk -> survives restarts.
    saver = SqliteSaver.from_conn_string(db_path)

    g = StateGraph(PipelineState)
    g.add_node("draft", draft_node, retry=RetryPolicy(max_attempts=3))
    g.add_node("approval", approval_node)
    g.add_node("render", render_node)
    g.add_node("publish", publish_node, retry=PUBLISH_RETRY)

    g.add_edge(START, "draft")
    g.add_edge("draft", "approval")
    g.add_conditional_edges("approval", route_after_approval,
                            {"render": "render", "draft": "draft"})
    g.add_edge("render", "publish")
    g.add_edge("publish", END)

    # durability="exit" (default with a checkpointer) persists after each step.
    return g.compile(checkpointer=saver), saver
```

> **`SqliteSaver.from_conn_string` returns a context manager** — in a long-lived service you typically enter it once at startup and keep it open. The driver below opens it per command for CLI simplicity; see the pitfalls table.

### Step 4 — The driver: start, approve, signal the external event, inspect

Each command is a *separate process invocation* using the **same `thread_id`** — proving the workflow survives between processes. Resuming a paused graph is just `invoke(Command(resume=...))`.

```python
# workflow/driver.py
from __future__ import annotations
import sys
from dotenv import load_dotenv
from langgraph.types import Command
from .graph import build_workflow

load_dotenv()
THREAD = {"configurable": {"thread_id": "post-001"}}


def show_pending(app):
    """Inspect where the workflow is paused."""
    snap = app.get_state(THREAD)
    if snap.next:
        print("Paused before:", snap.next)
    if snap.interrupts:
        print("Awaiting input:", snap.interrupts[0].value)
    else:
        print("Status:", snap.values.get("status"),
              "| published:", snap.values.get("published_url"))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    with build_workflow() as_app:   # see note: context-managed saver
        app, _ = as_app

        if cmd == "start":
            topic = sys.argv[2] if len(sys.argv) > 2 else "Durable agents 101"
            app.invoke({"topic": topic, "draft": "", "approved": False,
                        "revision_notes": "", "media_url": "", "attempts": 0,
                        "published_url": "", "status": "running"}, THREAD)
            show_pending(app)                  # -> awaiting editor approval

        elif cmd == "approve":
            app.invoke(Command(resume={"action": "approve"}), THREAD)
            show_pending(app)                  # -> awaiting render webhook

        elif cmd == "reject":
            notes = sys.argv[2] if len(sys.argv) > 2 else "make it punchier"
            app.invoke(Command(resume={"action": "reject", "notes": notes}), THREAD)
            show_pending(app)                  # -> back to awaiting approval

        elif cmd == "render-done":             # the external webhook fires this
            url = sys.argv[2] if len(sys.argv) > 2 else "https://cdn.example.com/x.png"
            app.invoke(Command(resume={"media_url": url}), THREAD)
            show_pending(app)                  # -> published

        elif cmd == "status":
            show_pending(app)


if __name__ == "__main__":
    main()
```

> The `with build_workflow() as as_app` line assumes a small wrapper that yields `(app, saver)`; if you keep the saver open at service scope instead, just call the commands as methods. The behavioral point stands: **each command is a fresh process** that loads durable state and continues.

---

## ▶️ Setup & Run

```bash
pip install -U langgraph "langgraph-checkpoint-sqlite" langchain-anthropic \
               langchain-core python-dotenv
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
```

Now drive the workflow across **separate process invocations** — you can even reboot your machine between them:

```bash
python -m workflow.driver start "How durable execution works"
# Paused before: ('approval',)
# Awaiting input: {'type': 'editor_approval', 'draft_preview': 'Durable execution lets...'}

python -m workflow.driver approve
# Paused before: ('render',)
# Awaiting input: {'type': 'render_request', 'topic': 'How durable execution works'}

# ... hours later, your render service calls a webhook that runs:
python -m workflow.driver render-done "https://cdn.example.com/hero.png"
# Status: done | published: https://blog.example.com/how-durable-execution-works

python -m workflow.driver status
# Status: done | published: https://blog.example.com/how-durable-execution-works
```

### What just happened

1. `start` ran `draft`, then **suspended** at `approval` and persisted to `checkpoints.sqlite`.
2. The process exited. The state survived **on disk**.
3. `approve` (a new process) loaded the state, resumed past approval, ran to `render`, and **suspended again** waiting for the external event.
4. `render-done` (yet another process — simulating a webhook) injected the media URL, ran `publish` (with automatic retries on the simulated 503), and finished.

If `publish` had crashed the process mid-retry, re-running any command would resume from the last checkpoint — `draft`/`approval`/`render` would **not** re-execute.

---

## 📊 Evaluation & Reliability Testing

| Property | How to test |
|---|---|
| **Resume correctness** | Start → kill process → restart → assert state == pre-kill checkpoint, no step re-runs |
| **No duplicate side effects** | Assert `publish` produces exactly one published URL even across retries/resumes (idempotency) |
| **Retry behavior** | Force `ConnectionError` N times; assert it retries up to `max_attempts` then fails cleanly |
| **Reject loop** | `reject` returns to `draft` with notes; assert the revision incorporates them |
| **Stuck-detection** | Assert a workflow paused > SLA surfaces in monitoring (approval-queue age) |

Trace each run to LangSmith with the `thread_id` as metadata so a multi-day workflow is one coherent timeline. See [Observability](../10-observability-and-evaluation/02-observability.md).

---

## 🏭 Productionization Notes

- **Use a production checkpointer.** `SqliteSaver` is fine for a single node; for HA use the **Postgres** checkpointer (`langgraph-checkpoint-postgres`) so multiple workers share durable state.
- **Idempotency is mandatory.** Any node with external side effects (publish, charge, email) must be safe to re-run, because durable execution *can* re-enter a node after a crash before its checkpoint committed. Use idempotency keys / "exactly-once via dedupe."
- **Webhooks resume the graph.** Your HTTP webhook handler simply calls `app.invoke(Command(resume=payload), {"configurable": {"thread_id": ...}})`. Map the external event's correlation id to the `thread_id`.
- **Timeouts / TTLs on pauses.** A workflow stuck awaiting approval for 30 days should escalate or expire. Track pause age; run a sweeper.
- **`durability` modes.** `"exit"` (per-step, default) balances safety and speed; `"sync"` persists before returning each step (strongest); `"async"` is fastest but can lose the last step on crash. Choose per workload.
- **Retries: classify errors.** Retry transient (network/5xx) errors with backoff; never blindly retry validation/logic errors. Cap attempts.
- **Observability.** Emit metrics for: active paused workflows, mean pause duration, retry counts, completion rate. These are your operational dashboard.

## 🚀 Extensions

1. **Parallel fan-out** — render multiple media assets concurrently, join before publish.
2. **Time-based resume** — combine `interrupt` with a scheduled "nudge" that auto-approves after a deadline.
3. **Compensation/rollback** — if `publish` partially succeeds, run a saga-style compensation step (unpublish).
4. **Multiple approvers** — require N approvals before proceeding (collect resume payloads).
5. **Human-in-the-loop editing** — let the approver return an edited draft, not just approve/reject. See [Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md).

## 🐛 Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| State lost after restart | Used `MemorySaver` | Use `SqliteSaver`/Postgres saver — persistence to disk/db is the whole point |
| `interrupt` doesn't pause | No checkpointer compiled in | Compile with a durable checkpointer; resume with `Command(resume=...)` |
| Step runs twice (duplicate publish) | Node side-effect not idempotent | Add idempotency key; check "already done" before acting |
| Resume hits the wrong place | Mismatched `thread_id` | Use the same `thread_id` for start and every resume |
| Retry never stops | No `max_attempts` / retrying logic errors | Set `max_attempts`; scope `retry_on` to transient exception types |
| `interrupt` value is `None` on resume | Resumed with bare `invoke` instead of `Command(resume=...)` | Always resume a paused graph with `Command(resume=value)` |

## 🎯 Key Takeaways

- Long-running workflows spend most of their life **suspended**; `interrupt()` makes waiting free and `Command(resume=...)` continues — possibly in another process or days later.
- **Durability = a persistent checkpointer.** Swap `MemorySaver` for `SqliteSaver`/Postgres and your graph survives crashes and restarts, resuming without re-running completed steps.
- **Idempotency + retries** handle the messy reality of external systems; classify errors and cap attempts.
- External events (webhooks) resume a graph by mapping a correlation id to a `thread_id` and calling `Command(resume=payload)`.

## 🔗 Related Topics

- [Durable Execution](../07-langgraph-advanced/10-durable-execution.md) · [Long-Running Workflows](../07-langgraph-advanced/11-long-running-workflows.md)
- [Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [Persistence](../07-langgraph-advanced/02-persistence.md)
- [Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md) · [Retry Loops](../07-langgraph-advanced/05-retry-loops.md)
- [Project 07 — Enterprise Copilot](./07-enterprise-copilot.md) (HITL approval in context)

## 📚 Interview Notes

- *"How does a LangGraph workflow survive a process restart?"* — A persistent checkpointer commits state after each step; on restart you re-invoke with the same `thread_id` and execution resumes from the last checkpoint, skipping completed nodes.
- *"`interrupt` vs. polling for human/external input?"* — `interrupt` suspends and persists state (zero compute while waiting); polling wastes resources and risks lost state on crash.
- *"Why is idempotency critical in durable execution?"* — A node can be re-entered after a crash before its checkpoint committed; non-idempotent side effects would duplicate (double-publish, double-charge).
