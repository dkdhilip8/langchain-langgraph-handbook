# Human-Approval Flows (Human-in-the-Loop in LangGraph)

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Checkpointing](./01-checkpointing.md), [Persistence](./02-persistence.md), [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [Human-in-the-Loop (concept)](../05-reasoning-patterns/05-human-in-the-loop.md)
> **You'll be able to:** pause a graph mid-run for human review, surface state to a reviewer, and resume with an approve / edit / reject decision — using `interrupt()`, `Command(resume=...)`, `interrupt_before`/`interrupt_after`, and `update_state`, backed by a checkpointer.

## 📌 What You'll Learn
- *Why* a **checkpointer is mandatory** for human-in-the-loop (HITL) — not optional
- The modern **`interrupt()` + `Command(resume=value)`** pattern for dynamic, in-node pauses
- Static pauses with **`interrupt_before`** / **`interrupt_after`** at compile time
- The three canonical decisions: **approve**, **edit**, **reject** — and how each resumes the graph
- Inspecting and rewriting paused state with **`get_state`** / **`update_state`** ("time-travel editing")
- Building a **tool-call confirmation gate** so an agent can't run a dangerous tool without sign-off

---

## 🧠 Intuition First (Why This Exists)

Some actions are too consequential to let an LLM take unsupervised: sending a customer email, executing `DELETE FROM`, wiring money, merging a PR, filing a legal document. The pattern is universal in real software — it's the **"are you sure?" dialog**, the **code review before merge**, the **four-eyes principle** in banking. You want the machine to do 95% of the work and then *stop and ask a human* at the moment that matters.

In a plain script this is awkward: the function is *running*, in memory, on a stack. To "wait for a human," you'd have to block a thread for minutes, hours, or days — and if the process restarts, the whole computation is lost. That's untenable for production.

LangGraph solves this with **durable interruption**. A node can call `interrupt(payload)`, which:

1. **Persists** the entire graph state to a checkpointer,
2. **Surfaces** `payload` to the caller (your app shows it to a human),
3. **Stops** the run cleanly — no blocked thread, no lost work.

Later — seconds or days later, possibly on a different machine — you call the graph again with `Command(resume=value)`. LangGraph reloads the checkpointed state, **re-enters the interrupted node**, and `interrupt(...)` *returns* `value` as if it had never stopped. Execution continues.

> 🧠 **Mental model:** `interrupt()` is like `input()` for a *durable, distributed* program. It freezes the computation to disk and hands you the question; `Command(resume=...)` thaws it with the answer. The freezer is the **checkpointer** — which is exactly why HITL cannot work without one.

---

## 🏗️ Mental Model

```mermaid
sequenceDiagram
    participant App as App / Client
    participant Graph as LangGraph
    participant CP as Checkpointer
    participant Human as Reviewer

    App->>Graph: invoke(input, {thread_id})
    Graph->>Graph: run nodes...
    Graph->>Graph: review_node calls interrupt(payload)
    Graph->>CP: persist full state @ this point
    Graph-->>App: return {"__interrupt__": [payload]}
    App->>Human: show payload (the proposed action)
    Note over Human: thinks... (seconds → days)
    Human-->>App: decision (approve / edit / reject)
    App->>Graph: invoke(Command(resume=decision), {thread_id})
    Graph->>CP: reload state @ interrupt point
    Graph->>Graph: interrupt() RETURNS decision; node continues
    Graph-->>App: final result
```
*Notice: the **same `thread_id`** ties the resume to the paused run. Without it, LangGraph can't find the checkpoint to thaw — the resume would start a brand-new run.*

---

## ⚙️ How It Works

### Why the checkpointer is required

HITL needs three things the checkpointer provides:

| Need | Provided by checkpointer |
|---|---|
| **Persist** state at the interrupt so the run can outlive the process | ✅ writes state to a thread |
| **Resume** from exactly where it paused | ✅ reloads the latest checkpoint for the thread |
| **Inspect / edit** the paused state | ✅ `get_state` / `update_state` operate on the thread |

Compile with a checkpointer and *always* pass a `thread_id`:

```python
from langgraph.checkpoint.memory import MemorySaver   # dev/tests
# from langgraph.checkpoint.postgres import PostgresSaver  # production

graph = builder.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "review-session-42"}}
```

> 🐛 If you forget the checkpointer, `interrupt()` raises (or in some setups silently can't resume). "It worked in a notebook but not in prod" is almost always a missing/in-memory checkpointer — `MemorySaver` doesn't survive a restart; use `PostgresSaver`/`SqliteSaver` in production. See [01-checkpointing](./01-checkpointing.md).

### Two ways to pause

```mermaid
flowchart LR
    subgraph Dynamic["Dynamic — interrupt() inside a node"]
      A["node runs"] --> B["interrupt(payload)"]
      B --> C{"resumed?"}
      C -->|no| STOP1([pause + persist])
      C -->|"yes, Command(resume=v)"| D["interrupt() returns v"]
    end
    subgraph Static["Static — interrupt_before / interrupt_after"]
      E["compile(interrupt_before=['act'])"] --> F["graph stops BEFORE 'act'"]
      F --> G["inspect/edit via get_state/update_state"]
      G --> H["resume: invoke(None, config)"]
    end
```
*Notice: dynamic interrupts carry a **payload** and are resumed with a **value**; static interrupts are just breakpoints — you resume by invoking with `None` (after optionally editing state).*

- **Dynamic (`interrupt()`):** Pause *conditionally*, from data only known at runtime, and pass a rich payload ("here's the email I want to send — ok?"). Resume injects a value.
- **Static (`interrupt_before` / `interrupt_after`):** Declare breakpoints at compile time around specific nodes. No payload; you read/modify state externally, then resume with `invoke(None, config)`. Great for debugging and "always review before this node" gates.

---

## 💻 Code Examples

### 1. Minimal dynamic interrupt + resume

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver


class State(TypedDict):
    draft: str


def human_review(state: State) -> dict:
    # Pause here. The dict is the payload surfaced to the reviewer.
    decision = interrupt({"action": "approve_draft", "draft": state["draft"]})
    # On resume, `decision` IS whatever we passed to Command(resume=...).
    return {"draft": decision}


builder = StateGraph(State)
builder.add_node("human_review", human_review)
builder.add_edge(START, "human_review")
builder.add_edge("human_review", END)

graph = builder.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "t1"}}

# 1) Run until the interrupt.
result = graph.invoke({"draft": "Hi Sam, your refund is approved."}, config)
print(result["__interrupt__"])   # → payload shown to the human

# 2) Human approves with an edited draft → resume.
final = graph.invoke(Command(resume="Hi Sam, your refund of $40 is approved."), config)
print(final["draft"])            # → the resumed value
```

> 🧠 The first `invoke` returns a dict containing `"__interrupt__"` (a list of pending `Interrupt` objects). You detect a pause by checking for that key — then resume on the **same `thread_id`**.

### 2. Approve / Edit / Reject gate

The canonical HITL decision has three branches. Encode them in the resume value and let the node act on it.

```mermaid
stateDiagram-v2
    [*] --> Propose
    Propose --> Review: interrupt(proposed_action)
    Review --> Approve: resume = {"type":"approve"}
    Review --> Edit: resume = {"type":"edit", "value":...}
    Review --> Reject: resume = {"type":"reject", "reason":...}
    Approve --> Execute
    Edit --> Execute: with edited args
    Reject --> Replan: feed reason back to the agent
    Execute --> [*]
    Replan --> Propose: bounded by attempts < max
```
*Notice: **reject loops back** to re-propose — so bound it with an attempt counter, exactly like a [retry loop](./05-retry-loops.md), or it can cycle forever.*

```python
from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

MAX_REVISIONS = 3


class State(TypedDict):
    proposed: str
    final: Optional[str]
    attempts: int
    feedback: Optional[str]


def propose(state: State) -> dict:
    # In reality an LLM drafts here, optionally using prior feedback.
    text = state["proposed"]
    if state.get("feedback"):
        text = f"{text} (revised per: {state['feedback']})"
    return {"proposed": text}


def review(state: State) -> Command[Literal["propose", "execute", "__end__"]]:
    decision = interrupt({
        "review": "Approve this action?",
        "proposed": state["proposed"],
        "attempt": state["attempts"],
    })
    kind = decision["type"]

    if kind == "approve":
        return Command(goto="execute")
    if kind == "edit":
        # Human supplied corrected content → execute that directly.
        return Command(goto="execute", update={"proposed": decision["value"]})
    # reject: loop back to propose with feedback — but only if budget remains.
    if state["attempts"] + 1 >= MAX_REVISIONS:
        return Command(goto="__end__", update={"final": None})  # give up
    return Command(
        goto="propose",
        update={"attempts": state["attempts"] + 1, "feedback": decision.get("reason")},
    )


def execute(state: State) -> dict:
    # Actually perform the side effect (send email, run query, ...).
    return {"final": state["proposed"]}


builder = StateGraph(State)
builder.add_node("propose", propose)
builder.add_node("review", review)
builder.add_node("execute", execute)
builder.add_edge(START, "propose")
builder.add_edge("propose", "review")
builder.add_edge("execute", END)
graph = builder.compile(checkpointer=MemorySaver())

cfg = {"configurable": {"thread_id": "aer-1"}}
graph.invoke({"proposed": "Send refund email", "final": None,
              "attempts": 0, "feedback": None}, cfg)

# Reviewer rejects with feedback → graph revises and pauses again:
graph.invoke(Command(resume={"type": "reject", "reason": "Too terse, add the amount."}), cfg)
# Reviewer approves the revision:
out = graph.invoke(Command(resume={"type": "approve"}), cfg)
print(out["final"])
```

> ✅ Using `interrupt()` *and* returning a `Command(goto=..., update=...)` from the same node is a clean, modern way to combine the pause and the routing decision in one place.

### 3. Tool-call confirmation gate

The most common production HITL: an agent proposes a tool call; a human confirms before it runs. The gate sits *between* the model node and the tool node.

```python
from langgraph.types import interrupt

DANGEROUS = {"execute_sql", "send_email", "transfer_funds"}


def confirm_tools(state):
    """Pause if the model wants to call a dangerous tool."""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", []) or []
    risky = [tc for tc in tool_calls if tc["name"] in DANGEROUS]
    if not risky:
        return {}  # nothing to confirm; fall through to the tool node

    decision = interrupt({"pending_tool_calls": risky})
    if decision["type"] == "reject":
        # Don't run the tool; hand the model a message so it can re-plan.
        from langchain_core.messages import ToolMessage
        rejections = [
            ToolMessage(content=f"Rejected by reviewer: {decision.get('reason','')}",
                        tool_call_id=tc["id"])
            for tc in risky
        ]
        return {"messages": rejections}
    if decision["type"] == "edit":
        # Rewrite the tool args before execution (validated upstream!).
        last.tool_calls = decision["edited_tool_calls"]
        return {"messages": [last]}
    return {}  # approve → proceed unchanged to the ToolNode
```

> 🔗 For the agent loop this plugs into, see [06-react-agents](../03-tools-and-agents/06-react-agents.md). LangGraph's prebuilt agents also expose higher-level `interrupt_on={...}` tool policies that wrap this same idea.

### 4. Static breakpoints + editing state with `update_state`

When you want "always stop before the `act` node so an operator can inspect and possibly rewrite state," use static interrupts — no payload, pure breakpoint.

```python
graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["act"],     # pause BEFORE executing 'act'
    # interrupt_after=["plan"],   # or pause AFTER a node produces output
)
cfg = {"configurable": {"thread_id": "ops-7"}}

graph.invoke(initial_input, cfg)          # runs, then stops before 'act'

# Inspect the paused state:
snapshot = graph.get_state(cfg)
print(snapshot.values)                    # current state
print(snapshot.next)                      # → ('act',) the node about to run

# Edit the state before resuming (e.g., fix a tool argument):
graph.update_state(cfg, {"query": "SELECT * FROM users LIMIT 10"})

# Resume by invoking with None — LangGraph continues from the checkpoint:
final = graph.invoke(None, cfg)
```

> 🧠 `update_state` is *time-travel editing*: you reach into the frozen state, change it, and let the graph proceed with your edits. Combined with [persistence](./02-persistence.md), this is also how you debug and replay production runs.

---

## 🌍 Real-World Connection

An enterprise support copilot drafts replies and can issue refunds. Routine replies send automatically; anything touching money hits an `interrupt()` gate that surfaces the proposed refund to a human agent in a review queue. The graph **persists to Postgres** and stops — costing nothing while it waits. The reviewer might **approve** (send as-is), **edit** (correct the amount, then send), or **reject** with feedback that loops the LLM back to redraft (bounded to 3 revisions so a stubborn case escalates to a manager instead of looping forever). Because the resume can happen hours later from a different web request, the *same `thread_id`* is what makes it durable. This is HITL ([concept](../05-reasoning-patterns/05-human-in-the-loop.md)) made concrete with LangGraph primitives.

---

## ✅ Best Practices
- **Always compile with a checkpointer and pass a `thread_id`.** No exceptions for HITL.
- **Put the side effect *after* the gate.** Interrupt *before* you send the email / run the query, never after.
- **Make the payload self-explanatory.** The reviewer sees only what you surface — include the action, the args, and enough context to judge.
- **Validate edited input** on resume. A human (or compromised client) can send anything; treat `Command(resume=...)` values as untrusted.
- **Bound the reject→retry loop** with an attempt counter, then escalate (see [05-retry-loops](./05-retry-loops.md)).
- **Use a durable checkpointer in production** (`PostgresSaver`/`SqliteSaver`); `MemorySaver` loses everything on restart.
- **Account for re-execution:** code *before* `interrupt()` in the same node re-runs on resume. Keep pre-interrupt work side-effect-free.

## ❌ Anti-Patterns
- ❌ **Blocking on `input()` / `time.sleep`** inside a node to "wait for a human." Defeats durability and ties up a worker.
- ❌ **No checkpointer**, then wondering why resume starts a fresh run.
- ❌ **Performing the irreversible action before asking.** Confirm-then-act, never act-then-confirm.
- ❌ **Unbounded reject loop.** A reviewer who keeps rejecting can spin the LLM forever — cap it.
- ❌ **Side effects before `interrupt()` in the same node** (e.g., charging a card, then pausing) — they'll fire again on resume.
- ❌ **Reusing one `thread_id` across unrelated reviews**, mixing their state.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Resume starts over instead of continuing | Different/missing `thread_id`, or no checkpointer | Reuse the exact `thread_id`; compile with a checkpointer |
| `interrupt()` raises at runtime | Compiled without a checkpointer | `compile(checkpointer=...)` |
| State edits via `update_state` ignored | Wrong `thread_id`, or reducer merged instead of replaced | Verify config; understand the field's reducer (e.g., `add_messages` appends) |
| Resume works in notebook, fails after deploy/restart | `MemorySaver` (in-RAM) lost the checkpoint | Use `PostgresSaver`/`SqliteSaver` |
| Side effect happens twice | Effect placed before `interrupt()`; node re-runs on resume | Move the effect after the interrupt / into a downstream node |
| Reviewer never sees useful info | Thin/empty interrupt payload | Surface action + args + context in the payload |
| Reject loop never ends | No attempt bound on the loop-back | Add a counter + escalation branch |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build an approve/edit/reject email gate.** A node drafts an email; `interrupt()` surfaces it; resume with `approve` sends, `edit` sends the corrected text, `reject` loops back to redraft using the reason. Bound revisions to 3.
2. **Add a static breakpoint.** Recompile with `interrupt_before=["send"]`, use `get_state` to print `.next`, then `update_state` to tweak the recipient before resuming with `invoke(None, config)`.
3. **Make reject durable across a restart.** Use `SqliteSaver`, interrupt, kill the process, restart it, then resume on the same `thread_id`. Confirm the draft is intact. *Hint: the whole point of the checkpointer.*

---

## 🎯 Key Takeaways
- HITL = **durable pause** (`interrupt()`) + **durable resume** (`Command(resume=value)`), made possible by a **checkpointer** + **`thread_id`**.
- `interrupt()` returns the resumed value; detect a pause via the `"__interrupt__"` key in the result.
- **Static** `interrupt_before` / `interrupt_after` are compile-time breakpoints; resume with `invoke(None, config)`.
- **Approve / edit / reject** is the canonical decision set — reject loops back and must be **bounded**.
- Inspect with `get_state`, rewrite with `update_state` (time-travel editing).
- Confirm-then-act: gate goes *before* the irreversible side effect; keep pre-interrupt code side-effect-free.

## 🔗 Related Topics
- [Human-in-the-Loop (concept)](../05-reasoning-patterns/05-human-in-the-loop.md) — the *why* behind this *how*
- [01-checkpointing](./01-checkpointing.md) & [02-persistence](./02-persistence.md) — the durability layer HITL depends on
- [04-conditional-edges](../06-langgraph-fundamentals/04-conditional-edges.md) — routing approve/edit/reject
- [05-retry-loops](./05-retry-loops.md) — bounding the reject→retry cycle
- [06-react-agents](../03-tools-and-agents/06-react-agents.md) — where a tool-confirmation gate plugs in
- [10-durable-execution](./10-durable-execution.md) & [11-long-running-workflows](./11-long-running-workflows.md) — pauses that span hours/days

## 📚 Interview Notes / Further Reading
- *"Why does HITL require a checkpointer?"* → The graph must persist its full state at the interrupt so the run can outlive the process and be resumed exactly where it paused; the checkpointer also backs `get_state`/`update_state` for review and editing.
- *"`interrupt()` vs `interrupt_before`?"* → `interrupt()` is dynamic (runtime, conditional, carries a payload, resumed with a value via `Command(resume=...)`); `interrupt_before`/`interrupt_after` are static compile-time breakpoints around named nodes, resumed with `invoke(None, config)`.
- *"How do you implement approve/edit/reject?"* → Encode the decision in the resume value; the node branches: approve → proceed, edit → apply edited args then proceed, reject → loop back to re-propose (bounded) feeding the reason as context.
- *"What's a gotcha with `interrupt()`?"* → Code *before* the interrupt in the same node re-executes on resume — so keep side effects out of that region, and put the irreversible action *after* the gate.
- Docs: [LangGraph Human-in-the-loop / Interrupts](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/), [Why use checkpointers](https://langchain-ai.github.io/langgraph/concepts/persistence/).
