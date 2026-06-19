# Retry Loops in Graphs

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md), [Checkpointing](./01-checkpointing.md), [Self-Correction](../05-reasoning-patterns/04-self-correction.md)
> **You'll be able to:** make a graph survive flaky tools, model timeouts, and parse failures — using LangGraph's built-in `RetryPolicy` for transient errors and an explicit, **bounded** retry loop (counter in state + conditional edge) for everything else, with dead-letter / fallback paths.

## 📌 What You'll Learn
- The two layers of retry in LangGraph: the **declarative `RetryPolicy`** on a node vs. an **explicit graph loop** you wire yourself — and when to reach for each.
- How to distinguish **transient** (retry it) from **permanent** (don't) errors, and why that single distinction drives the whole design.
- How to implement a retry loop as a **back-edge + a retry counter in state** that is *always bounded* so it can never spin forever.
- **Exponential backoff** (with jitter) and how to add it inside a node.
- **Dead-letter / fallback paths**: what to do when retries are exhausted (degrade gracefully instead of crashing).
- How retries interact with **checkpointing** (pending writes, resume-from-failure) — they're allies, not rivals.

## 🧠 Intuition First (Why This Exists)

Every real LLM system is built on top of things that **fail intermittently**: model APIs rate-limit you (HTTP 429), networks blip, a tool's backend has a 5-second hiccup, and the model occasionally returns JSON with a trailing comma that your parser chokes on. None of these mean your program is *wrong*. They mean the world is noisy. A production graph that falls over the first time a model call times out is a toy.

A **retry loop** is the graph's answer to noise: *"if this step failed in a way that might succeed next time, try it again — but not forever."* That last clause is the whole ballgame. An unbounded retry is how you turn a transient blip into an infinite loop, a runaway bill, and a pager at 3 a.m. So the discipline of this lesson is: **every retry path has a counter, and every counter has a ceiling, and when you hit the ceiling you go somewhere safe.**

> 🧠 **Analogy — calling a busy phone line.** You dial a number and get a busy signal. You don't conclude the number is disconnected (that would be treating a *transient* failure as *permanent*). You wait a moment and redial. If it's busy again, you wait a *little longer* (backoff). But you don't redial 10,000 times — after, say, five attempts you give up and **leave a voicemail or try the backup number** (the dead-letter / fallback path). Retrying a *disconnected* number, by contrast, is pointless — that's a permanent error, and no amount of redialing fixes it. The entire skill is telling "busy" apart from "disconnected," and knowing when to stop.

**What life was like before this was a pattern.** People wrapped every node body in a hand-rolled `for attempt in range(3): try/except` with a bare `time.sleep`, retried on *every* exception (including bugs that would never succeed), had no shared notion of "how many times have we tried," and no clean place to put the "we gave up" logic. LangGraph gives you two clean tools instead: a **declarative `RetryPolicy`** for the common transient case, and **state + conditional edges** for retries that need to *think* (e.g., feed the error back to the model so it fixes its own output — which is exactly [self-correction](../05-reasoning-patterns/04-self-correction.md) expressed as a graph).

## 🏗️ Mental Model — Two Layers of Retry

```mermaid
flowchart TB
    subgraph L1["Layer 1 · Declarative RetryPolicy (transient errors)"]
        direction TB
        RP["add_node(name, fn, retry_policy=RetryPolicy(...))<br/>LangGraph re-runs the node attempt automatically,<br/>with backoff, on matching exceptions.<br/>The graph topology does NOT change."]
    end
    subgraph L2["Layer 2 · Explicit retry LOOP (errors that need logic)"]
        direction TB
        EL["A node catches the error, writes it + a counter to STATE,<br/>and a conditional edge routes BACK to the node<br/>(or to a fallback). YOU see the error in the graph."]
    end

    Q{"Is the failure<br/>purely transient<br/>(429 / network / 5xx)?"}
    Q -->|"Yes — just try again"| L1
    Q -->|"No — need to adapt,<br/>repair input, or branch"| L2

    classDef l1 fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef l2 fill:#fff3cd,stroke:#f57f17,color:#000
    class RP l1
    class EL l2
```
*Notice the dividing line is **"does the retry need to change anything?"** A network blip needs no logic — just re-run the same node, so use the **declarative** `RetryPolicy` and keep your graph clean. But if the retry must *feed the error back to the model so it fixes its JSON*, or *fall back to a cheaper model*, or *count attempts and branch* — that logic has to live in the graph as nodes/edges/state. Most production graphs use **both** layers.*

Hold these two sentences and the rest is detail:
1. **`RetryPolicy` = "re-run this exact node, automatically, on these exceptions."** Invisible in the topology; great for transient I/O.
2. **A retry loop = "a back-edge guarded by a counter and a condition."** Visible in the topology; required whenever the retry must adapt, escalate, or be reasoned about.

## ⚙️ How It Works

### Step 1 — Classify the error: transient vs. permanent

This taxonomy (straight from the LangGraph "thinking in graphs" guidance) determines *who fixes the error* and therefore *which mechanism* you use:

| Error class | Example | Who fixes it | Strategy |
|---|---|---|---|
| **Transient** | 429 rate limit, connection reset, 5xx, timeout | The system, by waiting | `RetryPolicy` (auto re-run + backoff) |
| **LLM-recoverable** | Tool raised a usable error, model emitted bad JSON | The LLM, by seeing the error | Store error in state → loop back to the model |
| **User-fixable** | Missing account ID, ambiguous request | A human | Pause with [`interrupt()`](./09-human-approval-flows.md) |
| **Permanent (this call)** | 400 bad request, 401/403 auth, schema mismatch | A developer | **Do not retry** — fail fast / dead-letter |
| **Unexpected** | A genuine bug (`KeyError`, `TypeError`) | A developer | Let it bubble up so you can debug |

> 🎯 **The one rule that prevents most outages:** *only retry errors that a future attempt could plausibly fix.* Retrying a 400 (your request is malformed) or a 401 (your key is wrong) just burns time and money and hides the real bug. This is why LangGraph's default `retry_on` deliberately **excludes** `ValueError`, `TypeError`, `KeyError`, `ArithmeticError`, etc. — those almost always mean *your code is wrong*, not *the world is noisy*.

### Step 2 — Layer 1: the declarative `RetryPolicy`

For transient I/O, attach a policy to the node. LangGraph handles the loop, the sleeping, and the backoff for you.

```mermaid
stateDiagram-v2
    [*] --> attempt
    attempt --> success: node returns
    attempt --> classify: exception raised
    classify --> backoff: retry_on matches AND attempts < max_attempts
    classify --> raise: not retryable OR attempts exhausted
    backoff --> attempt: wait (interval grows × backoff_factor, capped at max_interval)
    success --> [*]
    raise --> [*]: error propagates (or hits error_handler)

    note right of backoff
        Wait grows exponentially:
        initial_interval × backoff_factor^(n-1)
        capped at max_interval, with jitter.
    end note
```
*Notice this loop is **internal to the node** — the graph's edges don't change. From the rest of the graph's perspective, the node either eventually succeeds or finally raises. The `max_attempts` ceiling is what guarantees the loop terminates.*

`RetryPolicy` lives in `langgraph.types`. Its key fields:

| Field | Meaning | Typical value |
|---|---|---|
| `max_attempts` | Total tries (including the first) before giving up | `3`–`5` |
| `initial_interval` | Seconds before the **first** retry | `0.5`–`1.0` |
| `backoff_factor` | Multiplier applied each retry (exponential) | `2.0` |
| `max_interval` | Cap on the wait so it can't grow unbounded | `30`–`60` |
| `jitter` | Add randomness to avoid a thundering herd | `True` |
| `retry_on` | Which exceptions to retry (type, tuple, or predicate) | a specific exception type |

### Step 3 — Layer 2: the explicit, bounded retry loop

When the retry needs *logic* — repair the input, feed the error to the model, escalate to a fallback — you build the loop out of graph primitives. The anatomy is always the same four pieces:

```mermaid
flowchart TD
    START([START]) --> DO["work node<br/>(call tool / model / parse)<br/>on failure: write {error, attempts+1} to state"]
    DO --> R{"route_on_result<br/>(conditional edge)"}
    R -->|"succeeded"| OK([END · success])
    R -->|"failed AND attempts &lt; MAX"| DO
    R -->|"failed AND attempts ≥ MAX"| DL["fallback / dead-letter node<br/>(degrade gracefully, log, alert)"]
    DL --> ENDF([END · handled])

    classDef work fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef guard fill:#fff3cd,stroke:#f57f17,color:#000
    classDef dl fill:#f8d7da,stroke:#c62828,color:#000
    class DO work
    class R guard
    class DL,ENDF dl
```
*Notice the **three** outgoing branches from the router, not two. "Succeeded" and "retry" are obvious; the third — **"failed and out of retries → dead-letter"** — is the one beginners forget, and its absence is exactly what turns a retry loop into an infinite loop. The `attempts < MAX` guard on the back-edge is the bound.*

The four pieces:
1. **A counter in state** (`attempts: int`) — incremented on each failure.
2. **A work node** that does the risky thing inside a `try/except`; on failure it records the error and bumps the counter (it does *not* re-raise — it returns a partial state update).
3. **A conditional edge** that reads the state and returns `"retry"`, `"done"`, or `"give_up"`.
4. **A dead-letter / fallback node** for the "give up" branch.

## 💻 Code Examples

> 💡 Requires `langgraph` and a provider package — see [Environment Setup](../00-foundations/06-environment-setup.md). Imports follow the [handbook conventions](../../CONVENTIONS.md).

### 1. Layer 1 — declarative `RetryPolicy` for a flaky tool/model (the 90% case)

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import RetryPolicy
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
import httpx  # for the exception type we choose to retry on

class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

def call_model(state: State) -> dict:
    # No try/except here — LangGraph's RetryPolicy wraps the whole node attempt.
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node(
    "call_model",
    call_model,
    # Retry transient failures with EXPONENTIAL BACKOFF, but cap attempts.
    retry_policy=RetryPolicy(
        max_attempts=4,            # hard ceiling — the loop CANNOT run forever
        initial_interval=0.5,      # first retry after 0.5s
        backoff_factor=2.0,        # then 1.0s, 2.0s, ... (exponential)
        max_interval=30.0,         # never wait more than 30s
        jitter=True,               # spread retries out to avoid a thundering herd
        retry_on=(httpx.HTTPStatusError, httpx.TransportError),  # transient only
    ),
)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", END)
graph = builder.compile()

print(graph.invoke({"messages": [HumanMessage("Say hi.")]})["messages"][-1].content)
# If the API blips with a 5xx/connection error, LangGraph silently retries with
# backoff. If it's STILL failing after 4 attempts, the exception propagates.
```

> ✅ Reach for `RetryPolicy` first. It's one argument, it's correct, and it keeps your graph diagram readable. The default `retry_on` already does the smart thing (retries most network errors and HTTP 5xx, skips `ValueError`/`TypeError`/etc.) — only override it when you have a specific exception in mind.

### 2. Layer 2 — an explicit, bounded retry loop with a state counter

Here the parse can fail in a way we want to *react* to (log it, count it, and eventually fall back). This is the canonical hand-wired loop.

```python
from typing import Annotated, Optional, TypedDict
from langgraph.graph import StateGraph, START, END

MAX_RETRIES = 3  # the BOUND — single source of truth for the ceiling

class State(TypedDict):
    raw: str                       # input to parse
    result: Optional[dict]         # parsed output (None until success)
    attempts: int                  # ← the loop counter lives in STATE
    last_error: Optional[str]      # most recent failure (useful for the model / logs)

def parse_node(state: State) -> dict:
    """Risky work. On failure, RECORD it and bump the counter — do NOT re-raise."""
    try:
        # Pretend this is brittle: only succeeds on the 3rd attempt for the demo.
        if state["attempts"] < 2:
            raise ValueError("could not parse payload")
        return {"result": {"ok": True}, "last_error": None}
    except Exception as e:
        # Return a PARTIAL update; the reducer (default = overwrite) applies it.
        return {"attempts": state["attempts"] + 1, "last_error": str(e)}

def fallback_node(state: State) -> dict:
    """Dead-letter / graceful-degradation branch when retries are exhausted."""
    # In production: emit a metric, write to a dead-letter queue, page on-call, etc.
    return {"result": {"ok": False, "reason": f"gave up after {state['attempts']} tries"}}

def route_after_parse(state: State) -> str:
    """The guard. THREE outcomes — note the bounded back-edge."""
    if state.get("result") is not None:        # success path
        return "done"
    if state["attempts"] < MAX_RETRIES:        # bounded retry
        return "retry"
    return "give_up"                           # exhausted → dead-letter

builder = StateGraph(State)
builder.add_node("parse", parse_node)
builder.add_node("fallback", fallback_node)
builder.add_edge(START, "parse")
builder.add_conditional_edges(
    "parse",
    route_after_parse,
    {"retry": "parse", "done": END, "give_up": "fallback"},  # ← back-edge = the loop
)
builder.add_edge("fallback", END)
graph = builder.compile()

out = graph.invoke({"raw": "...", "result": None, "attempts": 0, "last_error": None})
print(out["result"], "in", out["attempts"], "attempts")
# -> {'ok': True} in 2 attempts   (succeeded before exhausting the budget)
```

> 🐛 **The counter MUST be in the durable state, not a Python variable.** A module-level `attempts = 0` is shared across every concurrent run and is wiped on resume from a checkpoint. Putting it in `State` makes it per-thread and survives a crash/resume — see [Checkpointing](./01-checkpointing.md).

### 3. LLM-recoverable errors — feed the error back so the model fixes itself

This is the most powerful retry: instead of re-running blindly, you hand the model its own mistake. It's [self-correction](../05-reasoning-patterns/04-self-correction.md) as a graph loop, and `Command` lets one node update state *and* choose the next node in a single return.

```python
from typing import Annotated, Optional, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage
import json

MAX_REPAIRS = 3

class State(TypedDict):
    messages: Annotated[list, add_messages]
    parsed: Optional[dict]
    repairs: int

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

def generate(state: State) -> dict:
    return {"messages": [model.invoke(state["messages"])]}

def validate(state: State) -> Command[Literal["generate", "__end__"]]:
    """Try to use the model's output. If it's malformed, loop back WITH the error,
    so the model can see exactly what went wrong — but only up to MAX_REPAIRS."""
    text = state["messages"][-1].content
    try:
        parsed = json.loads(text)            # the validation step
        return Command(update={"parsed": parsed}, goto="__end__")
    except json.JSONDecodeError as e:
        if state["repairs"] >= MAX_REPAIRS:   # BOUND: stop repairing eventually
            # Give up gracefully rather than loop forever on stubborn output.
            return Command(update={"parsed": None}, goto="__end__")
        # Append a corrective instruction and bump the counter, then loop back.
        nudge = HumanMessage(f"That was not valid JSON ({e}). Reply with ONLY valid JSON.")
        return Command(update={"messages": [nudge], "repairs": state["repairs"] + 1},
                       goto="generate")

builder = StateGraph(State)
builder.add_node("generate", generate)
builder.add_node("validate", validate)
builder.add_edge(START, "generate")
builder.add_edge("generate", "validate")
# `validate` routes itself via Command(goto=...), so no add_conditional_edges needed.
graph = builder.compile()

result = graph.invoke({
    "messages": [HumanMessage('Return a JSON object: {"city": "...", "temp_c": ...}')],
    "parsed": None, "repairs": 0,
})
print(result["parsed"])  # a dict, after at most MAX_REPAIRS correction rounds
```

*Notice `Command(update=..., goto=...)` collapses "change the state" and "decide the next node" into one return value — perfect for a node whose whole job is to inspect a result and branch. The `repairs` counter bounds it.*

### 4. Backoff + fallback model: retry the expensive model, then degrade to a cheaper one

A realistic production node combines **in-node backoff** (for transient failures) with a **fallback** (for exhaustion).

```python
import time, random
from typing import Optional, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

primary = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
cheap   = ChatAnthropic(model="claude-haiku-4-5", temperature=0)  # cheaper fallback

class State(TypedDict):
    prompt: str
    answer: Optional[str]
    used_fallback: bool

def call_with_backoff(model, prompt, *, max_attempts=4, base=0.5, cap=30.0):
    """Manual exponential backoff WITH jitter and a hard attempt ceiling.
    (Prefer RetryPolicy for simple cases; do this only when you need custom control.)"""
    for attempt in range(max_attempts):
        try:
            return model.invoke([HumanMessage(prompt)]).content
        except Exception:
            if attempt == max_attempts - 1:
                raise                      # exhausted → let caller handle the fallback
            delay = min(cap, base * (2 ** attempt))      # exponential growth
            delay += random.uniform(0, delay * 0.25)     # ±jitter (thundering-herd guard)
            time.sleep(delay)

def answer_node(state: State) -> dict:
    try:
        return {"answer": call_with_backoff(primary, state["prompt"]), "used_fallback": False}
    except Exception:
        # Primary exhausted its retries → DEGRADE to the cheaper model instead of failing.
        try:
            return {"answer": call_with_backoff(cheap, state["prompt"]), "used_fallback": True}
        except Exception:
            # Even the fallback failed → dead-letter: return a safe, explicit failure.
            return {"answer": "Service temporarily unavailable. Please try again.",
                    "used_fallback": True}

builder = StateGraph(State)
builder.add_node("answer", answer_node)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
graph = builder.compile()

out = graph.invoke({"prompt": "Summarize LangGraph in one line.", "answer": None,
                    "used_fallback": False})
print(out["answer"], "| fallback:", out["used_fallback"])
```

> ✅ **Backoff math to memorize:** wait *n* = `min(max_interval, initial × backoff_factor^(n−1))`, plus jitter. With `initial=0.5, factor=2`: 0.5s, 1s, 2s, 4s… Jitter (±25%) matters at scale — without it, a fleet of workers that all got rate-limited at the same instant will all retry at the *same* instant and re-trigger the limit (the "thundering herd").

### 5. `error_handler` — a declarative compensation branch after retries (langgraph ≥ 1.2)

If you're on a recent LangGraph, you can attach an `error_handler` that runs *after* `RetryPolicy` is exhausted — a clean way to express the dead-letter branch without wiring it into edges.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import RetryPolicy, Command
from langgraph.errors import NodeError   # available on langgraph >= 1.2

class State(TypedDict):
    status: str

def charge_payment(state: State) -> dict:
    raise ConnectionError("payment gateway unreachable")  # always fails, for demo

def payment_error_handler(state: State, error: NodeError) -> Command:
    # Runs ONLY after RetryPolicy gives up. Compensate + route somewhere safe.
    return Command(update={"status": f"compensated: {error.error}"}, goto="finalize")

def finalize(state: State) -> dict:
    return {"status": state["status"] + " | finalized"}

builder = StateGraph(State)
builder.add_node(
    "charge", charge_payment,
    retry_policy=RetryPolicy(max_attempts=3, retry_on=ConnectionError),
    error_handler=payment_error_handler,   # declarative dead-letter
)
builder.add_node("finalize", finalize)
builder.add_edge(START, "charge")
builder.add_edge("finalize", END)
graph = builder.compile()

print(graph.invoke({"status": "start"}))
# -> {'status': 'compensated: ... | finalized'}  (never crashed)
```

## 🌍 Real-World Connection

A document-extraction pipeline ingests thousands of invoices a day. The **OCR-call node** wraps a third-party API that occasionally 429s under load → a `RetryPolicy(max_attempts=5, backoff_factor=2, jitter=True, retry_on=httpx.HTTPStatusError)` absorbs those blips invisibly. The **extract node** asks a model for structured fields; when the model returns malformed JSON, a bounded repair loop (max 3) feeds the schema error back so the model fixes itself. When *both* are exhausted on a given invoice, a **dead-letter node** drops that invoice into a "needs human review" queue with the captured `last_error`, emits a metric, and the pipeline keeps processing the other 9,999 — one poison document never stalls the batch. Because every node runs under a [checkpointer](./01-checkpointing.md), a mid-batch deploy resumes from the last completed step rather than re-OCR-ing everything (and re-paying for it). That's the difference between a demo and a system: **noise is expected, bounded, and routed — never fatal.**

## ✅ Best Practices
- **Classify before you retry.** Transient → `RetryPolicy`; LLM-recoverable → loop back with the error; user-fixable → `interrupt()`; permanent/bug → fail fast. Don't retry a 400 or a `KeyError`.
- **Bound every loop.** A retry counter in **state** plus a `max_attempts`/`MAX_RETRIES` ceiling on the back-edge. No exceptions.
- **Always have a third branch.** Success, retry, *and* give-up (dead-letter/fallback). The give-up branch is what prevents infinite loops.
- **Use exponential backoff with jitter** for anything network-bound — and cap the interval (`max_interval`).
- **Capture the error in state** (`last_error`) so the model can repair, and so humans can debug the dead-letter queue.
- **Prefer `RetryPolicy` over hand-rolled `try/except` loops** for the simple transient case — it's less code and it's correct.
- **Lean on the checkpointer.** Pending writes mean successful sibling nodes don't re-run on resume; retries and durability reinforce each other.
- **Degrade gracefully.** A fallback model, a cached answer, or a clear "try again later" beats a 500.

## ❌ Anti-Patterns
- ❌ **Unbounded retry** (`while True` / back-edge with no counter) — the #1 cause of runaway graphs and bills.
- ❌ **Retrying every exception**, including `ValueError`/`TypeError`/auth errors — you mask bugs and waste money on calls that can never succeed.
- ❌ **Storing the counter in a module/global variable** — not per-thread, not checkpoint-safe, races under concurrency.
- ❌ **Re-raising inside the work node when you mean to loop** — if you want a graph loop, *return* the error to state; if you want to abort, *raise*. Mixing them gives you neither.
- ❌ **`time.sleep` with a fixed delay and no cap/jitter** — fragile under load; reach for `RetryPolicy` or proper backoff.
- ❌ **No dead-letter path** — "it'll probably succeed eventually" is how a transient failure becomes a permanent hang.
- ❌ **Retrying non-idempotent side effects blindly** — retrying "charge the card" without an idempotency key can double-charge. Make the operation idempotent first.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `GraphRecursionError` / runs forever | Back-edge with no counter, or guard never returns the give-up branch | Add `attempts` to state; ensure the router returns `"give_up"` when `attempts >= MAX` |
| Retries on errors that never succeed (e.g. 401, bad schema) | `retry_on` too broad, or retrying a permanent error | Narrow `retry_on` to transient types; fail fast on 4xx/auth/parse-of-bug |
| Counter resets every attempt | Counter held in a local/global var, or overwritten incorrectly | Keep `attempts` in `State`; increment via the returned partial update |
| All workers retry at the exact same moment, re-triggering the limit | No jitter on backoff | Set `jitter=True` (or add ±25% randomness manually) |
| Same expensive node re-runs fully on resume after a crash | Expecting retries to checkpoint mid-node | Node attempts aren't individually checkpointed; rely on **pending writes** for *sibling* nodes, and keep nodes small |
| Double side effects (e.g. duplicate emails/charges) on retry | Non-idempotent operation retried | Add an idempotency key / dedupe; only retry idempotent work |
| Error swallowed, graph "succeeds" with garbage | `try/except` returns success-shaped state on failure | On failure, write to `last_error` and route to retry/fallback — never fabricate a success |
| `interrupt()` would be better but you're looping forever asking the model | The error is actually **user-fixable**, not LLM-recoverable | Pause with [`interrupt()`](./09-human-approval-flows.md) and ask the human instead of retrying |

## 🛠️ Exercise / Mini-Challenge

1. **Declarative first.** Take the example-1 graph and force failures: make `call_model` raise `httpx.TransportError` on the first two calls, succeed on the third (use a counter you increment in a closure for the demo). Confirm the `RetryPolicy(max_attempts=4)` masks the failures. Then set `max_attempts=2` and confirm the exception now propagates.
2. **Bound a loop.** Build the example-2 graph but *remove* the `"give_up"` branch (route only `"done"`/`"retry"`) and make `parse_node` always fail. Run it and observe the `GraphRecursionError`. Now add the bound back and watch it land in `fallback`. Write one sentence explaining what the third branch bought you.
3. **Self-repair.** Extend example 3: instead of `json.loads`, validate against a Pydantic schema with `model.with_structured_output(...)` and loop back with the *validation* error message. Cap repairs at 3 and assert the loop terminates even if the model is stubborn.
4. **Backoff math.** Without running anything, compute the wait before attempts 2, 3, and 4 for `RetryPolicy(initial_interval=0.5, backoff_factor=2.0, max_interval=3.0)`. (Answer below.)

<details>
<summary>💡 Solution sketch (4)</summary>

Waits before each retry: attempt 2 → `0.5`s, attempt 3 → `1.0`s, attempt 4 → `min(3.0, 2.0)=2.0`s. If there were a 5th, it'd be `min(3.0, 4.0)=3.0`s — the cap kicks in. Add ±25% jitter on top of each.
</details>

## 🎯 Key Takeaways
- Production graphs run on flaky dependencies; **retry loops** are how a graph treats noise as expected rather than fatal — but **only bounded** retries are safe.
- **Two layers:** declarative `RetryPolicy` (auto re-run + backoff for transient I/O, topology unchanged) and explicit retry loops (counter in state + conditional edge, for retries that need logic).
- **Classify the error first:** transient → retry; LLM-recoverable → loop back with the error (self-correction); user-fixable → `interrupt()`; permanent/bug → fail fast.
- A correct retry loop has **three** branches — success, bounded retry, and **dead-letter/fallback** — and a counter that lives in **durable state**.
- **Backoff = `min(cap, initial × factor^(n−1))` + jitter.** Cap it and jitter it.
- Retries and **checkpointing** reinforce each other: pending writes avoid re-running successful siblings on resume; the counter survives crashes.

## 🔗 Related Topics
- [Self-Correction](../05-reasoning-patterns/04-self-correction.md) — the conceptual pattern behind "loop back with the error."
- [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) · [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — the primitives the explicit loop is built from.
- [Checkpointing](./01-checkpointing.md) · [Durable Execution](./10-durable-execution.md) — pending writes, resume-from-failure, fault tolerance.
- [Evaluation Loops](./06-evaluation-loops.md) · [Reflection Loops](./07-reflection-loops.md) — the same bounded-loop skeleton applied to *quality* rather than *errors*.
- [Human-Approval Flows](./09-human-approval-flows.md) — what to do when the error is user-fixable.
- [Guardrails](../10-observability-and-evaluation/05-guardrails.md) — validating outputs that often feed a retry/repair loop.
- 📒 [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: How do you stop a retry loop from running forever?** *Put a counter in the graph state and add a conditional edge whose back-edge is guarded by `attempts < MAX`; when exhausted, route to a dead-letter/fallback node. For declarative retries, `RetryPolicy.max_attempts` is the ceiling.*
- **Q: When do you use `RetryPolicy` vs. a hand-wired loop?** *`RetryPolicy` for transient I/O that just needs re-running with backoff (topology unchanged). A hand-wired loop when the retry must adapt — feed the error back to the model, escalate to a fallback, or branch on attempt count.*
- **Q: How do you tell transient from permanent errors, and why does it matter?** *Transient (429/5xx/network/timeout) can succeed on retry; permanent (400/401/schema mismatch/code bugs) can't. Retrying permanent errors wastes money and hides bugs — which is why LangGraph's default `retry_on` excludes `ValueError`/`TypeError`/etc.*
- **Q: What is exponential backoff with jitter and why both?** *Backoff = exponentially increasing waits (`initial × factor^n`, capped) to give a struggling dependency room to recover; jitter = added randomness so a fleet of clients doesn't retry in lockstep and re-trigger the limit (thundering herd).*
- **Q: How do retries interact with checkpointing?** *Pending writes persist successful sibling-node outputs within a superstep, so on resume they don't re-run; the retry counter in state survives crashes. Retries handle transient failure; checkpointing handles durability — together they make the graph fault-tolerant.*
- **Q: What's the danger of retrying non-idempotent operations?** *Duplicate side effects (double charges/emails). Make the operation idempotent (idempotency key/dedupe) before enabling retries.*
- **Further reading:** LangGraph docs on [fault tolerance & retries](https://docs.langchain.com/oss/python/langgraph/fault-tolerance) and the error-handling taxonomy in [thinking in LangGraph](https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph).
