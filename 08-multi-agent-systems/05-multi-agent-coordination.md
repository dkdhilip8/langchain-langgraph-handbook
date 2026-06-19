# Multi-Agent Coordination

> **Level:** 🔴 Advanced
> **Section:** 08-multi-agent-systems · **Prerequisites:** [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md), [02 · Supervisor Patterns](./02-supervisor-patterns.md), [03 · Swarm Architectures](./03-swarm-architectures.md), [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md), [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md)
> **You'll be able to:** design the *glue* that makes any multi-agent topology actually work — shared state, handoff protocols, context discipline, parallel fan-out with reducers, partial-failure handling, and clean termination.

## 📌 What You'll Learn

- Why **coordination**, not the topology, is where multi-agent systems actually fail in production.
- How to design **shared state** vs **message passing** vs **handoff payloads** — and when each is right.
- The three context strategies — **full history**, **summaries**, **scratchpads** — and how to avoid **context bleed**.
- How to run agents **in parallel** safely with reducers, and how to **aggregate** their results.
- How to handle **partial failure** (one worker crashes) and design **termination/consensus** so the system actually stops.

---

## 🧠 Intuition First (Why This Exists)

You can draw a beautiful supervisor or swarm diagram and still ship something that breaks in week one. Why? Because the *topology* — who talks to whom — is the easy part. The hard part is the **protocol**: *what* information moves between agents, *how much* of it, *what happens when a worker fails*, and *when the whole thing is allowed to stop*.

> 🧠 **Analogy.** A topology is an org chart. Coordination is the company's actual communication culture — the meetings, the handoff docs, the "who owns this" rules, the escalation paths. A perfect org chart with terrible communication is a dysfunctional company. Same with agents.

Here are the four coordination failures that sink real systems — and which section of this file fixes each:

| Failure mode | What it looks like | Fixed in |
|---|---|---|
| **Context bleed** | Agent B gets Agent A's entire scratch reasoning and acts on stale/irrelevant instructions | [Context Strategies](#-context-strategies-full-history-vs-summaries-vs-scratchpads) |
| **State clobbering** | Two parallel agents both write `results`, one silently overwrites the other | [Reducers & Parallelism](#-parallel-agents--reducers) |
| **Partial failure** | One of five researchers throws; the whole run dies (or worse, returns a confidently wrong half-answer) | [Error Handling](#-error-handling--partial-failure) |
| **Runaway / no-stop** | Supervisor and worker ping-pong forever; bill explodes | [Termination](#-termination--consensus) |

This file is the engineering discipline that turns a topology diagram into a system you can run on real traffic.

---

## 🏗️ Mental Model: Three Ways Information Moves

Every multi-agent system moves information between agents in one (or a mix) of three ways. Internalize this picture — it's the spine of the whole file.

```mermaid
flowchart TB
    subgraph SS["① Shared State (the blackboard)"]
        direction LR
        ssa["Agent A"] -->|write| BB[("Shared State<br/>messages · results · plan")]
        ssb["Agent B"] -->|write| BB
        BB -->|read| ssa
        BB -->|read| ssb
    end

    subgraph MP["② Message Passing"]
        direction LR
        mpa["Agent A"] -->|"explicit message<br/>(payload)"| mpb["Agent B"]
    end

    subgraph HO["③ Handoff (transfer control + payload)"]
        direction LR
        hoa["Agent A"] -->|"Command(goto=B,<br/>update={...})"| hob["Agent B"]
    end

    classDef state fill:#e0e7ff,stroke:#4338ca,color:#000
    classDef agent fill:#dcfce7,stroke:#15803d,color:#000
    class BB state
    class ssa,ssb,mpa,mpb,hoa,hob agent
```
*Notice: **shared state** is a blackboard everyone reads/writes (great for parallel work, risky for bleed); **message passing** is an explicit envelope from A to B (clean boundaries, more plumbing); **handoff** is message passing **plus transfer of control** — the LangGraph `Command` does both at once.*

In LangGraph, all three are expressed through **one substrate: graph state**. Shared state is the `StateGraph` schema; a message is a value written under a key; a handoff is `Command(goto=..., update=...)`. The art is deciding **which keys are shared, which are private, and what each handoff carries.**

---

## ⚙️ Shared State Design

Your state schema *is* your coordination contract. Design it deliberately. A good multi-agent state separates **what everyone needs** from **what only one agent needs**.

```python
from typing import Annotated, TypedDict
from operator import add
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class MultiAgentState(TypedDict):
    # --- SHARED: every agent reads these ---
    messages: Annotated[list[AnyMessage], add_messages]  # conversation / running log
    plan: list[str]                                      # the decomposed task
    # --- SHARED RESULTS: parallel workers append here (note the reducer!) ---
    findings: Annotated[list[dict], add]                 # each worker appends its result
    # --- COORDINATION METADATA ---
    active_agent: str                                    # for swarm-style handoffs
    next_worker: str                                     # for supervisor routing
    iterations: int                                      # loop guard for termination
```

Three rules for shared-state design:

1. **Pick a reducer for every key that more than one node writes.** A bare `list[dict]` without `Annotated[..., add]` means the *last writer wins* — silent data loss when agents run in parallel. (See [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md).)
2. **Keep `messages` curated, not everything.** The temptation is to dump every agent's full reasoning into `messages`. Don't — that's how you get context bleed. Put *durable artifacts* (findings, plan, decisions) in their own keys; keep `messages` as the *shared conversation*.
3. **Make private state actually private.** A worker subgraph can have its *own* internal state schema that never leaks to the parent. Only the keys you return are written back.

### Shared vs Private state in subgraphs

```mermaid
flowchart LR
    subgraph Parent["Parent graph state"]
        P["messages · plan · findings"]
    end
    subgraph Worker["Worker subgraph (private state)"]
        W["scratch · tool_calls · draft"]
    end
    P -->|"input: only shared keys"| W
    W -->|"output: only returned keys<br/>(e.g. findings)"| P

    classDef shared fill:#e0e7ff,stroke:#4338ca,color:#000
    classDef priv fill:#fde68a,stroke:#b45309,color:#000
    class P shared
    class W priv
```
*Notice: the worker's `scratch`/`draft` never touch the parent. The parent only sees the curated `findings` the worker chooses to return. This isolation is your single best defense against context bleed.*

---

## 📨 Handoff & Message Protocols

A handoff is the moment control (and some context) moves from one agent to another. The modern LangGraph idiom is a **handoff tool** that returns a `Command`:

```python
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool, ToolRuntime
from langgraph.types import Command


@tool
def transfer_to_writer(runtime: ToolRuntime) -> Command:
    """Hand off to the writer agent once research is complete."""
    # Carry forward ONLY what the writer needs — not the researcher's scratch.
    last_ai = next(
        m for m in reversed(runtime.state["messages"]) if isinstance(m, AIMessage)
    )
    handoff_note = ToolMessage(
        content="Research complete. Handing off to writer with collected findings.",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="writer",                  # transfer control
        update={                        # the handoff payload
            "active_agent": "writer",
            "messages": [last_ai, handoff_note],  # curated, NOT the whole history
        },
        graph=Command.PARENT,           # route in the parent graph
    )
```

The discipline that matters: **a handoff payload is an interface, not a memory dump.** Decide explicitly what the receiver needs. Three payload styles, weakest-coupling last:

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent A
    participant B as Agent B
    Note over A,B: Style 1 — Pass everything (high bleed risk)
    A->>B: full message history + scratch
    Note over A,B: Style 2 — Pass a structured summary
    A->>B: {task, findings[], open_questions[]}
    Note over A,B: Style 3 — Pass a pointer
    A->>B: {artifact_id} → B fetches from store
```
*Notice: style 2 (a structured summary) is the production sweet spot for most systems — enough context to act, little enough to avoid bleed. Style 3 (pass a pointer/ID into a shared store) scales best when artifacts are large, e.g. full documents.*

---

## 🧹 Context Strategies: Full History vs Summaries vs Scratchpads

This is the highest-leverage decision in multi-agent design and the most common source of bugs. *How much conversation does each agent see?*

```mermaid
flowchart TD
    Q{"What does the receiving<br/>agent actually need?"}
    Q -->|"Continuity of a<br/>real conversation"| FH["Full history<br/>(swarm / chat handoffs)"]
    Q -->|"Just the conclusions<br/>of prior work"| SUM["Structured summary<br/>(supervisor → worker)"]
    Q -->|"Its own private<br/>working memory"| SP["Scratchpad<br/>(private subgraph state)"]

    FH --> FHc["✅ coherent UX<br/>❌ token cost, bleed"]
    SUM --> SUMc["✅ cheap, clean<br/>❌ summary may drop detail"]
    SP --> SPc["✅ no bleed at all<br/>❌ needs explicit surfacing"]

    classDef opt fill:#dbeafe,stroke:#1d4ed8,color:#000
    class FH,SUM,SP opt
```

| Strategy | Receiver sees | Use when | Risk |
|---|---|---|---|
| **Full history** | Entire `messages` | Conversational swarm — user must feel continuity | Token cost; bleed of irrelevant detail |
| **Summary** | A compressed artifact (`{task, findings, decisions}`) | Supervisor delegating a fresh sub-task | Over-aggressive summary loses a key fact |
| **Scratchpad** | Its own private state only | Worker doing isolated computation | Caller must explicitly extract the result |

**Avoiding context bleed** in practice:

- ✅ Give each worker a **clean, scoped input** — its sub-task plus only the findings it needs.
- ✅ Keep worker reasoning in **private subgraph state**; return only artifacts.
- ✅ When merging into `messages`, append a **summary message**, not the worker's entire transcript.
- ❌ Don't pipe `state["messages"]` straight into every worker "just in case." That's how a research worker starts arguing about the user's earlier billing question.

> 🔗 This is the multi-agent application of [Context Engineering](../04-memory-and-context/06-context-engineering.md) — the same principles, now across agent boundaries.

---

## 🔀 Parallel Agents & Reducers

The biggest *performance* win in multi-agent systems is **fan-out**: run independent workers at the same time. The biggest *correctness* trap is forgetting that parallel nodes write to the same state. Reducers are how you merge concurrent writes without losing data.

```mermaid
flowchart TD
    S["Supervisor / Planner"] -->|"Send(...)"| R1["Researcher: sub-q 1"]
    S -->|"Send(...)"| R2["Researcher: sub-q 2"]
    S -->|"Send(...)"| R3["Researcher: sub-q 3"]
    R1 -->|"append findings"| AGG[("findings<br/>reducer = add")]
    R2 -->|"append findings"| AGG
    R3 -->|"append findings"| AGG
    AGG --> SYN["Synthesizer"]

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    classDef state fill:#e0e7ff,stroke:#4338ca,color:#000
    class S,SYN sup
    class R1,R2,R3 worker
    class AGG state
```
*Notice: all three researchers write to `findings` concurrently. Because its reducer is `add`, the three lists are **concatenated**, not overwritten. Drop the reducer and you'd keep only whichever node happened to finish last.*

LangGraph's `Send` API launches dynamic, parallel fan-out from a single node:

```python
from langgraph.types import Send


def plan_and_dispatch(state: MultiAgentState):
    """Fan out: one researcher per sub-question, all in parallel."""
    return [
        Send("researcher", {"sub_question": q, "messages": []})
        for q in state["plan"]
    ]
    # Each "researcher" runs concurrently and appends to `findings`
    # (the reducer merges them). The graph waits for ALL before continuing.
```

```python
def researcher(state) -> dict:
    # ... does search + read + synthesize for its single sub_question ...
    result = {"question": state["sub_question"], "answer": "...", "sources": [...]}
    return {"findings": [result]}  # appended via the `add` reducer
```

Key facts about parallel execution:

- A **superstep** runs all dispatched branches before advancing. The synthesizer only runs once *every* researcher returns.
- Use reducers (`add`, `add_messages`, or a custom merge) on **every** key parallel branches touch.
- Parallelism trades **latency for cost** — N workers in parallel finish faster but you pay for N concurrent contexts. (See [04 · Cost Optimization](../11-production/04-cost-optimization.md).)

---

## 🚑 Error Handling & Partial Failure

In a single agent, an error stops one run. In a multi-agent system, the question is sharper: **when worker 3 of 5 fails, what should the other four do?** Three policies:

```mermaid
stateDiagram-v2
    [*] --> Running
    Running --> WorkerFailed: exception in a worker
    WorkerFailed --> FailFast: policy = fail-fast
    WorkerFailed --> Degrade: policy = degrade
    WorkerFailed --> Retry: policy = retry
    FailFast --> [*]: abort whole run
    Degrade --> Aggregate: mark worker as failed,\ncontinue with partial results
    Retry --> Running: retry with backoff (N times)
    Retry --> Degrade: retries exhausted
    Aggregate --> [*]
```
*Notice: the right policy depends on the task. A financial report wants **fail-fast** (a missing section is dangerous). A "gather what you can" research sweep wants **degrade** (4 of 5 findings is still useful). A flaky external API wants **retry** before either.*

A defensive worker that converts crashes into recorded failures (enabling the *degrade* policy):

```python
def safe_researcher(state) -> dict:
    try:
        result = do_research(state["sub_question"])
        return {"findings": [{"status": "ok", **result}]}
    except Exception as e:
        # Don't crash the superstep — record the failure as data.
        return {"findings": [{
            "status": "failed",
            "question": state["sub_question"],
            "error": str(e),
        }]}
```

Then the synthesizer (or supervisor) can *reason about* the failures: re-dispatch them, note the gap in the final report, or escalate to a human.

- ✅ Wrap external/tool-heavy workers so a single failure becomes **data**, not a process crash.
- ✅ Combine with LangGraph **retry policies** and **checkpointing** so a transient failure resumes from the last good state, not from scratch ([07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md), [07 · Durable Execution](../07-langgraph-advanced/10-durable-execution.md)).
- ✅ Make the **supervisor failure-aware**: pass it the list of failed sub-tasks so it can decide whether the overall goal is still achievable.
- ❌ Don't let one worker's unhandled exception silently kill the parallel branch and leave a half-filled `findings` that the writer treats as complete.

---

## 🛑 Termination & Consensus

Every multi-agent loop needs a guaranteed way to stop. A supervisor that always re-delegates, or two swarm agents that keep handing off, will loop until your budget is gone. Build the brake *into the graph*, never trust the LLM to "know when it's done."

```mermaid
flowchart TD
    W["Worker returns to supervisor"] --> C{"Termination check"}
    C -->|"goal satisfied"| DONE["→ END / writer"]
    C -->|"iterations >= MAX"| STOP["→ END (forced)<br/>return best-effort"]
    C -->|"no progress 2x in a row"| STOP
    C -->|"otherwise"| NEXT["→ delegate next worker"]
    NEXT --> W

    classDef stop fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef ok fill:#dcfce7,stroke:#15803d,color:#000
    class STOP stop
    class DONE ok
```
*Notice: there are **three** independent stop conditions — success, an iteration ceiling, and a no-progress detector. Production systems need all three. The LLM's own "I'm done" is one input to the success check, never the only brake.*

```python
MAX_ITERS = 8

def termination_check(state) -> str:
    if state.get("goal_met"):
        return "finish"
    if state["iterations"] >= MAX_ITERS:            # hard ceiling
        return "finish"
    if no_progress(state):                          # stuck detector
        return "finish"
    return "continue"
```

**Consensus** (when multiple agents must *agree*, e.g. a panel of reviewers) is a special termination rule: stop when K of N agree, or when a designated arbiter accepts. Implement it as a node that reads the parallel `findings`/votes and decides — don't bake it into prompts.

---

## 🌍 Real-World Connection

A production "deep research" assistant fans out 6 parallel researcher agents (each on a sub-question), every one writing to a `findings` list via an `add` reducer. Two workers fail (rate-limited search API) — but because each worker is wrapped to record failures as data, the synthesizer sees `4 ok, 2 failed`, re-dispatches the two with backoff, and only *then* hands a curated summary (not the raw transcripts) to the writer. A hard 10-iteration ceiling guarantees the run ends even if a sub-question is genuinely unanswerable. Every one of those decisions — reducer, failure-as-data, summary handoff, iteration ceiling — is a coordination choice, not a topology choice. That's why this file exists.

---

## ✅ Best Practices

- **Design the state schema first.** It's the coordination contract; everything else follows from it.
- **One reducer per shared key.** Especially for anything parallel branches write.
- **Curate handoff payloads.** Pass structured summaries or pointers, not whole transcripts.
- **Keep worker reasoning private.** Subgraph-private state is your anti-bleed firewall.
- **Make failure a first-class value.** Workers return `{status: "failed", ...}` instead of throwing.
- **Three brakes on every loop:** success, iteration ceiling, no-progress.
- **Checkpoint long multi-agent runs** so partial failure resumes instead of restarting ([07](../07-langgraph-advanced/01-checkpointing.md)).

## ❌ Anti-Patterns

- **The everything-state.** One giant `messages` list that every agent reads and writes → guaranteed context bleed.
- **Reducer-less parallelism.** Fanning out workers that all write the same bare key → silent data loss.
- **Trusting the LLM to stop.** No iteration ceiling → runaway cost.
- **Crash-on-first-failure** when the task is "gather what you can."
- **Memory-dump handoffs.** Forwarding the full history to every receiver because deciding what to pass felt like work.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Parallel workers' results partly missing | Shared key has no reducer (last-write-wins) | Add `Annotated[list, add]` (or `add_messages`) |
| Worker B acts on A's irrelevant context | Full history passed in handoff | Pass a structured summary; keep reasoning in private state |
| Run never terminates / budget blown | No iteration ceiling; LLM keeps re-delegating | Add `iterations` guard + no-progress detector |
| One failure kills the whole run | Unhandled exception in a parallel branch | Wrap workers to return failure-as-data; add retry policy |
| Synthesizer treats a half-finished run as complete | No failure signal in `findings` | Include `status` per finding; make synthesizer failure-aware |
| Costs spike when you parallelize | N concurrent contexts each pay full tokens | Cap fan-out width; summarize before parallel handoffs |

## 🛠️ Exercise / Mini-Challenge

1. **Add a reducer, watch it break/fix.** Build a 3-worker fan-out where each writes to `findings: list`. Run it *without* a reducer, observe data loss, then add `Annotated[list, add]` and confirm all three results survive.
2. **Degrade gracefully.** Make one of the three workers raise. Implement the `safe_worker` wrapper so the run completes with `2 ok, 1 failed`, and have the synthesizer mention the gap.
   - *Hint:* return `{"findings": [{"status": "failed", ...}]}` from the `except` block.
3. **Build the brake.** Add an `iterations` counter and a `termination_check` with all three stop conditions to a small supervisor loop. Force a no-progress situation and confirm it still halts.

## 🎯 Key Takeaways

- Topology decides *who talks to whom*; **coordination decides whether it works.**
- The state schema is your coordination contract — design shared vs private keys and reducers deliberately.
- Curated **handoff payloads** (summaries/pointers) beat memory dumps and prevent context bleed.
- **Reducers** make parallel fan-out correct; `Send` makes it dynamic.
- **Failure-as-data** + retry + checkpoints survive partial failure; **three brakes** guarantee termination.

## 🔗 Related Topics

- [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md) — the topologies this glue holds together.
- [02 · Supervisor Patterns](./02-supervisor-patterns.md) · [03 · Swarm Architectures](./03-swarm-architectures.md) — where these protocols are applied.
- [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — the reducer mechanics in depth.
- [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [07 · Durable Execution](../07-langgraph-advanced/10-durable-execution.md) — surviving failure.
- [04 · Context Engineering](../04-memory-and-context/06-context-engineering.md) — context discipline, now across agents.
- [06 · Research Agents](./06-research-agents.md) · [07 · Coding Agents](./07-coding-agents.md) — coordination in two full designs.

## 📚 Interview Notes / Further Reading

- **"Two parallel agents write to the same state key — what happens?"** Without a reducer, last-write-wins (silent loss). With `Annotated[key, reducer]`, writes are merged. Always declare a reducer for keys multiple nodes touch.
- **"How do you prevent context bleed between agents?"** Keep worker reasoning in private subgraph state; pass curated structured summaries (not full transcripts) in handoffs; append summary messages to shared `messages`, not raw worker output.
- **"How do you guarantee a multi-agent loop terminates?"** Three independent brakes: success condition, hard iteration ceiling, and a no-progress detector — built into the graph, never left to the LLM.
- **"One worker of five fails. Design the behavior."** Choose a policy (fail-fast / degrade / retry) per task semantics; wrap workers so failures become data; make the aggregator failure-aware; use checkpoints so retries resume.
- Docs: [LangGraph multi-agent](https://langchain-ai.github.io/langgraph/concepts/multi_agent/), [low-level concepts / reducers & `Send`](https://langchain-ai.github.io/langgraph/concepts/low_level/).
