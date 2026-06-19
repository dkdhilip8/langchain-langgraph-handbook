# Planning Loops (Plan → Execute → Replan as a Graph)

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Reflection Loops](./07-reflection-loops.md), [Evaluation Loops](./06-evaluation-loops.md), [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [Planning (concept)](../05-reasoning-patterns/02-planning.md)
> **You'll be able to:** build a **plan-and-execute** graph — a **planner** node that produces a step list in state, an **executor** node that consumes one step at a time, and a **replanner** node that updates the remaining plan based on results — looping until the plan is complete, with a **bounded** step/iteration guard.

## 📌 What You'll Learn
- Why **plan-and-execute** beats a pure ReAct loop for multi-step tasks: an explicit plan you can inspect, execute, and *revise*.
- How to model a **plan as a step queue in state** and watch it shrink as steps are consumed.
- The **planner → executor → replanner** cycle, and how the replanner can *add, drop, or reorder* steps based on what actually happened.
- The **stopping condition**: replanner emits a final response (plan empty / goal met) — plus a hard **max-steps** bound so a thrashing replanner can't loop forever.
- How `Command(goto=...)` lets the replanner decide "execute more" vs. "we're done" in one return.
- When plan-and-execute is worth it vs. when a simple [ReAct agent](../03-tools-and-agents/06-react-agents.md) suffices.

## 🧠 Intuition First (Why This Exists)

A [ReAct agent](../03-tools-and-agents/06-react-agents.md) decides its *next* action one step at a time, re-reasoning from scratch on every turn. That's flexible, but for a task with many steps it has two weaknesses: it has **no explicit, inspectable plan** (you can't see or correct its strategy mid-flight), and it **re-derives the whole approach each step**, which is slow, expensive, and prone to losing the thread.

**Plan-and-execute** fixes both. First, a **planner** lays out the whole sequence up front: *"1. search for X. 2. extract Y. 3. compute Z. 4. write the summary."* Then an **executor** carries out the steps. Crucially, after results come back, a **replanner** looks at what actually happened and **updates the remaining plan** — drop a step that's now unnecessary, add one the results revealed, or finish if the goal is met. You get the *structure* of a plan with the *adaptivity* of an agent.

> 🧠 **Analogy — a road trip with a route and a co-pilot.** Before leaving, you map the route: highways, stops, the destination (plan). You drive segment by segment (execute). But your co-pilot keeps checking traffic and reroutes when a road is closed or a faster path opens (replan). You don't replan the *entire* trip at every intersection (that's pure ReAct, exhausting); you follow the route and adjust *when reality demands it*. And you have a fuel budget — you won't circle forever (the bound). Plan-and-execute is driving with a route and a co-pilot, not improvising every turn.

You met planning as a *concept* in [05 · Planning](../05-reasoning-patterns/02-planning.md). This lesson makes it a **graph**: the plan is a list in **state**, the planner/executor/replanner are **nodes**, and the loop is a **back-edge** that runs until the plan is exhausted or the goal is met — bounded so a confused replanner can't thrash forever. This is the architecture behind LangGraph's well-known "plan-and-execute" example.

## 🏗️ Mental Model — Plan, Execute One Step, Replan

```mermaid
flowchart TD
    START([START]) --> P["📋 planner<br/>produce ordered step list → state['plan']"]
    P --> E["⚙️ executor<br/>take plan[0], do it,<br/>append result to state['past_steps']"]
    E --> RP["🔄 replanner<br/>given goal + past_steps,<br/>update remaining plan OR finalize"]
    RP --> D{"plan empty / goal met?"}
    D -->|"no — more steps AND iter &lt; MAX"| E
    D -->|"yes — done"| OUT([END · final response])
    D -->|"iter ≥ MAX (safety)"| STOP["stop: return best summary so far"]
    STOP --> ENDM([END])

    classDef plan fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef exec fill:#dcfce7,stroke:#15803d,color:#000
    classDef replan fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef gate fill:#fff3cd,stroke:#f57f17,color:#000
    classDef stop fill:#f8d7da,stroke:#c62828,color:#000
    class P plan
    class E exec
    class RP replan
    class D gate
    class STOP,ENDM stop
```
*Notice the planner runs **once** at the start; the steady-state loop is **execute → replan → execute**. The replanner is the brain of the loop — it decides whether to keep going (and with what remaining steps) or to finish. The **max-iterations** branch is the safety net for a replanner that keeps adding steps without converging. Same three-branch shape as every loop in this section: continue, finish, and out-of-budget.*

Two anchors:
1. **The plan is data in state, not hidden reasoning.** A `list[str]` of steps you can print, log, and modify. That visibility is the whole point — you can *see* the strategy and the replanner can *edit* it.
2. **Execute one step, then replan.** Don't blast through the whole plan blindly. Running one step and re-checking is what makes the loop adaptive (and is why a step that becomes unnecessary gets dropped instead of wastefully executed).

## ⚙️ How It Works

### The plan as a shrinking (and mutating) queue

```mermaid
flowchart LR
    subgraph T0["After planner"]
        A0["plan: [search, extract, compute, write]<br/>past_steps: []"]
    end
    subgraph T1["After step 1 + replan"]
        A1["plan: [extract, compute, write]<br/>past_steps: [(search → results)]"]
    end
    subgraph T2["After step 2 + replan (results made 'compute' unnecessary)"]
        A2["plan: [write]<br/>past_steps: [(search→…), (extract→…)]"]
    end
    subgraph T3["After step 3 + replan"]
        A3["plan: []  → goal met<br/>past_steps: [..., (write→…)]"]
    end
    T0 --> T1 --> T2 --> T3

    classDef s fill:#eef2ff,stroke:#4338ca,color:#000
    class A0,A1,A2,A3 s
```
*Notice the queue isn't just **shrinking** — at T2 the replanner **dropped** the `compute` step because the extracted results already answered it. That's the adaptivity a static plan can't offer: the plan is revised against reality, not followed dogmatically.*

### The replanner's decision — `Command` to branch in one return

The replanner is special: it both **updates state** (the new plan or the final answer) and **decides the next node** (loop to executor, or end). `Command` expresses both:

```mermaid
stateDiagram-v2
    [*] --> planner
    planner --> executor: plan written to state
    executor --> replanner: step result appended to past_steps
    replanner --> executor: Command(update={plan: remaining}, goto="executor")  [more to do, iter<MAX]
    replanner --> [*]: Command(update={response: final}, goto=END)  [goal met / plan empty]
    replanner --> stopped: iterations >= MAX  (forced finish)
    stopped --> [*]

    note right of replanner
        Two normal outcomes:
        - remaining steps  → goto executor
        - final answer     → goto END
        Plus a hard MAX guard.
    end note
```
*Notice the replanner owns the loop's control flow. `Command(goto=...)` means you don't even need a separate conditional-edge function — the node returns where to go next. The `iterations >= MAX` guard is what stops a replanner that keeps inventing new steps.*

### Why bound it (and how)

A pure plan-execute loop's failure mode is a **replanner that never declares victory** — it keeps appending "just one more verification step." Bound it with:
- A **`max_iterations` counter** in state (primary) — when exceeded, force a finalize using the best summary of `past_steps`.
- A **`recursion_limit`** on `invoke` (backstop) — raises `GraphRecursionError` if all else fails.
- A **plan-length sanity check** — refuse plans longer than N steps, or cap total executed steps.

## 💻 Code Examples

> 💡 Requires `langgraph`, a provider package, and `pydantic` — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. The full plan-and-execute graph (canonical pattern)

A planner emits a step list; an executor runs the first step (here via a small [ReAct sub-agent](../03-tools-and-agents/06-react-agents.md)); a replanner either updates the plan or returns the final answer. Bounded by `max_iterations`.

```python
from typing import Annotated, List, Optional, Tuple, Union, Literal, TypedDict
import operator
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langgraph.prebuilt import create_react_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

MAX_ITERATIONS = 6   # hard ceiling on execute→replan cycles

# ---- structured plan objects ----
class Plan(BaseModel):
    steps: List[str] = Field(description="Ordered steps to follow. No more than 6.")

class Replan(BaseModel):
    """Either a revised plan (more work) OR a final response (done) — never both."""
    steps: Optional[List[str]] = Field(default=None, description="Remaining steps, if any.")
    response: Optional[str] = Field(default=None, description="Final answer, if the goal is met.")

# ---- state: the plan is a step queue; past_steps accumulates results ----
class State(TypedDict):
    input: str                                            # the goal
    plan: List[str]                                       # the step QUEUE (shrinks/mutates)
    past_steps: Annotated[List[Tuple[str, str]], operator.add]  # (step, result) — APPEND
    response: Optional[str]                               # set when done
    iterations: int                                       # the BOUND counter

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
planner = llm.with_structured_output(Plan)
replanner = llm.with_structured_output(Replan)

@tool
def web_search(query: str) -> str:
    """Look up a fact."""
    return f"(stub results for: {query})"

# A tiny ReAct agent does the actual work of a single step.
executor_agent = create_react_agent(llm, [web_search])

def plan_node(state: State) -> dict:
    p: Plan = planner.invoke([HumanMessage(
        f"For the objective below, write a short, ordered plan of concrete steps.\n"
        f"Objective: {state['input']}"
    )])
    return {"plan": p.steps, "iterations": 0}

def execute_node(state: State) -> dict:
    step = state["plan"][0]                      # consume ONE step (the head of the queue)
    result = executor_agent.invoke(
        {"messages": [HumanMessage(f"Carry out this step: {step}")]}
    )["messages"][-1].content
    # Append the (step, result) and remove the consumed step from the queue.
    return {"past_steps": [(step, result)],
            "plan": state["plan"][1:],
            "iterations": state["iterations"] + 1}

def replan_node(state: State) -> Command[Literal["execute", "__end__"]]:
    # Safety bound: if we've looped too many times, force a finish.
    if state["iterations"] >= MAX_ITERATIONS:
        summary = "; ".join(f"{s}: {r}" for s, r in state["past_steps"])
        return Command(update={"response": f"Stopped after {MAX_ITERATIONS} steps. "
                                           f"Progress: {summary}"}, goto="__end__")

    rp: Replan = replanner.invoke([HumanMessage(
        f"Objective: {state['input']}\n"
        f"Completed so far: {state['past_steps']}\n"
        f"Remaining plan: {state['plan']}\n"
        f"If the objective is met, return a final 'response'. Otherwise return the "
        f"updated remaining 'steps' (you may add, drop, or reorder)."
    )])

    if rp.response:                              # replanner says we're DONE
        return Command(update={"response": rp.response}, goto="__end__")
    if not rp.steps:                             # nothing left to do → also done
        return Command(update={"response": "Completed."}, goto="__end__")
    # Otherwise: install the revised plan and loop back to execute.
    return Command(update={"plan": rp.steps}, goto="execute")

builder = StateGraph(State)
builder.add_node("planner", plan_node)
builder.add_node("execute", execute_node)
builder.add_node("replan", replan_node)
builder.add_edge(START, "planner")
builder.add_edge("planner", "execute")
builder.add_edge("execute", "replan")
# `replan` routes itself via Command(goto=...), so no conditional edge needed.
graph = builder.compile()

out = graph.invoke({"input": "Find who wrote 'Attention Is All You Need' and the year.",
                    "plan": [], "past_steps": [], "response": None, "iterations": 0},
                   {"recursion_limit": 25})   # backstop circuit breaker
print(out["response"])
```

*Notice three things: (1) the plan is a real `list` you can print at any step; (2) `execute_node` consumes exactly **one** step (`plan[0]`) and shrinks the queue (`plan[1:]`); (3) `replan_node` returns a `Command` that either loops or ends — and there's an explicit `iterations >= MAX` finish. `past_steps` uses `operator.add` so results **accumulate**, while `plan` overwrites (the queue is replaced wholesale by the replanner).*

### 2. A simpler conditional-edge variant (no `Command`)

If you'd rather keep routing in an edge function, split the replanner's "update" from the "decide":

```python
# replan_node returns just the state update (new plan OR a response):
def replan_node(state: State) -> dict:
    if state["iterations"] >= MAX_ITERATIONS:
        return {"response": "Stopped (budget reached).", "plan": []}
    rp: Replan = replanner.invoke([...])  # as above
    if rp.response:
        return {"response": rp.response, "plan": []}
    return {"plan": rp.steps or []}

# a separate conditional edge decides the next node:
def should_continue(state: State) -> str:
    if state.get("response"):       # replanner finalized
        return "end"
    if not state["plan"]:           # nothing left
        return "end"
    return "execute"                # loop back (already bounded by the counter above)

builder.add_conditional_edges("replan", should_continue,
                              {"execute": "execute", "end": END})
```

> ✅ `Command(goto=...)` and `(update + conditional edge)` are equivalent. Use `Command` when one node naturally owns both "what to write" and "where to go"; use a separate edge when you want the routing logic isolated and independently testable.

### 3. Inspecting the plan as it evolves (observability)

Because the plan is plain state, you can stream and watch it mutate — invaluable for debugging a thrashing replanner.

```python
for update in graph.stream(
    {"input": "Compare two databases and recommend one.", "plan": [],
     "past_steps": [], "response": None, "iterations": 0},
    {"recursion_limit": 25}, stream_mode="updates",
):
    for node, payload in update.items():
        if "plan" in payload:
            print(f"[{node}] plan now: {payload['plan']}")
        if payload.get("response"):
            print(f"[{node}] FINAL: {payload['response'][:80]}...")
# [planner] plan now: ['research DB A', 'research DB B', 'compare', 'recommend']
# [execute] plan now: ['research DB B', 'compare', 'recommend']
# [replan]  plan now: ['compare', 'recommend']        ← replanner kept the plan
# [execute] plan now: ['recommend']
# [replan]  FINAL: Based on the comparison, choose DB A because...
```

> 🐛 **The classic bug: the queue never shrinks.** If you forget `"plan": state["plan"][1:]` in the executor (or the replanner keeps re-emitting the same steps), the loop runs `MAX_ITERATIONS` times executing the *same* first step. Stream the plan to catch this immediately. The `max_iterations` bound is what stops it from running forever.

## 🌍 Real-World Connection

A travel-planning assistant takes "plan a 3-day Tokyo trip under $1,500." The **planner** lays out steps: *research neighborhoods → find flights → find lodging → build a day-by-day itinerary → total the budget*. The **executor** runs each via tools (search, a flights API). After the lodging step returns prices, the **replanner** notices the budget is already tight and **inserts** a "find cheaper lodging alternatives" step before continuing — adaptivity a fixed plan couldn't provide. After the budget step confirms the total is under $1,500, the replanner emits the final itinerary and the loop ends. It's bounded to a sane number of replans so a fussy optimizer doesn't endlessly re-search for marginally cheaper flights. This composes with the rest of the section: each step's tool calls are guarded by [retry loops](./05-retry-loops.md), a final [evaluation gate](./06-evaluation-loops.md) can check the itinerary fits the constraints, and a [human-approval step](./09-human-approval-flows.md) pauses before anything is booked. The [research agent project](../12-projects/04-research-agent.md) is built on exactly this plan-execute-replan spine.

## ✅ Best Practices
- **Make the plan explicit data** (`list[str]` in state) so it's inspectable, loggable, and *editable* by the replanner.
- **Execute one step, then replan.** Re-checking after each step is what makes the loop adaptive; don't blast the whole plan blindly.
- **Let the replanner add/drop/reorder** steps — that adaptivity is the entire reason to choose this over a static plan.
- **Bound the loop** with a `max_iterations` counter (primary) and `recursion_limit` (backstop); on exhaustion, finalize from `past_steps` rather than crash.
- **Accumulate results** (`past_steps` with `operator.add`) so the replanner reasons over the full history; let `plan` overwrite (it's a replaced queue).
- **Use structured outputs** for the plan and the replan decision (`Plan`, `Replan`) so steps and the done/continue branch are unambiguous.
- **Stream the plan** to observe and debug — catch the "queue never shrinks" bug instantly.
- **Cap plan length** in the planner prompt (and validate it) so a runaway plan can't explode the loop.
- **Reserve it for genuinely multi-step tasks** — for 1–2-step jobs, a [ReAct agent](../03-tools-and-agents/06-react-agents.md) is simpler and cheaper.

## ❌ Anti-Patterns
- ❌ **No iteration bound** — trusting the replanner to declare victory. A perpetual "one more step" replanner loops forever; this is the top failure.
- ❌ **Executing the whole plan without replanning** — you lose adaptivity and waste steps that results made unnecessary.
- ❌ **Forgetting to shrink the queue** (`plan[1:]`) — the loop re-executes the same first step until the bound trips.
- ❌ **Plan hidden as free-text reasoning** — if you can't print and edit the plan, you can't replan it. Keep it structured.
- ❌ **Replanning from scratch every step** — that's just an expensive ReAct loop; the point is to *adjust* the existing plan, not regenerate it.
- ❌ **Unbounded plan length** — a planner that emits 40 steps for a 3-step task. Cap and validate.
- ❌ **Using plan-and-execute for trivial tasks** — overhead (planner + replanner calls per cycle) without benefit.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loop never ends / `GraphRecursionError` | No `max_iterations`; replanner never returns a `response` | Add the counter + forced finalize; ensure the replanner can emit a final answer |
| Same step runs over and over | Executor doesn't drop the consumed step, or replanner re-emits it | Shrink the queue (`plan[1:]`); instruct the replanner to return only *remaining* steps |
| Plan ignores results / not adaptive | Replanner doesn't see `past_steps` | Pass the accumulated `past_steps` into the replanner prompt |
| `past_steps` gets overwritten, history lost | Wrong reducer on the channel | Annotate `past_steps` with `operator.add` (append); only `plan` should overwrite |
| Plan explodes to dozens of steps | No length cap | Constrain plan length in the prompt and validate the `Plan` |
| Replanner output ambiguous (steps vs. done) | Free-text replan | Use a structured `Replan` with mutually exclusive `steps`/`response` |
| Costs high | Planner + replanner LLM call every cycle on many steps | Cap iterations; use a cheaper model for the executor sub-agent; consolidate steps |
| Overkill / slow for simple tasks | Plan-and-execute on a 1-step job | Use a [ReAct agent](../03-tools-and-agents/06-react-agents.md) instead |

## 🛠️ Exercise / Mini-Challenge

1. **Build it.** Recreate example 1 for "summarize the 3 most recent papers on X." Stream the plan (example 3) and watch the queue shrink. Confirm the replanner ends the loop when the summary step completes.
2. **Force adaptivity.** Craft a task where an early step's result should make a later step unnecessary (e.g., "if the answer is found in step 1, skip the deep search"). Verify the replanner *drops* the now-pointless step from the plan.
3. **Hit the bound.** Make the replanner pathological — always re-append a "verify once more" step and never set `response`. Confirm the loop stops at `MAX_ITERATIONS` and returns a summary of `past_steps` rather than hanging.
4. **Compare to ReAct.** Solve the same multi-step task with a plain `create_react_agent`. In two sentences, contrast the two: what does the explicit plan buy you, and what does it cost?

<details>
<summary>💡 Solution sketch (4)</summary>

The **explicit plan** buys *inspectability* (you can see and log the strategy), *adaptivity with structure* (the replanner edits a concrete plan instead of re-deriving everything), and clearer control over termination. It **costs** extra LLM calls (planner + a replanner call per cycle) and more moving parts. For long, multi-step tasks the structure pays off; for short tasks a [ReAct agent](../03-tools-and-agents/06-react-agents.md)'s single loop is simpler and cheaper.
</details>

## 🎯 Key Takeaways
- **Plan-and-execute** = a planner that emits a step list, an executor that consumes one step at a time, and a replanner that updates the remaining plan based on results — looping until done.
- The **plan is data in state** (an inspectable, mutable step queue), not hidden reasoning — that's what lets the replanner *adapt* it (add/drop/reorder).
- **Execute one step, then replan** — re-checking after each step is the source of adaptivity over a static plan.
- The replanner owns control flow: `Command(goto=...)` to loop to the executor or end with a final response; use accumulating `past_steps` (`operator.add`) and an overwriting `plan` queue.
- **Bound the loop** with `max_iterations` (primary) + `recursion_limit` (backstop), and on exhaustion finalize from `past_steps` — never let a thrashing replanner run forever.
- Use it for genuinely multi-step tasks; a [ReAct agent](../03-tools-and-agents/06-react-agents.md) is simpler for 1–2-step jobs.

## 🔗 Related Topics
- [Planning (concept)](../05-reasoning-patterns/02-planning.md) — the conceptual treatment this lesson operationalizes.
- [ReAct Agents](../03-tools-and-agents/06-react-agents.md) — the one-step-at-a-time alternative this improves on for multi-step tasks.
- [Reflection Loops](./07-reflection-loops.md) · [Evaluation Loops](./06-evaluation-loops.md) — quality loops you can layer onto the plan's output.
- [Retry Loops](./05-retry-loops.md) — guarding the tool/model calls inside each step.
- [Human-Approval Flows](./09-human-approval-flows.md) — pausing before executing a sensitive step.
- [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) · [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — the primitives.
- [Multi-Agent Coordination](../08-multi-agent-systems/05-multi-agent-coordination.md) · [Research Agent project](../12-projects/04-research-agent.md) — planning at the system level.
- 📒 [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: What is plan-and-execute and why use it over ReAct?** *A planner produces an explicit step list, an executor runs steps, and a replanner revises the remaining plan based on results. Versus ReAct (re-reason every step), it gives an inspectable plan and avoids re-deriving the whole approach each turn — better for long, multi-step tasks.*
- **Q: How is the plan represented?** *As data in state — typically a `list[str]` step queue that shrinks as steps execute and can be mutated (add/drop/reorder) by the replanner. Results accumulate in a separate append-reduced `past_steps`.*
- **Q: What does the replanner do?** *Given the goal and completed steps, it either returns an updated remaining plan (loop back to execute) or a final response (end). It's the loop's decision-maker, often expressed with `Command(goto=...)`.*
- **Q: How do you keep the loop from running forever?** *A `max_iterations` counter in state (primary bound) — on exhaustion, force a finalize from `past_steps` — plus a `recursion_limit` backstop, and a plan-length cap.*
- **Q: Why execute one step at a time instead of the whole plan?** *Re-checking after each step lets the replanner adapt to actual results — dropping steps that became unnecessary, adding ones the results revealed — which a blind full-plan execution can't do.*
- **Q: Which reducers do the plan vs. past_steps use?** *`past_steps` uses an append reducer (`operator.add`) to accumulate history; `plan` uses the default overwrite because the replanner replaces the queue wholesale.*
- **Further reading:** LangGraph [Plan-and-Execute tutorial](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/); the Plan-and-Solve and BabyAGI lineage; conceptual treatment in [05 · Planning](../05-reasoning-patterns/02-planning.md).
