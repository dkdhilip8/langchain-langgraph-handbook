# Conditional Edges

> **Level:** 🟡 Intermediate
> **Section:** 06-langgraph-fundamentals · **Prerequisites:** [Edges](./03-edges.md), [Nodes](./02-nodes.md), [State Graphs](./01-state-graphs.md)
> **You'll be able to:** route a graph dynamically — use `add_conditional_edges` to branch on the state, build **loops** (the heart of every agent) with a termination guard, and use the modern `Command` object to combine a state update with routing.

## 📌 What You'll Learn
- **Dynamic routing**: a routing function that reads the state and returns *the name of the next node(s)*.
- **`add_conditional_edges`** — its signature, the routing function, and the **mapping dictionary**.
- Building **branches** (route to one of several nodes) and **loops** (route *back* — what makes agents agentic).
- The all-important **termination guard** (a counter) so loops can't run forever.
- The modern **`Command`** object — update state *and* route in a single node return.
- When to use a conditional edge vs. `Command`.

## 🧠 Intuition First (Why This Exists)

[Normal edges](./03-edges.md) are unconditional: "after A, always do B." But agents — and most interesting programs — need to **decide** what happens next based on *what just happened*. "If the model asked for a tool, run the tool; otherwise, we're done." "If the answer failed validation, try again; otherwise, return it." "If the user's intent is a refund, route to the approval flow; if it's a question, route to retrieval."

That word — *if* — is the whole story. A **conditional edge** is an `if`/`elif`/`else` for your graph: a function that looks at the current state and *names the next node*. It's the single feature that turns a static pipeline into a dynamic, branching, **looping** program.

> 🧠 **Analogy — a railway switch operator.** A normal edge is fixed track. A conditional edge is a **switch operator** standing at a junction: a train (the run) pulls in, the operator glances at the train's cargo (the state), and throws the switch to send it down one of several tracks — possibly *back the way it came* (a loop). The operator doesn't move the train or change its cargo; they only choose the **direction**. That single power — choosing direction based on state — is enough to express branching, retries, and the reason → act → observe loop at the core of every agent.

**Why this is THE lesson.** Everything special about LangGraph relative to a chain flows from here. Loops? A conditional edge that can route backward. Agents? A loop between an "agent" node and a "tools" node, exited by a conditional edge when the model stops asking for tools. Reflection, self-correction, planning, retries — all are loops, and loops are conditional edges. If you internalize one mechanism in this whole section, make it this one.

## 🏗️ Mental Model — Routing on State

```mermaid
flowchart TB
    N["a node finishes<br/>(state has been updated)"] --> R{"routing function<br/>def route(state) -> str<br/>reads state, returns a node name"}
    R -->|"returns 'tools'"| T["tools node"]
    R -->|"returns 'retry'"| RT["retry node"]
    R -->|"returns END"| E((END))

    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    classDef route fill:#e1bee7,stroke:#6a1b9a,color:#000
    classDef term fill:#e3f2fd,stroke:#1565c0,color:#000
    class N,T,RT node
    class R route
    class E term
```

*Notice the routing function (purple) is the decision point. It's a plain Python function that **receives the state and returns a string** — the name of the next node (or `END`). It does **not** do work and does **not** change state; it only *chooses direction*. The arrows out of it are the possible destinations. This is exactly an `if/elif/else` whose branches are node names instead of code blocks.*

> 🎯 **The routing function contract:** `route(state) -> "node_name"` (or `END`, or a *list* of node names for parallel fan-out). Pure decision; no side effects.

### A loop is just a backward route

```mermaid
stateDiagram-v2
    direction LR
    [*] --> agent: user message
    agent --> route: model responds
    route --> tools: response has tool_calls
    route --> [*]: no tool_calls → END
    tools --> agent: results appended; LOOP back
    note right of route
        The exit condition lives here.
        "tool_calls present?" → loop
        else → END. This single
        conditional edge IS the agent.
    end note
```

*Notice the cycle `agent → route → tools → agent`. The edge from `tools` back to `agent` is an ordinary normal edge — the **loop** comes from the conditional edge at `route` being able to choose `tools` (which leads back) versus `END`. A loop is not a special construct; it's a conditional edge whose graph happens to have a path back to an earlier node. The art is the **exit condition** — without one, you loop forever.*

## ⚙️ How It Works

### `add_conditional_edges` — the signature

```python
builder.add_conditional_edges(
    "source_node",     # 1) after THIS node runs...
    routing_function,  # 2) ...call this fn with the state; it returns a key
    path_map,          # 3) (optional) dict mapping returned keys → node names
)
```

There are **two ways** the routing function's return value maps to a destination:

**Form A — return the node name directly** (no `path_map`):

```python
def route(state: State) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"   # <-- this string IS a node name
    return END           # END is a valid destination

builder.add_conditional_edges("agent", route)
```

**Form B — return a key, and map keys → nodes** (a `path_map` dict). This decouples the *decision label* from the *node name*, which is clearer when labels and node names differ, and it makes the graph diagram show the labels:

```python
def route(state: State) -> str:
    last = state["messages"][-1]
    return "use_tool" if getattr(last, "tool_calls", None) else "finish"

builder.add_conditional_edges(
    "agent",
    route,
    {"use_tool": "tools", "finish": END},   # path_map: label → node
)
```

```mermaid
flowchart LR
    subgraph A["Form A — return node name"]
        ra{"route → 'tools' | END"} --> ta["tools"]
        ra --> ea((END))
    end
    subgraph B["Form B — return label, map it"]
        rb{"route → 'use_tool' | 'finish'"} --> map["path_map<br/>{'use_tool':'tools','finish':END}"]
        map --> tb["tools"]
        map --> eb((END))
    end
    classDef route fill:#e1bee7,stroke:#6a1b9a,color:#000
    class ra,rb route
```

*Notice both forms reach the same place; the `path_map` (Form B) just adds a translation layer between the decision and the node. Use Form A for quick graphs; use Form B when you want the diagram to show meaningful labels (`"use_tool"`) or when several labels share a node. Either way, every destination the function can return **must** be a real node name (or `END`), or compilation/runtime will fail.*

### Building branches (route to one of several)

A branch is a conditional edge with three-plus destinations:

```python
def classify_route(state: State) -> str:
    intent = state["intent"]            # set by a previous classify node
    if intent == "refund":   return "approval_flow"
    if intent == "question": return "retrieval_flow"
    return "smalltalk_flow"

builder.add_conditional_edges(
    "classify",
    classify_route,
    {"approval_flow": "approval", "retrieval_flow": "retrieve", "smalltalk_flow": "chitchat"},
)
```

### Building loops (route back) — with a guard

A loop routes back to an earlier node. The **critical** addition is a **termination guard**: a counter (or some progress condition) so the loop *must* eventually choose `END`.

```python
def loop_route(state: State) -> str:
    # GUARD: cap iterations so we can never spin forever.
    if state["iterations"] >= state["max_iterations"]:
        return "finish"
    if state["is_good_enough"]:
        return "finish"
    return "again"   # routes back to the work node

builder.add_conditional_edges("evaluate", loop_route, {"again": "work", "finish": END})
builder.add_edge("work", "evaluate")   # work → evaluate → (back to work | END)
```

> 🐛 **The single most dangerous bug in LangGraph: the infinite loop.** A conditional edge that never returns `END` will run until LangGraph's **`recursion_limit`** (default **25** supersteps) trips a `GraphRecursionError`. The limit is a safety net, *not* a design — always build an explicit exit (a counter guard and/or a quality condition). You can raise the limit for legitimately long runs via `config={"recursion_limit": 100}`, but first make sure your exit condition is correct.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> work
    work --> evaluate
    evaluate --> work: not good enough AND under cap
    evaluate --> [*]: good enough OR cap reached
    note right of evaluate
        Two exit triggers:
        (1) quality met, or
        (2) iteration cap.
        BOTH guard against
        an infinite loop.
    end note
```
*Notice the loop has **two** ways out — a quality condition and a hard iteration cap. The cap is the seatbelt: even if your quality check is buggy, the loop terminates. Every production loop should have a hard cap.*

### The `Command` object — update state *and* route together

A routing function only *chooses direction*; it can't change state. A node only *changes state*; it routes via its outgoing edges. Sometimes you want **both in one place** — update the state *and* decide where to go next, inside a single node. That's what **`Command`** is for.

A node can `return Command(update={...}, goto="next_node")`:

```python
from typing import Literal
from langgraph.types import Command

# Return-type annotation lists the nodes this can route to — REQUIRED for
# the graph to render correctly and to know the possible edges.
def triage(state: State) -> Command[Literal["urgent", "normal"]]:
    severity = assess(state["ticket"])
    target = "urgent" if severity > 7 else "normal"
    return Command(
        update={"severity": severity},   # state update (merged via reducers)
        goto=target,                     # control flow (which node next)
    )

builder.add_node("triage", triage)
# NOTE: no add_conditional_edges needed for triage — its routing lives in the Command.
```

```mermaid
flowchart LR
    subgraph CE["Conditional edge"]
        n1["node<br/>(updates state)"] --> r{"routing fn<br/>(chooses next)"}
        r --> x1["next node"]
    end
    subgraph CMD["Command (one node does both)"]
        n2["node returns<br/>Command(update=..., goto=...)"] --> x2["next node"]
    end
    classDef route fill:#e1bee7,stroke:#6a1b9a,color:#000
    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    class r route
    class n1,n2 node
```

*Notice the difference in shape. A **conditional edge** separates the concerns across two artifacts: a node (updates state) and a routing function (chooses next). A **`Command`** fuses them: one node both updates state and names its successor. Two rules to remember: (1) you **must** annotate the return type `Command[Literal["a", "b"]]` so LangGraph knows the possible destinations and can draw them; (2) `Command` adds a *dynamic* edge — if you *also* declared a static `add_edge` out of that node, **both** fire, which is usually a bug. Per node, choose **either** `Command` **or** static/conditional edges, not both.*

> ✅ **When to use which.** Use a **conditional edge** when you only need to *route* (no state change) — it keeps routing logic separate and the graph diagram explicit. Use **`Command`** when a node naturally produces *both* a state update *and* a routing decision together (e.g. a classifier that records its label *and* jumps to the matching handler, or a multi-agent "handoff" that updates context and transfers control). For learning the fundamentals, conditional edges are the clearer default; `Command` shines in agentic and [multi-agent](../08-multi-agent-systems/02-supervisor-patterns.md) handoffs.

## 💻 Code Examples

> 💡 Requires `langgraph` and a provider package — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. A runnable router (branch to one of three handlers)

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    text: str
    category: str
    answer: str

def classify(state: State) -> dict:
    t = state["text"].lower()
    if any(w in t for w in ["price", "cost", "refund", "$"]):
        return {"category": "billing"}
    if "?" in state["text"]:
        return {"category": "question"}
    return {"category": "other"}

def handle_billing(state: State) -> dict:
    return {"answer": "Routing you to billing support."}

def handle_question(state: State) -> dict:
    return {"answer": f"Answering your question: {state['text']}"}

def handle_other(state: State) -> dict:
    return {"answer": "Thanks for your message!"}

# The ROUTING FUNCTION: reads state, returns a node name. No side effects.
def route_by_category(state: State) -> str:
    return {"billing": "billing", "question": "question"}.get(state["category"], "other")

builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("billing", handle_billing)
builder.add_node("question", handle_question)
builder.add_node("other", handle_other)

builder.add_edge(START, "classify")
# CONDITIONAL EDGE: after classify, branch to one of three handlers.
builder.add_conditional_edges(
    "classify",
    route_by_category,
    {"billing": "billing", "question": "question", "other": "other"},
)
# All handlers lead to END.
for h in ["billing", "question", "other"]:
    builder.add_edge(h, END)
graph = builder.compile()

print(graph.invoke({"text": "What is the refund policy?", "category": "", "answer": ""})["answer"])
# → "Routing you to billing support."   (matched 'refund' → billing)
print(graph.invoke({"text": "How do I reset my password?", "category": "", "answer": ""})["answer"])
# → "Answering your question: How do I reset my password?"
```

### 2. A runnable loop with a counter guard (no model needed)

This is the loop pattern in its purest form — keep refining a number until it's "good enough" *or* we hit a hard cap.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    value: int
    target: int
    iterations: int
    max_iterations: int

def step(state: State) -> dict:
    # "Work": move value toward target, and increment the iteration counter.
    new_value = state["value"] + 3
    return {"value": new_value, "iterations": state["iterations"] + 1}

# ROUTING FUNCTION with a GUARD — two exit conditions.
def should_continue(state: State) -> str:
    if state["value"] >= state["target"]:
        return "done"                      # quality condition met
    if state["iterations"] >= state["max_iterations"]:
        return "done"                      # hard cap — the seatbelt
    return "loop"                          # otherwise, go again

builder = StateGraph(State)
builder.add_node("step", step)
builder.add_edge(START, "step")
builder.add_conditional_edges("step", should_continue, {"loop": "step", "done": END})
graph = builder.compile()

out = graph.invoke({"value": 0, "target": 10, "iterations": 0, "max_iterations": 100})
print(out)   # → {'value': 12, 'target': 10, 'iterations': 4, 'max_iterations': 100}
# Looped: 0 → 3 → 6 → 9 → 12, stopping once value (12) >= target (10), after 4 iterations.

# Prove the cap works: an unreachable target stops at max_iterations instead of forever.
capped = graph.invoke({"value": 0, "target": 999, "iterations": 0, "max_iterations": 5})
print(capped["iterations"])  # → 5   (the guard prevented an infinite loop)
```

> 🐛 Remove *both* exit conditions (always `return "loop"`) and you'll hit `GraphRecursionError` at the default `recursion_limit` of 25. That error is your loop screaming "I have no way out."

### 3. The agent loop — `agent ⇄ tools` (the real thing)

This is the canonical use of a conditional edge: loop between a model node and a tool node until the model stops asking for tools.

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools([add])

def agent(state: State) -> dict:
    return {"messages": [model.invoke(state["messages"])]}

# ROUTING FUNCTION: loop to tools if the model requested any; else finish.
def route(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode([add]))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")   # BACK-EDGE: the loop. tools → agent → route → ...
graph = builder.compile()

out = graph.invoke({"messages": [HumanMessage("What is 17 + 25? Use the tool.")]})
print(out["messages"][-1].content)   # → "17 + 25 = 42."
# The graph LOOPED: agent requested `add`, ToolNode ran it (→42), the result flowed
# back to agent, which produced the final answer, and route then chose END.
```

*The exit condition here is "the model produced a normal message with no `tool_calls`," which is naturally bounded — the model stops calling tools when it has its answer. For agents that might loop pathologically, add an explicit step cap to `route` (count AI turns in `messages`) or set a `recursion_limit`. This is precisely what [`create_react_agent`](../03-tools-and-agents/06-react-agents.md) wraps up for you.*

### 4. The same decision with `Command` (update + route in one node)

```python
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

class State(TypedDict):
    number: int
    parity: str

# This node BOTH records parity in state AND routes to the matching handler.
def check(state: State) -> Command[Literal["even_handler", "odd_handler"]]:
    is_even = state["number"] % 2 == 0
    return Command(
        update={"parity": "even" if is_even else "odd"},
        goto="even_handler" if is_even else "odd_handler",
    )

def even_handler(state: State) -> dict:
    return {"parity": state["parity"] + " (handled)"}

def odd_handler(state: State) -> dict:
    return {"parity": state["parity"] + " (handled)"}

builder = StateGraph(State)
builder.add_node("check", check)
builder.add_node("even_handler", even_handler)
builder.add_node("odd_handler", odd_handler)
builder.add_edge(START, "check")
# No conditional edge for `check` — its routing lives inside the Command.
builder.add_edge("even_handler", END)
builder.add_edge("odd_handler", END)
graph = builder.compile()

print(graph.invoke({"number": 4, "parity": ""})["parity"])  # → "even (handled)"
print(graph.invoke({"number": 7, "parity": ""})["parity"])  # → "odd (handled)"
```

*Notice there's **no** `add_conditional_edges("check", ...)` — the `Command`'s `goto` *is* the routing, and its `update` *is* the state change. The `Command[Literal[...]]` annotation tells LangGraph the two possible destinations so it can validate and draw them.*

## 🌍 Real-World Connection

A self-correcting code-generation agent is a stack of conditional edges. A `generate` node writes code; a `run_tests` node (a tool node) executes it; a **conditional edge** inspects the results: tests pass → route to `END`; tests fail *and* attempts remain → route back to `generate` with the failure output in state (the **loop**); attempts exhausted → route to a `human_help` node. A separate classifier node uses a **`Command`** to record the failure category *and* jump to the matching fix strategy in one step. The iteration cap in the routing function is what stops a stubborn bug from burning the budget in an infinite retry loop. Every "self-X" behavior in [reasoning patterns](../05-reasoning-patterns/) — self-correction, reflection, planning-and-revising — compiles down to exactly this: a loop made of a conditional edge with a guard. The [coding agent project](../12-projects/05-coding-agent.md) is built on this skeleton.

## ✅ Best Practices
- **Always give every loop an explicit exit** — a quality condition *and* a hard iteration cap. Never rely on `recursion_limit` as your design.
- **Keep routing functions pure**: read state, return a destination, no side effects, no state mutation. (If you need to change state too, use `Command`.)
- **Use a `path_map`** when decision labels differ from node names or several labels share a node — it makes the diagram and intent clearer.
- **Track iterations in state** (`iterations`, `max_iterations`) so the guard is explicit and inspectable.
- **Prefer conditional edges for pure routing; reach for `Command` when a node must update *and* route.** Don't mix a `Command(goto=...)` with a static edge out of the same node.
- **Annotate `Command` return types** (`Command[Literal[...]]`) so routing destinations are validated and rendered.
- **Visualize loops** with `draw_mermaid()` to confirm the back-edge and the exit both exist.

## ❌ Anti-Patterns
- **A loop with no exit condition.** The classic `GraphRecursionError`. Add a guard.
- **Doing work or mutating state inside a routing function.** It should only decide direction; side effects there are invisible to the state and break replay/checkpointing.
- **Returning a destination that isn't a node** (typo, or a label with no `path_map` entry). It fails at runtime — keep returns aligned with real node names / `path_map` keys.
- **Combining `Command(goto=...)` *and* a static `add_edge`** out of the same node — both will run, usually unintentionally.
- **Forgetting the `Command[Literal[...]]` annotation** — the graph can't see the destinations and may misrender or error.
- **Using `recursion_limit` to "fix" a runaway loop** instead of fixing the exit condition. The limit is a seatbelt, not a steering wheel.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `GraphRecursionError` / graph runs forever | Loop's routing function never returns `END` | Add an exit condition + a hard iteration cap; verify the guard logic |
| `KeyError` / "node not found" from routing | Returned a label with no `path_map` entry, or a non-existent node | Return only real node names (or `END`); align `path_map` keys |
| Both the conditional target *and* another node run | A static `add_edge` coexists with a `Command(goto=...)` or conditional edge on the same node | Use one routing mechanism per node |
| `Command` routes but state update is lost | Returned a plain dict instead of `Command`, or wrong `update` key | Return `Command(update={...}, goto=...)`; match channel names |
| Graph diagram doesn't show `Command` branches | Missing return-type annotation | Annotate `-> Command[Literal["a", "b"]]` |
| Router seems to "ignore" the latest state | Routing on a stale field not updated by the prior node | Ensure the previous node wrote the field the router reads |

## 🛠️ Exercise / Mini-Challenge

1. **Three-way router.** Build a graph that classifies a message as `"greeting"`, `"farewell"`, or `"other"` and routes to a distinct handler node for each via `add_conditional_edges` with a `path_map`. Test all three paths.
2. **Guarded loop.** Build the counter loop from example 2, but make the work node *multiply* `value` by 2 each step and stop when `value > 1000` or after `max_iterations`. Confirm both exits work (one reachable target, one unreachable).
3. **Agent loop with a step cap.** Extend example 3's `route` so it also returns `END` if the number of `AIMessage`s in state exceeds 5 — a hard cap on agent turns. Verify a normal question still completes.
4. **Refactor to `Command`.** Take your router from #1 and rewrite the classify node to return a `Command` that both sets the `category` in state and `goto`s the right handler — removing the conditional edge. Confirm identical behavior.

> **Solution sketch for #3:** In `route`, compute `ai_turns = sum(isinstance(m, AIMessage) for m in state["messages"])`; `if ai_turns > 5: return END` before the tool-call check. This bounds the loop regardless of model behavior.

## 🎯 Key Takeaways
- A **conditional edge** is an `if`/`elif`/`else` for your graph: a **routing function** reads the state and returns the **name of the next node(s)** (or `END`). It chooses *direction*, not work or data.
- `add_conditional_edges(source, fn, path_map?)` — the function returns a node name directly, or a label mapped by `path_map` to a node.
- **Loops are conditional edges that can route backward**, guarded by a termination condition — this is the mechanism behind every agent, reflection, retry, and self-correction loop.
- **Always guard loops** with a hard iteration cap (plus a quality condition). The default `recursion_limit` (25) is a safety net, not a design.
- **`Command(update=..., goto=...)`** lets a node **update state and route in one step**; annotate `Command[Literal[...]]`, and don't combine it with a static edge on the same node.
- Use **conditional edges for pure routing**, **`Command`** when a node must both change state and decide where to go.

## 🔗 Related Topics
- [Edges](./03-edges.md) — the static edges and parallelism this builds on.
- [Nodes](./02-nodes.md) — nodes return dicts *or* `Command`.
- [State Management & Reducers](./05-state-management-and-reducers.md) — how `Command.update` (and parallel writes) merge.
- [Building Your First Graph](./06-building-your-first-graph.md) — the agent loop, assembled with streaming and memory.
- [ReAct Agents](../03-tools-and-agents/06-react-agents.md) — the prebuilt version of the `agent ⇄ tools` loop.
- [Reflection](../05-reasoning-patterns/03-reflection.md) · [Self-Correction](../05-reasoning-patterns/04-self-correction.md) · [Planning](../05-reasoning-patterns/02-planning.md) — behaviors that compile down to guarded loops.
- [Retry Loops](../07-langgraph-advanced/05-retry-loops.md) · [Supervisor Patterns](../08-multi-agent-systems/02-supervisor-patterns.md) — `Command`-based routing and handoffs at scale.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"How do you create a loop in LangGraph?"* → With a conditional edge whose routing function can return a node earlier in the graph (a back-edge), guarded by a termination condition so it eventually returns `END`.
- *"What does a routing function return?"* → The name of the next node (or `END`), or a label mapped via `path_map` to a node — or a list of node names for parallel fan-out. It must not mutate state or do work.
- *"How do you prevent an infinite loop?"* → An explicit exit condition plus a hard iteration cap tracked in state; the `recursion_limit` (default 25) is a backstop, not the design.
- *"When would you use `Command` instead of a conditional edge?"* → When a single node needs to *both* update state *and* decide the next node — e.g. a classifier that records its label and jumps to a handler, or a multi-agent handoff. Pure routing → conditional edge.
- *"What's the contract for returning `Command` from a node?"* → Return `Command(update={...}, goto="node")` and annotate the return type `Command[Literal["node", ...]]` so destinations are known; don't also declare a static edge out of that node.

**Further reading:** the LangGraph docs on [conditional edges and `Command` (update & goto)](https://langchain-ai.github.io/langgraph/how-tos/graph-api/#combine-control-flow-and-state-updates-with-command), and the [`recursion_limit` / graph recursion error](https://langchain-ai.github.io/langgraph/troubleshooting/errors/GRAPH_RECURSION_LIMIT/) reference.
