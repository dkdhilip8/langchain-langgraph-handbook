# Supervisor Patterns

> **Level:** 🟡 Intermediate
> **Section:** 08-multi-agent-systems · **Prerequisites:** [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md), [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md), [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md), [06 · Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md)
> **You'll be able to:** build a supervisor that routes to specialized workers via structured output / `Command(goto)`, aggregate their results, scale it hierarchically, and use the `langgraph-supervisor` prebuilt.

## 📌 What You'll Learn
- The **orchestrator–worker** pattern: one router LLM delegates and aggregates.
- Two ways to implement the supervisor's decision: **structured output** and **`Command(goto=...)`**.
- Workers as **subgraphs / `create_react_agent`s** that return control to the supervisor.
- How to **aggregate** worker results and decide when the task is done.
- Scaling to **hierarchical** (teams-of-teams) supervisors.
- The **`langgraph-supervisor`** prebuilt — when to use it vs build by hand.

---

## 🧠 Intuition First (Why This Exists)

You've met the supervisor before — it's a **project manager**. A PM doesn't write the code, design the logo, or run the numbers. They take a goal, decide *who should do what next*, hand the task to the right specialist, collect the result, decide if more work is needed, and eventually package the answer. The specialists are excellent at their narrow jobs and terrible at deciding the overall plan; the PM is excellent at coordination and useless at the specialist work. Neither could do the project alone. Together they ship.

The **supervisor pattern** (a.k.a. orchestrator–worker) is that org chart in code. A single **router LLM** sits at the center. On each turn it looks at the state of the work and decides: *send this to the researcher? the writer? or are we done?* Control always flows **out** to a worker and **back** to the supervisor. The supervisor is the only thing that decides the next step — which is exactly why it's the most **debuggable** topology: every routing decision passes through one node you can log, trace, and test.

> 🧠 **Why this beats one big agent.** A single agent with "research, then write, then review" baked into its prompt has to hold all three skills, all the tools, and the whole plan in one context at once (the [overload problem](./01-multi-agent-fundamentals.md)). The supervisor *externalizes the plan into the graph's control flow* and gives each step a clean specialist. The PM only ever thinks about "who's next?", never about *how* to do the specialist work.

This is the **default** multi-agent topology. When in doubt, build a supervisor. It generalizes (to hierarchical), it's observable, and most task-decomposition problems fit it naturally.

---

## 🏗️ Mental Model — The Hub and Its Spokes

```mermaid
flowchart TD
    U["👤 User request"] --> S["🧭 Supervisor<br/>(router LLM)<br/>'who works next?'"]
    S -->|"goto: research"| W1["🔬 Researcher<br/>(create_react_agent)"]
    S -->|"goto: math"| W2["🧮 Calculator<br/>(create_react_agent)"]
    S -->|"goto: write"| W3["✍️ Writer<br/>(create_react_agent)"]
    W1 -->|"results back"| S
    W2 -->|"results back"| S
    W3 -->|"results back"| S
    S -->|"goto: FINISH"| A["✅ Final answer"]

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    classDef done fill:#dbeafe,stroke:#1d4ed8,color:#000
    class S sup
    class W1,W2,W3 worker
    class A done
```
*Notice the **star shape**: every arrow touches the supervisor. Workers never talk to each other directly — that's the defining property. A worker finishes, control returns to the hub, and the hub re-decides. The loop ends when the supervisor routes to a special `FINISH` instead of a worker.*

The supervisor runs a loop that is structurally identical to the [ReAct agent loop](../03-tools-and-agents/06-react-agents.md) you already know — except the "tools" are *whole agents*:

| ReAct agent | Supervisor |
|---|---|
| Model decides: which **tool**? | Supervisor decides: which **worker**? |
| `ToolNode` runs the tool | The worker node runs the agent |
| Tool result appended | Worker result returned to state |
| Stop when no tool call | Stop when supervisor routes to `FINISH` |

> 🧠 **A supervisor *is* an agent whose tools are other agents.** Hold this and the pattern has no mystery — it's ReAct, one level up. (This is literally how the [subagents pattern](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents) frames it: workers exposed *as tools* to a coordinating agent.)

---

## ⚙️ How It Works — Two Ways to Route

The supervisor's one job is **deciding who's next**. There are two idiomatic ways to implement that decision in LangGraph. They're equivalent in spirit; pick based on how much control you want.

### Route via structured output + a conditional edge

The supervisor node uses [structured output](../01-langchain-core/05-structured-outputs.md) to emit a *typed* decision, and a [conditional edge](../06-langgraph-fundamentals/04-conditional-edges.md) reads that decision to pick the next node. This keeps "decide" and "route" as two clean, separately-testable pieces.

```mermaid
stateDiagram-v2
    [*] --> supervisor
    supervisor --> researcher: decision.next == "researcher"
    supervisor --> writer: decision.next == "writer"
    supervisor --> [*]: decision.next == "FINISH"
    researcher --> supervisor: return results
    writer --> supervisor: return results

    note right of supervisor
      LLM with structured output:
      picks next ∈ {researcher, writer, FINISH}
      A conditional edge reads it and routes.
    end note
```
*Notice the supervisor state is re-entered after **every** worker — that re-decision loop is the engine. The exit is the `supervisor --> [*]` edge taken when the model chooses `FINISH`.*

### Route via `Command(goto=...)`

Newer and more compact: the supervisor node returns a [`Command`](../07-langgraph-advanced/04-workflow-orchestration.md) that *both* names the next node (`goto`) *and* writes state (`update`) in one object — no separate conditional edge needed. This is the modern idiom and the one the prebuilts use.

> 🧭 **Which to use?** `Command(goto)` is terser and colocates the decision with the routing — great default. Structured-output + conditional edge separates concerns, which some teams prefer for testability and for drawing an explicit graph. Both are correct and current. We'll show structured output first (it's the clearest *teaching* form), then `Command`.

---

## 💻 Code Examples

### 1. Workers as react-agents

A worker is just a focused [`create_react_agent`](../03-tools-and-agents/06-react-agents.md): a tight prompt, a couple of tools, a clean context.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

@tool
def web_search(query: str) -> str:
    """Search the web for current facts. Returns a short text snippet."""
    return f"[stub] top result for '{query}'"

@tool
def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression, e.g. '12 * (3 + 4)'."""
    return str(eval(expression, {"__builtins__": {}}))   # demo only — sandbox in prod!

# Each worker: ONE job, FEW tools, a prompt that says exactly what it does.
research_agent = create_react_agent(
    model, [web_search],
    prompt="You are a research specialist. Find facts with web_search and report them concisely.",
)
math_agent = create_react_agent(
    model, [calculator],
    prompt="You are a math specialist. Use the calculator for any arithmetic. Show the result clearly.",
)
```

### 2. The supervisor via structured output

The supervisor decides, the graph routes. We model the decision as a Pydantic schema so the LLM *must* return a valid next-step.

```python
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

WORKERS = ["researcher", "math"]

class Route(BaseModel):
    """The supervisor's decision about who acts next."""
    next: Literal["researcher", "math", "FINISH"] = Field(
        description="Route to the worker best suited to the next step, or FINISH if the task is complete."
    )

class State(TypedDict):
    messages: Annotated[list, add_messages]   # shared transcript (worker outputs land here)

router_model = model.with_structured_output(Route)   # the supervisor's 'brain'

def supervisor(state: State) -> dict:
    system = (
        "You are a supervisor managing two workers: "
        "'researcher' (finds facts) and 'math' (does arithmetic). "
        "Given the conversation so far, decide who should act next. "
        "When the user's request is fully answered, choose FINISH."
    )
    decision = router_model.invoke([("system", system), *state["messages"]])
    # Stash the decision in the transcript so the conditional edge can read it.
    return {"messages": [AIMessage(content=f"[supervisor → {decision.next}]")],
            "_next": decision.next} if False else {"messages": [], "_next": decision.next}

# We need _next in state; add it to the schema:
class State(TypedDict):                # (re-declared with the routing field)
    messages: Annotated[list, add_messages]
    _next: str

def supervisor(state: State) -> dict:
    system = (
        "You are a supervisor managing two workers: 'researcher' (facts) and 'math' (arithmetic). "
        "Decide who acts next given the conversation. Choose FINISH when the request is fully answered."
    )
    decision = router_model.invoke([("system", system), *state["messages"]])
    return {"_next": decision.next}    # write only the routing decision

def make_worker_node(agent, name: str):
    def node(state: State) -> dict:
        # Invoke the worker agent on the shared transcript; return its FINAL message.
        result = agent.invoke({"messages": state["messages"]})
        last = result["messages"][-1]
        # Tag the worker's output so the supervisor (and logs) know who spoke.
        return {"messages": [AIMessage(content=f"[{name}] {last.content}")]}
    return node

def route(state: State) -> Literal["researcher", "math", "__end__"]:
    return END if state["_next"] == "FINISH" else state["_next"]

builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", make_worker_node(research_agent, "researcher"))
builder.add_node("math", make_worker_node(math_agent, "math"))

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route, ["researcher", "math", END])
builder.add_edge("researcher", "supervisor")   # workers ALWAYS return to the hub
builder.add_edge("math", "supervisor")
graph = builder.compile()

out = graph.invoke({"messages": [HumanMessage(
    "What's 18% of 2,450, and find one recent fact about LangGraph?")], "_next": ""})
for m in out["messages"]:
    m.pretty_print()
```

The two `worker → supervisor` edges are the heart of it: **every worker reports back**, and the supervisor re-decides until it chooses `FINISH`.

> 🐛 **The `recursion_limit` circuit breaker.** A supervisor loop can, in principle, route forever (researcher → supervisor → researcher → …). LangGraph caps total steps via `recursion_limit` (default 25). If you hit `GraphRecursionError`, don't just raise the limit — fix the prompt so the supervisor recognizes "done," or add a step counter to state. See [retry loops](../07-langgraph-advanced/05-retry-loops.md).

### 3. The same supervisor via `Command(goto=...)`

Here the supervisor node returns a `Command` — routing and (optional) state update in one object. No conditional edge needed; the `goto` *is* the routing.

```python
from typing import Literal
from langgraph.types import Command

def supervisor(state: State) -> Command[Literal["researcher", "math", "__end__"]]:
    system = (
        "Supervise 'researcher' and 'math'. Pick who acts next; FINISH when done."
    )
    decision = router_model.invoke([("system", system), *state["messages"]])
    goto = END if decision.next == "FINISH" else decision.next
    # ONE object: navigate (goto) + optionally write state (update).
    return Command(goto=goto, update={"_next": decision.next})

# Workers can ALSO use Command to send control straight back to the supervisor:
def make_worker_node(agent, name: str):
    def node(state: State) -> Command[Literal["supervisor"]]:
        result = agent.invoke({"messages": state["messages"]})
        last = result["messages"][-1]
        return Command(
            goto="supervisor",
            update={"messages": [AIMessage(content=f"[{name}] {last.content}")]},
        )
    return node

builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", make_worker_node(research_agent, "researcher"))
builder.add_node("math", make_worker_node(math_agent, "math"))
builder.add_edge(START, "supervisor")
# No conditional edges needed — Command(goto=...) handles all routing.
graph = builder.compile()
```

> ✅ **`Command` is the modern idiom** and what you'll see in current LangChain/LangGraph docs and prebuilts. The `Command[Literal[...]]` return annotation lets LangGraph *draw* the graph correctly even though edges are dynamic. Use this style for new code; the structured-output + conditional-edge version is equally valid and slightly more explicit.

---

## 🔁 The Delegate → Work → Return Sequence

```mermaid
sequenceDiagram
    actor User
    participant Sup as 🧭 Supervisor
    participant Res as 🔬 Researcher
    participant Math as 🧮 Math

    User->>Sup: "18% of 2,450, plus a fact about LangGraph"
    Note over Sup: decide: math first
    Sup->>Math: goto math (delegate)
    Math->>Math: calculator("0.18 * 2450")
    Math-->>Sup: "441" (return)
    Note over Sup: decide: now research
    Sup->>Res: goto researcher (delegate)
    Res->>Res: web_search("LangGraph recent")
    Res-->>Sup: "LangGraph added ..." (return)
    Note over Sup: both done → FINISH
    Sup-->>User: "441; and LangGraph recently ..."
```
*Notice the **ping-pong**: the supervisor delegates, the worker does its narrow job and returns, the supervisor re-decides. Control never jumps worker-to-worker — it always passes back through the hub. That centralization is what makes the trace so easy to read.*

---

## 🪜 Scaling Up — Hierarchical Supervisors

One supervisor managing 4–6 workers is fine. Managing 20 is not — the router LLM's own context fills with worker descriptions and it starts mis-routing (the [tool-sprawl problem](./01-multi-agent-fundamentals.md), now at the supervisor level). The fix is **org-chart recursion**: group workers into *teams*, give each team its own supervisor, and put a *top* supervisor over the team supervisors.

```mermaid
flowchart TD
    U["👤 User"] --> TOP["🧭 Top Supervisor<br/>routes to TEAMS"]
    TOP -->|"goto: research_team"| RT["🧭 Research Team Supervisor"]
    TOP -->|"goto: writing_team"| WT["🧭 Writing Team Supervisor"]
    RT --> R1["🔬 Web Researcher"]
    RT --> R2["📚 Docs Researcher"]
    WT --> W1["✍️ Drafter"]
    WT --> W2["🔎 Editor"]
    RT -.return.-> TOP
    WT -.return.-> TOP

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    class TOP,RT,WT sup
    class R1,R2,W1,W2 worker
```
*Notice each team supervisor is **itself a compiled graph** — a [subgraph](../07-langgraph-advanced/04-workflow-orchestration.md). To the top supervisor, an entire team looks like a single node. This is how you scale past ~6–8 workers without any one router losing the plot.*

Mechanically, a team is a compiled `StateGraph` (a supervisor + its workers), and you `add_node("research_team", research_team_graph)` it into the parent. Handoffs across levels use `Command(graph=Command.PARENT, goto=...)` to navigate the *parent* graph from inside a subgraph.

```python
# Sketch: a team is just a compiled supervisor graph used as one node in the parent.
research_team = build_supervisor_graph(workers=[web_researcher, docs_researcher]).compile()
writing_team  = build_supervisor_graph(workers=[drafter, editor]).compile()

top = StateGraph(State)
top.add_node("top_supervisor", top_supervisor)
top.add_node("research_team", research_team)   # an entire team = one node
top.add_node("writing_team", writing_team)
# ... edges wiring top_supervisor to the teams and back ...
```

> ⚠️ **Each layer adds latency.** A 3-level hierarchy means a request may traverse top → team → worker → team → top before progressing. Only add layers when a flat supervisor genuinely can't keep workers straight. Most systems never need more than two levels.

---

## 📦 The `langgraph-supervisor` Prebuilt

Building the hub-and-spoke by hand (as above) is great for understanding and for full control. When you just want the standard pattern fast, the **`langgraph-supervisor`** package gives you `create_supervisor` — it wires the supervisor node, the worker nodes, the routing, and the return edges for you. Conceptually it produces *the same graph* you built above.

```python
# pip install langgraph-supervisor
from langgraph_supervisor import create_supervisor
from langgraph.prebuilt import create_react_agent

research_agent = create_react_agent(model, [web_search], name="researcher",
                                    prompt="You find facts.")
math_agent     = create_react_agent(model, [calculator], name="math",
                                    prompt="You do arithmetic.")

# The prebuilt builds the hub-and-spoke graph + handoff tools for you.
app = create_supervisor(
    agents=[research_agent, math_agent],
    model=model,
    prompt=("You manage a researcher and a math agent. "
            "Delegate to the right one; respond to the user when done."),
).compile()

app.invoke({"messages": [HumanMessage("18% of 2,450 and one LangGraph fact?")]})
```

> 🧭 **Build by hand vs prebuilt.** Use the prebuilt to ship the standard pattern quickly; drop to a hand-built `StateGraph` the moment you need custom state, validation nodes between workers, parallel delegation, or non-standard aggregation — exactly the "graduate to a custom graph" logic from [ReAct agents](../03-tools-and-agents/06-react-agents.md). The prebuilt is the floor, not the ceiling.
>
> 🧩 **Naming note.** In LangChain v1.0+, the equivalent built-in pattern is the **subagents** middleware (workers exposed as tools to a coordinating `create_agent`). Same idea — centralized control, results flow back through the coordinator — different entry point. This handbook teaches the v0.3 graph + `langgraph-supervisor` form; the concepts transfer directly.

---

## 🧺 Aggregating Worker Results

The supervisor doesn't just route — it eventually **synthesizes**. Two common designs:

1. **Implicit aggregation (transcript-based).** Workers append their outputs to the shared `messages` list; when the supervisor chooses `FINISH`, it (or a final node) summarizes the transcript into the answer. Simple; watch token growth.
2. **Explicit aggregation (structured state).** Workers write to dedicated state fields (`research_findings`, `computation`) via reducers; a final `synthesize` node composes them. Cleaner separation, and the natural fit for **parallel** workers (see [05 · Coordination](./05-multi-agent-coordination.md) on reducers).

```python
from operator import add

class State(TypedDict):
    messages: Annotated[list, add_messages]
    findings: Annotated[list[str], add]      # workers append; survives parallel writes
    _next: str

def synthesize(state: State) -> dict:
    joined = "\n".join(state["findings"])
    answer = model.invoke([HumanMessage(f"Compose a final answer from:\n{joined}")]).content
    return {"messages": [AIMessage(content=answer)]}
```

> ✅ Prefer **explicit aggregation** when workers run in parallel or when you want to keep the supervisor's context small — it reads structured fields instead of re-parsing a long transcript.

---

## 🌍 Real-World Connection

The supervisor pattern is the backbone of most production multi-agent systems: an enterprise copilot routes a question to a SQL agent, a docs agent, or a ticketing agent and stitches the answers; a research assistant delegates sub-questions to researchers and hands the pile to a writer. LangChain ships first-class support for exactly this — the `langgraph-supervisor` prebuilt and the v1.0 "subagents" middleware — precisely because it's the shape teams reach for most. Its dominance comes down to one property: **observability**. With every decision funneled through one node, you can trace, eval, and debug the system's "judgment" in one place — which matters enormously when the thing is making autonomous choices in front of customers. (See [10 · Observability](../10-observability-and-evaluation/README.md).)

---

## ✅ Best Practices
- **Make the supervisor's job *only* routing.** It decides who's next; it does not do worker work. Keep its prompt about delegation and the FINISH condition.
- **Give every worker a sharp, single-responsibility prompt and few tools.** The worker's quality is mostly its prompt + tool descriptions.
- **Always route workers back to the supervisor.** The `worker → supervisor` edge (or `Command(goto="supervisor")`) is the pattern's defining feature.
- **Define FINISH explicitly.** State, in the supervisor prompt, exactly when the task is complete — otherwise it loops.
- **Use `Command(goto)` for new code**; it colocates routing and state updates and matches current docs/prebuilts.
- **Aggregate explicitly** (structured state + a synthesize node) when workers run in parallel or context is tight.
- **Add a step cap / recursion limit** as a circuit breaker, and **trace** every decision.

## ❌ Anti-Patterns
- ❌ **A supervisor that also does the work.** If it researches *and* routes, you've recreated the overloaded single agent.
- ❌ **Workers that talk to each other.** That's a [swarm](./03-swarm-architectures.md), not a supervisor — don't blend them by accident.
- ❌ **No FINISH condition.** Guarantees an infinite loop and a `GraphRecursionError`.
- ❌ **One flat supervisor over 15+ workers.** It mis-routes from its own sprawl — go [hierarchical](#-scaling-up--hierarchical-supervisors).
- ❌ **Re-sending the full transcript to every worker forever.** Token costs balloon; pass scoped tasks/summaries ([05](./05-multi-agent-coordination.md)).
- ❌ **Hand-rolling everything when the prebuilt fits.** Don't reinvent `create_supervisor` for the standard case.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `GraphRecursionError` | Supervisor never chooses FINISH | Strengthen the FINISH instruction; add a step counter; raise `recursion_limit` only if truly needed |
| Supervisor keeps picking the same worker | Worker isn't actually advancing the task; supervisor can't tell | Have workers return clear "what I accomplished" summaries; sharpen the supervisor prompt |
| Wrong worker chosen | Vague worker descriptions / overlapping roles | Make each worker's purpose distinct and explicit in the supervisor prompt |
| Final answer ignores a worker's result | Aggregation drops it (transcript too long / not summarized) | Use explicit structured aggregation; summarize before FINISH |
| Workers receive bloated context | Whole transcript passed every hop | Pass a scoped task in `Command(update=...)`; summarize ([05](./05-multi-agent-coordination.md)) |
| Graph won't compile with `Command` | Missing `Command[Literal[...]]` return annotation | Annotate the node's return type so LangGraph knows the possible destinations |
| Supervisor "answers" instead of delegating | Prompt lets it do worker work | Restrict its tools/prompt to routing + FINISH only |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build the trio.** Implement a supervisor over three workers — `researcher`, `math`, and a new `writer` (a `create_react_agent` with no tools, prompt: "Write a clear final summary"). Ask a question needing all three and trace the routing.
2. **Switch idioms.** Re-implement your supervisor using `Command(goto=...)` instead of structured-output + conditional edges. Confirm the behavior is identical.
3. **Force FINISH.** Temporarily break the FINISH condition (always route to a worker) and observe the `GraphRecursionError`. Then fix it and add a `steps: int` counter to state that forces FINISH after N steps as a safety net.
4. **Go hierarchical (design).** On paper, split six workers into two teams of three, each with a team supervisor under a top supervisor. Which handoffs cross a graph boundary, and what `Command` flag do they need?
5. **Try the prebuilt.** Re-create exercise 1 with `langgraph-supervisor`'s `create_supervisor`. Compare the code length and the resulting graph.

<details>
<summary>💡 Solution sketch (3 — safety-net step cap)</summary>

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
    _next: str
    steps: int                                   # NEW

def supervisor(state: State) -> Command[Literal["researcher", "math", "writer", "__end__"]]:
    if state.get("steps", 0) >= 6:               # hard safety net
        return Command(goto=END, update={"_next": "FINISH"})
    decision = router_model.invoke([("system", SYS), *state["messages"]])
    goto = END if decision.next == "FINISH" else decision.next
    return Command(goto=goto, update={"_next": decision.next, "steps": state.get("steps", 0) + 1})
```
The step cap is a *circuit breaker*, not the primary stop condition — the supervisor's FINISH judgment should normally end things first.
</details>

---

## 🎯 Key Takeaways
- **A supervisor is an agent whose tools are other agents** — orchestrator–worker, the default multi-agent topology because it's the most observable.
- Implement the decision via **structured output + conditional edge** (explicit) or **`Command(goto=..., update=...)`** (modern, terse). Both are correct.
- **Workers are focused `create_react_agent`s that always return control to the supervisor.** The `worker → supervisor` edge is the defining feature.
- **Define FINISH explicitly** and add a **step/recursion cap** so the loop terminates.
- **Aggregate explicitly** (structured state + synthesize node) for parallel workers or tight context.
- **Scale with hierarchy** (team supervisors as subgraphs) past ~6–8 workers; use **`langgraph-supervisor`** for the standard case and a hand-built graph when you need custom control.

## 🔗 Related Topics
- ← [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md) — topologies & the single-vs-multi decision.
- → [03 · Swarm Architectures](./03-swarm-architectures.md) — the decentralized contrast (no hub).
- → [04 · Routing Agents](./04-routing-agents.md) — a supervisor that makes exactly one decision.
- → [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md) — aggregation, parallelism, termination in depth.
- → [06 · Research Agents](./06-research-agents.md) · [07 · Coding Agents](./07-coding-agents.md) — supervisors applied.
- ← [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md) — the loop the supervisor mirrors; workers are these.
- ← [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md) · [06 · Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) — the routing machinery.

## 📚 Interview Notes / Further Reading
- **Q: What is the supervisor / orchestrator-worker pattern?** *A central router LLM that, on each turn, decides which specialized worker should act next, delegates to it, collects the result, and re-decides — ending when it chooses to finish. Workers always report back to the supervisor; they don't talk to each other.*
- **Q: How does the supervisor decide and route in LangGraph?** *Two idioms: (1) structured output (e.g. a Pydantic `Route` with a `next` field) read by a conditional edge; (2) the node returns `Command(goto=next, update=...)`, routing and updating state in one object. The second is the modern, prebuilt style.*
- **Q: How is a supervisor different from a router?** *A router makes a single classification decision and dispatches once; a supervisor maintains state and runs a managed loop, delegating repeatedly and aggregating until done.*
- **Q: How do you stop a supervisor from looping forever?** *An explicit FINISH route in the supervisor's decision, reinforced by a step counter and LangGraph's `recursion_limit` as a circuit breaker.*
- **Q: How do you scale beyond a handful of workers?** *Hierarchically — group workers into teams, each with its own supervisor (a subgraph), under a top supervisor. Cross-boundary handoffs use `Command(graph=Command.PARENT, goto=...)`.*
- **Q: When use `langgraph-supervisor` vs build it yourself?** *Use the prebuilt for the standard hub-and-spoke; build a custom `StateGraph` when you need custom state, inter-worker validation nodes, parallel delegation, or bespoke aggregation.*
- Docs: [LangGraph supervisor concept](https://langchain-ai.github.io/langgraph/concepts/multi_agent/#supervisor), [`langgraph-supervisor`](https://github.com/langchain-ai/langgraph-supervisor-py), [subagents pattern](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents).
