# Agent Executors

> **Level:** 🟡 Intermediate
> **Section:** 03-tools-and-agents · **Prerequisites:** [04 · Agents](./04-agents.md), [01 · Tool Calling](./01-tool-calling-and-function-calling.md)
> **You'll be able to:** read and operate the legacy `AgentExecutor` loop, and explain precisely why LangGraph supersedes it.

## 📌 What You'll Learn
- What an `AgentExecutor` *is* — the runtime that actually runs the [agent loop](./04-agents.md).
- **Intermediate steps**, `max_iterations`, `max_execution_time`, parsing-error handling, returning steps, and streaming.
- The hard limits of the executor — and **why LangGraph supersedes it** (control, state, persistence, HITL).
- How to **migrate** an `AgentExecutor` to a LangGraph agent.

> ⚠️ **Read this to understand and migrate existing code — not to start new projects.** `AgentExecutor` is legacy. New agents should be built with LangGraph ([06 · ReAct Agents](./06-react-agents.md)). This file exists because there is a *lot* of `AgentExecutor` code and tutorials in the world, and you need to read it fluently and migrate it confidently.

---

## 🧠 Intuition First (Why This Exists)

In [Agents](./04-agents.md) we said an agent is "a loop." But a loop needs a **driver** — something that actually calls the model, sees the tool requests, runs the tools, feeds results back, and checks "are we done yet?" on every pass.

The `create_*_agent` constructors produce only the **brain**: a runnable that, given the conversation so far, returns *the next action* (which tool + args) or *the final answer*. The brain decides **one step**. It does **not** run tools and it does **not** loop.

The **`AgentExecutor`** is the **driver** wrapped around that brain. It's the `while` loop you hand-wrote in [Tool Calling](./01-tool-calling-and-function-calling.md), turned into a reusable, configurable runtime: ask the brain → if it wants a tool, run it → feed the result back → repeat → stop when the brain answers or a limit trips.

> 🧠 **The analogy.** The agent (brain) is a chess engine that, given a board, outputs the *next move*. The `AgentExecutor` is the *arbiter* that actually moves the piece, updates the board, hands it back, and enforces the clock and the rules ("max 50 moves, then it's a draw"). The engine thinks; the arbiter runs the game and stops it.

Separating "decide one step" (agent) from "run the loop" (executor) was the key design improvement over the even-older `initialize_agent` ([history in 04](./04-agents.md)). The trouble — as we'll see — is that the executor's loop is a **black box**: you can configure a handful of knobs, but you can't reach inside it to add custom state, pause for a human, or branch on a condition. That ceiling is exactly what pushed the ecosystem to LangGraph.

---

## 🏗️ Mental Model — Brain vs. Driver

```mermaid
flowchart LR
    subgraph Brain["🧠 Agent (the brain) — decides ONE step"]
        B["runnable:<br/>(input, history) → AgentAction | AgentFinish"]
    end
    subgraph Driver["🔁 AgentExecutor (the driver) — runs the LOOP"]
        L["while not finished and within limits:<br/>1. ask brain<br/>2. run the tool it chose<br/>3. record (action, observation)<br/>4. feed back"]
    end
    Tools["🔧 Tools"]
    B --> Driver
    L -->|invoke chosen tool| Tools
    Tools -->|observation| L
    L -->|next step| B

    classDef brain fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef driver fill:#fef3c7,stroke:#b45309,color:#000
    class B brain
    class L driver
```
*Notice the brain emits one of two things: an **`AgentAction`** ("call tool X with args Y") or an **`AgentFinish`** ("here's the answer"). The executor loops on `AgentAction`s and exits on `AgentFinish`. That two-outcome contract is the whole protocol.*

The two key data types:
- **`AgentAction`** — `{tool, tool_input, log}`: the brain wants to run a tool.
- **`AgentFinish`** — `{return_values, log}`: the brain is done; here's the output.
- **intermediate step** — a `(AgentAction, observation)` pair: "I called this tool, and here's what it returned." The growing list of these is the agent's working memory within a run.

---

## ⚙️ How It Works — The Executor Loop

```mermaid
flowchart TD
    Start(["invoke(input)"]) --> Ask["Ask agent for next step"]
    Ask --> Decide{"AgentAction or AgentFinish?"}
    Decide -->|AgentFinish| Out["Return output<br/>(+ intermediate_steps if asked)"]
    Decide -->|AgentAction| Limits{"Within max_iterations<br/>& max_execution_time?"}
    Limits -->|no| Stop["Stop early<br/>(early_stopping_method)"]
    Limits -->|yes| Run["Run the chosen tool"]
    Run --> Obs["Capture observation<br/>(or handle tool error)"]
    Obs --> Record["Append (action, observation)<br/>to intermediate_steps"]
    Record --> Ask
    Out --> End([done])
    Stop --> End

    classDef warn fill:#fee2e2,stroke:#b91c1c,color:#000
    class Stop,Limits warn
```
*Notice the **two** exits: a clean `AgentFinish`, or a forced stop when a limit trips. The limit check happens **every** iteration — that's the circuit breaker from [04](./04-agents.md), made concrete.*

### Building and running one

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"{city}: 18°C, light rain"

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# The prompt MUST include an "agent_scratchpad" placeholder — that's where the
# executor injects the running list of (action, observation) intermediate steps
# so the brain can see what it has already tried.
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use tools when you need live facts."),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),   # ← required, easy to forget
])

# 1) Build the BRAIN (decides one step). It does NOT run tools or loop.
agent = create_tool_calling_agent(model, [get_weather], prompt)

# 2) Wrap it in the DRIVER (runs the loop) with safety limits.
executor = AgentExecutor(
    agent=agent,
    tools=[get_weather],
    max_iterations=5,            # hard cap on reason→act cycles (circuit breaker)
    max_execution_time=30,       # wall-clock seconds
    return_intermediate_steps=True,  # also hand back the (action, observation) trail
    handle_parsing_errors=True,  # don't crash on a malformed step — feed the error back
    verbose=True,                # print each step (handy while learning)
)

result = executor.invoke({"input": "What's the weather in Paris?"})
print(result["output"])              # the final answer
print(len(result["intermediate_steps"]))  # how many tool calls it took
```

### The knobs that matter

| Parameter | What it does | Why you set it |
|---|---|---|
| `max_iterations` | Max reason→act cycles before forced stop | **The circuit breaker.** Prevents infinite loops |
| `max_execution_time` | Wall-clock ceiling (seconds) | Protects latency SLAs / on-call humans |
| `return_intermediate_steps` | Also return the `(action, observation)` list | Debugging, UI ("agent did X, Y, Z"), evaluation |
| `handle_parsing_errors` | On a malformed brain output, feed the error back instead of raising | Resilience against occasional bad generations |
| `early_stopping_method` | What to do when a limit trips (`"force"`) | Controls the shape of the forced exit |
| `verbose` | Print each step to stdout | Learning/local debugging (use tracing in prod) |

### Intermediate steps — the agent's working memory

`return_intermediate_steps=True` exposes the run's trail:

```python
for action, observation in result["intermediate_steps"]:
    print(f"TOOL : {action.tool}({action.tool_input})")
    print(f"OBS  : {observation}")
# TOOL : get_weather({'city': 'Paris'})
# OBS  : Paris: 18°C, light rain
```

This is gold for debugging and for rendering a "here's what the agent did" timeline — though in production you'd lean on [tracing](../10-observability-and-evaluation/03-tracing.md) for the full picture.

### Parsing errors

Older agent types parsed the model's *text* into actions; a stray token broke parsing and raised. `handle_parsing_errors=True` (or a custom message/handler) catches that and feeds the error back so the model can retry. With native tool-calling agents this is far rarer — another reason native tool calling beat the old text-format approach ([04 history](./04-agents.md)).

### Streaming

`AgentExecutor` can stream its progress so a UI updates as the agent works:

```python
for chunk in executor.stream({"input": "What's the weather in Paris?"}):
    # Chunks arrive as the agent acts: tool starts/ends and the final output.
    if "actions" in chunk:
        for a in chunk["actions"]:
            print("→ calling", a.tool)
    elif "steps" in chunk:
        for s in chunk["steps"]:
            print("← observed", s.observation)
    elif "output" in chunk:
        print("FINAL:", chunk["output"])
```

This works, but the streaming surface is coarse-grained and quirky — you get actions/steps/output, not the fine-grained token- and node-level control LangGraph's `.stream(stream_mode=...)` gives you. Yet another paper cut.

---

## 🧱 The Ceiling — Why LangGraph Supersedes `AgentExecutor`

`AgentExecutor` works, but its loop is **closed**. You can turn the handful of knobs above; you cannot reach inside. The moment you need anything beyond "loop until done," you hit a wall:

```mermaid
flowchart TD
    Need["Real-world needs"] --> N1["Pause for human approval<br/>before a risky tool"]
    Need --> N2["Persist state; resume<br/>after a crash/days later"]
    Need --> N3["Branch: route to different<br/>sub-flows by condition"]
    Need --> N4["Custom state beyond<br/>messages (counters, scratch)"]
    Need --> N5["Fine-grained streaming<br/>(per-node, per-token)"]

    N1 & N2 & N3 & N4 & N5 --> Wall["🧱 AgentExecutor: opaque loop —<br/>no clean hooks for any of these"]
    Wall --> LG["✅ LangGraph: loop = explicit graph<br/>→ all of the above are first-class"]

    classDef wall fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    class Wall wall
    class LG good
```
*Notice every need is about **reaching into the loop** — pausing it, persisting it, branching it, extending its state. The executor hides the loop; LangGraph makes it an inspectable graph, so each need becomes a normal feature instead of a hack.*

### Side-by-side

| Capability | `AgentExecutor` (legacy) | LangGraph agent (modern) |
|---|---|---|
| The loop | Hidden, fixed `while` loop | **Explicit graph** you can inspect & edit |
| State | Essentially just messages + scratchpad | **Arbitrary typed state** (`TypedDict` + reducers) |
| Persistence / resume | None built in | **Checkpointers** — durable, resumable across crashes/sessions |
| Human-in-the-loop | Awkward (callbacks/hacks) | **First-class `interrupt`** — pause, get approval, resume |
| Control flow / branching | One linear loop | **Conditional edges, cycles, sub-graphs** |
| Streaming granularity | Coarse (actions/steps/output) | **Per-node, per-token, multiple stream modes** |
| Memory across turns | Bolt-on `ConversationBufferMemory` | **Native** via checkpointer + thread id |
| Debuggability | `verbose` + intermediate steps | Graph viz + step-through + full [tracing](../10-observability-and-evaluation/03-tracing.md) |
| Status | **Legacy** — read & migrate | **Recommended** for all new work |

The headline: **LangGraph treats the agent loop as data** (a graph with state) rather than as a hidden control structure. Once the loop is data, *control*, *state*, *persistence*, and *human-in-the-loop* stop being special cases and become ordinary graph features. (Those four words — control, state, persistence, HITL — are the whole argument; commit them to memory.)

> 🔗 Persistence and HITL are exactly what [07 · LangGraph Advanced](../07-langgraph-advanced/01-checkpointing.md) and [05 · Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md) are about. They are *impossible* to do cleanly inside an `AgentExecutor` — that's the punchline.

---

## 🔁 Migration Note — `AgentExecutor` → LangGraph

The good news: for a standard tool-calling agent, migration is nearly a one-liner. The prebuilt `create_react_agent` ([06](./06-react-agents.md)) gives you the same loop with all the upside.

```python
# ── BEFORE: legacy AgentExecutor ─────────────────────────────────────────────
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])
agent = create_tool_calling_agent(model, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, max_iterations=5)
out = executor.invoke({"input": "What's the weather in Paris?"})
print(out["output"])

# ── AFTER: LangGraph prebuilt ────────────────────────────────────────────────
from langgraph.prebuilt import create_react_agent

# No separate prompt scaffold, no agent_scratchpad, no manual MessagesPlaceholder.
# The system message goes straight in as `prompt`.
graph = create_react_agent(model, tools, prompt="You are a helpful assistant.")
out = graph.invoke({"messages": [("user", "What's the weather in Paris?")]})
print(out["messages"][-1].content)
```

Key differences when migrating:
- **No `agent_scratchpad`.** LangGraph keeps the working trail in graph state automatically; you don't wire a placeholder.
- **I/O is a message list.** Input is `{"messages": [...]}`; output is `result["messages"]` (the final message is the answer), not `result["output"]`.
- **Caps:** `max_iterations` → set `recursion_limit` (in the config) or build a custom graph for finer control.
- **Free upgrades:** add a `checkpointer` for persistence/memory, and `interrupt` for human approval — neither was possible before. (See [06](./06-react-agents.md) and [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md).)

> ✅ **Migration rule of thumb:** swap `create_*_agent` + `AgentExecutor` for `create_react_agent`, move your system text into `prompt`, change the I/O shape to messages, and you're done — now with persistence/HITL available the moment you want them.

---

## 🌍 Real-World Connection

Plenty of production systems built in 2023 still run on `AgentExecutor`, and you'll meet them. The classic migration trigger is a feature request the executor can't grant: *"a human must approve refunds before they execute"* or *"resume the workflow tomorrow where it left off."* There's no clean place to bolt either onto a closed `while` loop. Teams rewrite the agent on LangGraph, where approval is an `interrupt` node and resumability is a checkpointer — turning a blocked roadmap into a few hours of work. Recognizing legacy executor code (and knowing the swap is small) is a genuinely valuable, very common engineering task.

---

## ✅ Best Practices
- **For new code, skip it** — start at [`create_react_agent`](./06-react-agents.md).
- **If maintaining an executor:** always set `max_iterations` and `max_execution_time`; the loop is the dangerous part.
- **Turn on `return_intermediate_steps`** for debugging and UI, and prefer real [tracing](../10-observability-and-evaluation/03-tracing.md) over `verbose` in prod.
- **Set `handle_parsing_errors`** so a single bad generation doesn't crash the run.
- **Plan the migration** the moment you need persistence, HITL, branching, or custom state — those are signals you've outgrown the executor.

## ❌ Anti-Patterns
- ❌ **Choosing `AgentExecutor` for a greenfield agent.** You're starting on a deprecated path.
- ❌ **Running it without caps.** The hidden loop will happily spin forever.
- ❌ **Forgetting the `agent_scratchpad` placeholder.** The brain loses its working memory and repeats actions or errors.
- ❌ **Fighting the executor to add HITL/persistence** via callback hacks. That fight *is* the signal to migrate.
- ❌ **Relying on `output` shape after migrating.** LangGraph returns messages — update downstream code.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `KeyError: 'agent_scratchpad'` / agent repeats itself | Missing `MessagesPlaceholder("agent_scratchpad")` | Add it to the prompt (executor injects steps there) |
| Runs forever / huge cost | No `max_iterations`/`max_execution_time` | Set both; investigate why the model won't finish |
| Crashes on a weird model output | Unhandled parsing error | `handle_parsing_errors=True` (or a custom handler) |
| Can't add a human-approval pause | Executor has no hook for it | Migrate to LangGraph + `interrupt` ([05 · HITL](../05-reasoning-patterns/05-human-in-the-loop.md)) |
| Can't resume after a crash | No persistence in the executor | Migrate to LangGraph + a checkpointer ([07](../07-langgraph-advanced/01-checkpointing.md)) |
| `result["output"]` missing after migration | LangGraph returns messages | Use `result["messages"][-1].content` |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build a legacy executor** with two tools (`get_weather`, `web_search`), `return_intermediate_steps=True`, `max_iterations=4`, and `verbose=True`. Ask a two-hop question ("weather where the Eiffel Tower is"). Print the intermediate steps and count the tool calls.
2. **Trip the cap.** Add a deliberately unhelpful tool (returns `"no data, try again"` every time) and a query that tempts the model to keep retrying. Watch `max_iterations` force a stop. Note what the output looks like on forced stop.
3. **Migrate.** Re-implement (1) with `create_react_agent`. Confirm equivalent behavior, then **add a `MemorySaver` checkpointer** and ask a follow-up that relies on memory ("...and what about Tokyo?") — something the executor version couldn't do cleanly.

<details>
<summary>💡 Hint</summary>

For (3), `from langgraph.checkpoint.memory import MemorySaver`; pass `checkpointer=MemorySaver()` to `create_react_agent`, and invoke with a `config={"configurable": {"thread_id": "demo"}}`. Re-invoking with the **same** `thread_id` makes the second question see the first turn's context — persistence the legacy executor lacked. Full walkthrough in [06](./06-react-agents.md).
</details>

---

## 🎯 Key Takeaways
- `create_*_agent` builds the **brain** (decides one step → `AgentAction`/`AgentFinish`); **`AgentExecutor`** is the **driver** that runs the loop and enforces limits.
- Core knobs: `max_iterations`, `max_execution_time`, `return_intermediate_steps`, `handle_parsing_errors`. **Intermediate steps** are the run's working memory.
- The executor's loop is a **black box** — fine for "loop until done," but with no clean hooks for **control, state, persistence, or HITL**.
- **LangGraph supersedes it** by making the loop an explicit, stateful graph; those four needs become first-class features.
- **Migration is small**: `create_react_agent` + move the system text to `prompt` + switch to message I/O — and you unlock persistence and human-in-the-loop for free.

## 🔗 Related Topics
- ← [04 · Agents](./04-agents.md) — the loop concept the executor implements.
- → [06 · ReAct Agents](./06-react-agents.md) — the modern replacement, with full code.
- → [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) — the persistence the executor lacks.
- → [05 · Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md) — `interrupt`, impossible in the executor.
- → [10 · Tracing](../10-observability-and-evaluation/03-tracing.md) — debugging beyond `verbose`/intermediate steps.

## 📚 Interview Notes / Further Reading
- **Q: What's the difference between an agent and an `AgentExecutor`?** *The agent is the brain — a runnable that returns the next action (`AgentAction`) or the final answer (`AgentFinish`). The `AgentExecutor` is the runtime loop that runs the chosen tools, records intermediate steps, feeds results back, and enforces stopping limits.*
- **Q: What are intermediate steps?** *The list of `(AgentAction, observation)` pairs accumulated during a run — the agent's working memory and the basis for debugging/UI.*
- **Q: Why did LangGraph supersede `AgentExecutor`?** *The executor's loop is opaque, so control flow, custom state, persistence, and human-in-the-loop are hard or impossible. LangGraph represents the loop as an explicit stateful graph, making all four first-class.*
- **Q: How do you migrate an `AgentExecutor` to LangGraph?** *Replace `create_*_agent` + `AgentExecutor` with `create_react_agent`, move the system prompt into `prompt`, switch to `{"messages": [...]}` I/O, and add a checkpointer/interrupts as needed.*
- **Q: What does `handle_parsing_errors` do?** *Catches a malformed agent output and feeds the error back to the model to retry, instead of raising — important for the older text-parsing agent types, less so for native tool-calling ones.*
- Official docs: [LangChain — `AgentExecutor`](https://python.langchain.com/docs/how_to/agent_executor/), [Migrating to LangGraph agents](https://python.langchain.com/docs/how_to/migrate_agent/).
