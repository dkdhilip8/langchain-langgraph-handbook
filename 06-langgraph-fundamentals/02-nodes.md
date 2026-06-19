# Nodes

> **Level:** 🟡 Intermediate
> **Section:** 06-langgraph-fundamentals · **Prerequisites:** [State Graphs](./01-state-graphs.md), [Chat Models](../01-langchain-core/02-chat-models.md), [Tools](../03-tools-and-agents/02-tools.md)
> **You'll be able to:** write nodes correctly — understand exactly what a node receives and returns, build sync and async nodes, use nodes that call models/tools/chains, drop in runnables as nodes, and inject runtime config.

## 📌 What You'll Learn
- The **node contract**: a node is a function `state -> partial state update`.
- Precisely **what a node receives** (the current state, plus optional `config`/runtime) and **what it returns** (a dict of channel updates).
- **Sync vs async** nodes, and when each matters.
- Nodes that **call models, tools, and chains** — the workhorses of real graphs.
- Using **`RunnableLambda` / any Runnable** as a node, and the prebuilt **`ToolNode`**.
- **Config & runtime injection** — passing per-run settings (like a `thread_id`, user id, or model choice) into nodes.
- **Multiple return keys** — updating several channels in one node.

## 🧠 Intuition First (Why This Exists)

In [lesson 01](./01-state-graphs.md) you saw the skeleton: state, nodes, edges. Nodes are where the **work** happens. Everything your application actually *does* — call an LLM, run a tool, query a database, validate output, format a prompt — lives inside a node.

The genius of LangGraph's node design is its **radical simplicity**: a node is just a function that takes the state and returns *what changed*. That's it. No base class to inherit, no lifecycle hooks to implement, no special return type. If you can write a Python function, you can write a node.

> 🧠 **Analogy — a worker at a station.** Think of a node as a worker at one station on a workbench. The worker is handed the **current state of the workpiece** (the shared state), does *one* job, and hands back **only the parts they changed** — a sticky note saying "I set the `draft` field to this" — not the entire workpiece. They don't need to know who worked before them or who's next; they just transform their slice. The framework takes their sticky note and merges it into the shared workpiece (via [reducers](./05-state-management-and-reducers.md)). This is why nodes compose so cleanly: each is a pure, local transformation.

**Why "return only what changed" matters.** A node returning a *partial* update (not the whole state) is the design choice that makes everything else work. It means reducers can merge updates intelligently (append to `messages`, overwrite `turn`), parallel nodes can each contribute their piece without clobbering the others, and you can reason about each node in isolation. Returning the entire state would force every node to know about every channel — coupling them all together and defeating the purpose.

## 🏗️ Mental Model — The Node I/O Contract

```mermaid
flowchart LR
    IN["📥 INPUT<br/>the current State<br/>(read-only: read what you need)<br/><br/>+ optional: config / runtime"]
    FN(["⚙️ your function<br/>def node(state) -> dict"])
    OUT["📤 OUTPUT<br/>a PARTIAL update: a dict<br/>{channel: new_value, ...}<br/>(only the channels you change)"]

    IN --> FN --> OUT
    OUT -.->|reducers merge it| STATE["🗃️ shared State<br/>(updated for the next node)"]

    classDef io fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef fn fill:#fff3cd,stroke:#f57f17,color:#000
    classDef st fill:#d4f4dd,stroke:#2e7d32,color:#000
    class IN,OUT io
    class FN fn
    class STATE st
```

*Notice the contract is a tight loop: **receive state → do work → return a partial dict → reducers merge it**. The dashed arrow is the only "magic" — LangGraph takes your returned dict and applies each channel's reducer to fold it into the state. Your function never touches the state object directly; it just reads inputs and returns outputs, like a pure function. That purity is what makes nodes testable in isolation (call the function with a dict, assert on the returned dict — no graph needed).*

> 🎯 **The node contract in one line:** `node(state[, config/runtime]) -> {channels to update}`. Receives the current state, returns *only* what changed.

### Node as a pure update

```mermaid
stateDiagram-v2
    direction LR
    state "State BEFORE" as Before
    state "node runs" as Node
    state "State AFTER" as After

    Before --> Node: passed in (read-only)
    Node --> After: returns {draft: '...'}\nreducer merges → After
    note right of Node
        The node sees Before,
        returns ONLY the diff,
        and the reducer produces
        After. No in-place mutation.
    end note
```
*Notice the node is a function from one state to (a description of) the next state. Think `After = reducer(Before, node(Before))`. Treating the input as read-only and returning a diff is both the idiom and the safe path.*

## ⚙️ How It Works

### What a node receives

By default, a node receives **one argument: the current state**. LangGraph passes the whole state object (the merged value of all channels). You read whatever you need:

```python
def draft_reply(state: State) -> dict:
    last_user_msg = state["messages"][-1]      # read a channel
    tone = state.get("tone", "neutral")        # read with a default
    # ... use them ...
    return {"draft": f"({tone}) reply to: {last_user_msg.content}"}
```

A node can optionally take a **second argument** to receive per-run configuration and runtime context — covered under [Config & runtime injection](#config--runtime-injection) below.

### What a node returns

A node returns a **`dict`** whose keys are channel names from the state schema and whose values are the updates for those channels:

```python
def my_node(state: State) -> dict:
    return {"messages": [some_ai_message], "step": state["step"] + 1}
```

Rules to internalize:

- **Return only the channels you change.** Omitted channels keep their current value. This is the partial-update contract.
- **The value is fed to that channel's reducer.** For `messages` (with `add_messages`), `{"messages": [msg]}` *appends*. For a plain `int`, the value *overwrites*.
- **Returning `{}` or `None`** means "I changed nothing" — a valid no-op (e.g., a node that only logs or routes).
- **You may return keys not in the input schema** as long as the channel exists in the *overall* graph state — this is how you write to a "private" channel ([lesson 05](./05-state-management-and-reducers.md)).

> 🐛 A common mistake is returning a bare value (`return ai_message`) instead of a dict (`return {"messages": [ai_message]}`). A node must return a dict keyed by channel (or a `Command` — see [lesson 04](./04-conditional-edges.md)). Returning anything else raises an error at runtime.

### Sync vs async nodes

A node can be a **synchronous** function (`def`) or an **asynchronous** one (`async def`). Use async when the node does I/O — almost always the case when it calls a model or a network tool — and you want to run the graph with `ainvoke`/`astream` for concurrency.

```python
# Synchronous node — fine for scripts, notebooks, and CPU-bound work.
def sync_node(state: State) -> dict:
    reply = model.invoke(state["messages"])     # blocking call
    return {"messages": [reply]}

# Asynchronous node — preferred for production servers handling many requests.
async def async_node(state: State) -> dict:
    reply = await model.ainvoke(state["messages"])  # non-blocking
    return {"messages": [reply]}
```

```mermaid
flowchart TB
    subgraph SYNC["Sync: def node(state)"]
        S1["graph.invoke / graph.stream"] --> S2["node blocks the thread<br/>during model/tool I/O"]
    end
    subgraph ASYNC["Async: async def node(state)"]
        A1["graph.ainvoke / graph.astream"] --> A2["node awaits I/O — the event loop<br/>can serve other requests meanwhile"]
    end

    classDef s fill:#fff3cd,stroke:#f57f17,color:#000
    classDef a fill:#d4f4dd,stroke:#2e7d32,color:#000
    class S1,S2 s
    class A1,A2 a
```

*Notice the trade-off. **Sync** is simplest and perfect for learning, scripts, and notebooks. **Async** lets one process handle many concurrent runs efficiently — essential when you're serving an API where dozens of users hit the graph at once, and especially when [parallel nodes](./03-edges.md) each await a model call. You can mix sync and async nodes in one graph; just match your run method (`invoke` vs `ainvoke`) to your needs. See [LangChain async](../01-langchain-core/02-chat-models.md) and [production scaling](../11-production/02-scaling-considerations.md).*

> ✅ **Rule of thumb:** write `async def` nodes with `await model.ainvoke(...)` for anything that will run in a server. Use sync for prototypes. Don't put blocking I/O inside an `async def` node (it stalls the event loop) — use the `await`able variants.

### Nodes that call models, tools, and chains

This is the bread and butter. A node is just Python, so it can call anything in the [LangChain ecosystem](../00-foundations/04-langchain-architecture.md).

**A node that calls a model:**

```python
from langchain_anthropic import ChatAnthropic
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

def agent(state: State) -> dict:
    # Pass the whole conversation; get one AIMessage back.
    return {"messages": [model.invoke(state["messages"])]}
```

**A node that calls a model with bound tools** (the model may *request* a tool call):

```python
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Search the knowledge base for a query."""
    return f"results for {query}"

model_with_tools = model.bind_tools([search])

def agent(state: State) -> dict:
    # If the model decides a tool is needed, the returned AIMessage will carry
    # .tool_calls — which a downstream tool node (or a conditional edge) handles.
    return {"messages": [model_with_tools.invoke(state["messages"])]}
```

**A node that runs an LCEL chain:**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

summarize_chain = (
    ChatPromptTemplate.from_messages([("system", "Summarize in one sentence."),
                                      ("human", "{text}")])
    | model
    | StrOutputParser()
)

def summarize(state: State) -> dict:
    summary = summarize_chain.invoke({"text": state["document"]})
    return {"summary": summary}
```

**A node that calls a plain tool/function directly:**

```python
def fetch_user(state: State) -> dict:
    user = db.get_user(state["user_id"])     # ordinary Python — DB, API, anything
    return {"user_record": user}
```

> 🧠 The mental model holds in every case: the node *reads* from state, *does* something (model/tool/chain/DB), and *returns* the channels it changed. The graph doesn't care what's inside — only that you return a partial update.

### Runnables as nodes (and the prebuilt `ToolNode`)

A node doesn't have to be a function you write — **any LangChain `Runnable`** can be a node, because a Runnable already speaks `invoke(state) -> output`. The two most useful forms:

**`RunnableLambda`** wraps a plain callable as a Runnable (handy when you want tracing/config plumbing):

```python
from langchain_core.runnables import RunnableLambda

# Equivalent to add_node("double", lambda s: {"value": s["value"] * 2})
builder.add_node("double", RunnableLambda(lambda s: {"value": s["value"] * 2}))
```

**`ToolNode`** is a prebuilt node that **executes any tool calls found in the last message** and appends the results as `ToolMessage`s. It's the standard "tools" node in agent graphs — you almost never hand-write tool execution.

```python
from langgraph.prebuilt import ToolNode

tools = [search]
# This node looks at state["messages"][-1], runs every tool call it finds,
# and returns {"messages": [ToolMessage(...), ...]} — appended via add_messages.
builder.add_node("tools", ToolNode(tools))
```

```mermaid
flowchart LR
    A["agent node<br/>model.bind_tools([...]).invoke(...)"] -->|"AIMessage with .tool_calls"| T["ToolNode([...])<br/>runs the requested tools"]
    T -->|"ToolMessage(s) appended"| S["state.messages grows"]
    classDef n fill:#fff3cd,stroke:#f57f17,color:#000
    class A,T n
```
*Notice the division of labor: the **agent node** decides *which* tools to call (the model emits `tool_calls`); the **`ToolNode`** actually *runs* them and writes the results back. Pairing these two — wired in a loop by a [conditional edge](./04-conditional-edges.md) — is the entire agent pattern, and it's what [`create_react_agent`](../03-tools-and-agents/06-react-agents.md) builds for you under the hood.*

### Config & runtime injection

Sometimes a node needs **per-run information** that isn't part of the state — a `thread_id`, the current user, a request-scoped DB handle, or a runtime choice of model. LangGraph injects this through an optional **second parameter** typed as `RunnableConfig`. You pass values in the `config` argument of `invoke`/`stream` under `configurable`.

```python
from langchain_core.runnables import RunnableConfig

def personalized(state: State, config: RunnableConfig) -> dict:
    # Per-run settings arrive under config["configurable"].
    user = config["configurable"].get("user_name", "there")
    return {"messages": [AIMessage(f"Hello {user}!")]}

# ... build & compile ...
graph.invoke(
    {"messages": []},
    config={"configurable": {"user_name": "Ada", "thread_id": "conv-1"}},
)
```

> 💡 **State vs config — which holds what?** Put **evolving conversation data** in the **state** (messages, drafts, results — things nodes update). Put **per-run, mostly-static context** in the **config** (`thread_id`, user id, feature flags, a chosen model name). The `thread_id` in particular is how a [checkpointer](../07-langgraph-advanced/01-checkpointing.md) knows *which* conversation a run belongs to. The modern typed alternative for static context is the **runtime context** API (`langgraph.runtime`); `RunnableConfig` remains the widely-used, simplest form and is what you'll see most often.

### Multiple return keys

A node can update several channels at once — just include each key in the returned dict:

```python
def classify_and_tag(state: State) -> dict:
    label = classifier.invoke(state["messages"][-1].content)
    return {
        "label": label,                 # overwrite a scalar
        "messages": [AIMessage(f"Classified as: {label}")],  # append a message
        "history": [label],             # append to a custom list channel
    }
```

*Each key is merged by **its own** channel's reducer — `label` overwrites, `messages` and `history` append. One node, three channels, three different merge behaviors, no extra ceremony.*

## 💻 Code Examples

> 💡 Requires `langgraph` and a provider package — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. A node is just a testable function

The cleanest thing about the node contract: you can unit-test a node with a plain dict, no graph required.

```python
from langchain_core.messages import HumanMessage, AIMessage

def echo_node(state) -> dict:
    """Echo the user's last message back, uppercased."""
    last = state["messages"][-1].content
    return {"messages": [AIMessage(last.upper())]}

# TEST it directly — no StateGraph, no compile, no model:
result = echo_node({"messages": [HumanMessage("hello")]})
assert result == {"messages": [AIMessage("HELLO")]}  # (compare .content in practice)
print(result["messages"][0].content)  # → "HELLO"
```

*This is a major practical benefit: because nodes are pure functions of state, your graph's logic is testable without spinning up the runtime or hitting an API.*

### 2. Sync and async versions of a model node

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

async def agent(state: State) -> dict:
    reply = await model.ainvoke(state["messages"])   # async I/O
    return {"messages": [reply]}

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()

# Run with the async interface to match the async node:
import asyncio
async def main():
    out = await graph.ainvoke({"messages": [HumanMessage("Hi in 3 words.")]})
    print(out["messages"][-1].content)
asyncio.run(main())
```

### 3. A node that runs tools via `ToolNode`, plus a model node

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

class State(TypedDict):
    messages: Annotated[list, add_messages]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools([multiply])

def agent(state: State) -> dict:
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode([multiply]))   # prebuilt tool-executing node
builder.add_edge(START, "agent")
builder.add_edge("agent", "tools")   # (simplified: always go to tools — see lesson 04 for the conditional version)
builder.add_edge("tools", END)
graph = builder.compile()

out = graph.invoke({"messages": [HumanMessage("What is 6 times 7? Use the tool.")]})
for m in out["messages"]:
    print(type(m).__name__, "→", getattr(m, "content", ""))
# Human → ... | AI (with tool_calls) → ... | Tool → 42
```

*Real agents replace that hard `agent → tools` edge with a **conditional edge** so the graph only visits `tools` when the model actually requested one — and loops back to `agent` afterward. That's exactly [lesson 04](./04-conditional-edges.md).*

### 4. A node using `config` for per-run context

```python
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage

def greet(state, config: RunnableConfig) -> dict:
    name = config["configurable"].get("user_name", "friend")
    lang = config["configurable"].get("lang", "en")
    greeting = {"en": "Hello", "es": "Hola", "fr": "Bonjour"}.get(lang, "Hello")
    return {"messages": [AIMessage(f"{greeting}, {name}!")]}

# ... add_node("greet", greet), wire START→greet→END, compile ...
out = graph.invoke(
    {"messages": []},
    config={"configurable": {"user_name": "Ada", "lang": "fr"}},
)
print(out["messages"][-1].content)   # → "Bonjour, Ada!"
```

## 🌍 Real-World Connection

In a production research agent, nodes map one-to-one onto responsibilities. A `plan` node calls a model to draft a search strategy. A `search` node is a `ToolNode` that runs web-search tool calls and appends results. A `reflect` node calls a model to judge whether the gathered evidence is sufficient and writes a boolean to state. A `write` node runs an LCEL chain (prompt → model → parser) to produce the final report. Each is a small, independently testable function; the team writes unit tests that feed a node a synthetic state dict and assert on its returned update — no live LLM in the test suite. Per-run context (the user's id, the chosen model tier, the `thread_id`) rides in `config`, while the evolving research (`messages`, gathered sources, the draft) lives in state. That clean split is what keeps a sprawling agent maintainable. The [research agent project](../12-projects/04-research-agent.md) is built exactly this way.

## ✅ Best Practices
- **One node, one job.** Name nodes after what they do (`classify`, `retrieve`, `draft`). If a node does three things, it's probably three nodes.
- **Treat the incoming state as read-only.** Read what you need; return a *new* partial dict. Never `state["x"].append(...)` in place.
- **Return only the channels you change.** Let reducers handle merging; don't reconstruct the whole state.
- **Prefer `async def` + `await ...ainvoke()` for I/O-bound nodes in servers.** Keep sync for prototypes and CPU-bound work.
- **Use `ToolNode` for tool execution** rather than hand-rolling it — it handles parsing tool calls, running them (even in parallel), and formatting `ToolMessage`s.
- **Put evolving data in state, static per-run context in `config`.** Keep the `thread_id` in `config`.
- **Keep nodes deterministic where possible**, and isolate nondeterminism (model calls) so the rest is easy to test and (later) to make durable.

## ❌ Anti-Patterns
- **Returning the whole state** (or a non-dict) from a node. Return a partial dict (or a `Command`).
- **Mutating the input state in place.** It fights reducers and breaks parallel safety and checkpointing.
- **Blocking I/O inside an `async def` node** (e.g. `requests.get` or a sync `model.invoke`). It stalls the event loop — use the `await`able variant.
- **A "god node"** that calls the model, runs tools, validates, and routes all at once. You lose testability, per-step checkpoints, and the ability to branch between those steps.
- **Smuggling conversation state through `config`** (or static config through state). Keep the split clean.
- **Hidden side effects with no state change** that later nodes silently depend on. If it matters to the flow, put it in state.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `InvalidUpdateError` / "expected dict" | Node returned a bare value or wrong type | Return a `dict` keyed by channel names (or a `Command`) |
| Update to a channel is ignored | Returned key name doesn't match the schema | Match the exact channel name in the returned dict |
| `messages` overwrites instead of appends | Channel lacks the `add_messages` reducer | Annotate: `Annotated[list, add_messages]` ([lesson 05](./05-state-management-and-reducers.md)) |
| Async node "doesn't run async" / event loop stalls | Used `invoke` instead of `ainvoke`, or blocking I/O inside `async def` | Run with `ainvoke`/`astream`; use `await ...ainvoke()` inside the node |
| `KeyError` on `config["configurable"]` | Node declared a `config` param but none was passed | Pass `config={"configurable": {...}}` to `invoke`, or read with `.get(...)` |
| Tool calls aren't executed | No tool-executing node; or model wasn't given tools | Add a `ToolNode(tools)`; ensure the model is `model.bind_tools(tools)` |

## 🛠️ Exercise / Mini-Challenge

1. **Pure node, tested.** Write a node `word_count(state)` for state `{"text": str, "stats": dict}` that returns `{"stats": {"words": <count>, "chars": <count>}}`. Test it by calling the function directly with a dict — no graph.
2. **Sync → async.** Take the one-node chatbot from [lesson 01](./01-state-graphs.md) and convert the node to `async def` using `await model.ainvoke(...)`. Run it with `graph.ainvoke(...)` inside an `asyncio` event loop.
3. **Config-driven behavior.** Write a node that reads `config["configurable"]["max_words"]` and returns a model reply constrained to that many words (put the constraint in the prompt). Invoke the same graph twice with different `max_words` and observe the difference.
4. **Tool node.** Define two `@tool`s (`add`, `subtract`), bind them to a model in an `agent` node, add a `ToolNode([add, subtract])`, and wire `agent → tools`. Ask a question that needs a tool and inspect the resulting `ToolMessage`.

> **Solution sketch for #1:** `def word_count(state): t = state["text"]; return {"stats": {"words": len(t.split()), "chars": len(t)}}`. Assert `word_count({"text": "a b c", "stats": {}})["stats"]["words"] == 3`.

## 🎯 Key Takeaways
- A **node is a function** `state -> partial update`. No base class, no special return type — just a dict of the channels you changed (or a `Command`).
- Nodes **receive the current state** (and optionally `config`/runtime) and **return only what changed**; reducers fold that update into the shared state.
- Nodes can be **sync or async** — prefer `async def` + `await ...ainvoke()` for I/O in production servers; match your run method (`invoke`/`ainvoke`).
- A node can call **models, tools, and chains** — it's ordinary Python. **`ToolNode`** is the prebuilt node that executes tool calls; **`RunnableLambda`/any Runnable** can be a node too.
- Pass **per-run context via `config["configurable"]`** (e.g. `thread_id`, user id), and keep **evolving data in state**.
- Because nodes are pure functions of state, they are **independently testable** — a key reason graphs stay maintainable.

## 🔗 Related Topics
- [State Graphs](./01-state-graphs.md) — the skeleton these nodes plug into.
- [Edges](./03-edges.md) · [Conditional Edges](./04-conditional-edges.md) — how nodes are wired and routed (and the agent loop).
- [State Management & Reducers](./05-state-management-and-reducers.md) — how the dict a node returns actually merges.
- [Tools](../03-tools-and-agents/02-tools.md) · [Tool Calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md) · [ReAct Agents](../03-tools-and-agents/06-react-agents.md) — what `ToolNode` and tool-bound model nodes build on.
- [Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md) — running a chain inside a node.
- [Building Your First Graph](./06-building-your-first-graph.md) — these node types assembled into a real graph.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"What is a LangGraph node?"* → A function (or any Runnable) that takes the current state and returns a partial update — a dict of the channels it changed. Optionally takes a `config`/runtime second argument.
- *"Why return a partial update instead of the full state?"* → So reducers can merge updates per-channel, so parallel nodes don't clobber each other, and so each node stays decoupled and testable.
- *"How do you execute tools in a graph?"* → Add a `ToolNode(tools)` that runs the tool calls in the last message and appends `ToolMessage`s; bind the tools to the model in the agent node so it can request them.
- *"Sync vs async nodes — when do you use which?"* → Async (`async def` + `await ...ainvoke()`, run via `ainvoke`/`astream`) for I/O-bound work in servers handling concurrency; sync for prototypes and CPU-bound work.
- *"State or config — where does the `thread_id` go?"* → In `config["configurable"]`. State holds evolving conversation data; config holds per-run static context like `thread_id`, user id, and feature flags.

**Further reading:** the [LangGraph nodes & graph API docs](https://langchain-ai.github.io/langgraph/concepts/low_level/#nodes), and [`ToolNode`](https://langchain-ai.github.io/langgraph/reference/prebuilt/#toolnode) in the prebuilt reference.
