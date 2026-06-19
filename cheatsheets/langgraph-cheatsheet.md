# 🕸️ LangGraph Cheatsheet

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** cheatsheets · **Prerequisites:** [06-langgraph-fundamentals](../06-langgraph-fundamentals/)
> **You'll be able to:** recall `StateGraph`, nodes/edges, reducers, `Command`, checkpointers, `interrupt`, streaming, and `create_react_agent` at a glance.

Quick reference for **LangGraph** (current API). Mental model: a graph is a **state machine**. Nodes are functions `state -> partial_state`; edges decide *who runs next*; reducers decide *how updates merge*.

---

## 🧱 Minimal Graph

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]   # reducer appends instead of overwriting

def chatbot(state: State):
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

graph.invoke({"messages": [("user", "Hi!")]})
```

```mermaid
stateDiagram-v2
    [*] --> chatbot
    chatbot --> [*]
```
*Notice: `START`/`END` are sentinels; `compile()` turns the builder into a runnable graph.*

---

## 📐 State & Reducers

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]   # append + dedupe by id
    count: Annotated[int, operator.add]       # sum concurrent writes
    plan: list[str]                           # NO reducer → last write wins (overwrite)
```

| Reducer | Behaviour | Use for |
|---|---|---|
| *(none)* | overwrite (last write wins) | scalars set by one node |
| `add_messages` | append messages, dedupe/update by id | chat history |
| `operator.add` | concatenate lists / sum numbers | accumulators, counters |
| custom `def r(old, new)` | your merge logic | sets, max, dict-merge |

> 🐛 **Concurrent writes to a key without a reducer → `InvalidUpdateError`.** If two parallel branches write the same key, that key needs a reducer. See [05-state-management-and-reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md).

---

## 🔀 Edges

```python
builder.add_edge("a", "b")                    # unconditional: a → b
builder.add_edge(START, "a")                  # entry point
builder.add_edge(["a", "b"], "c")             # fan-in: c waits for a AND b

# Conditional edge: router returns the name(s) of the next node(s)
def route(state: State) -> str:
    return "tools" if state["messages"][-1].tool_calls else END

builder.add_conditional_edges("chatbot", route, {"tools": "tools", END: END})
```

| Edge type | API | Notes |
|---|---|---|
| Normal | `add_edge(src, dst)` | always traverse |
| Entry | `add_edge(START, node)` or `set_entry_point` | where execution begins |
| Conditional | `add_conditional_edges(src, fn, path_map)` | `fn` returns next node name(s) |
| Fan-out | return a list from the router | run multiple nodes (in parallel superstep) |

See [03-edges](../06-langgraph-fundamentals/03-edges.md) and [04-conditional-edges](../06-langgraph-fundamentals/04-conditional-edges.md).

---

## 🎯 `Command` — update state *and* route in one node

```python
from langgraph.types import Command
from typing import Literal

def node(state: State) -> Command[Literal["b", "c"]]:
    return Command(
        update={"count": 1},      # merged via reducers
        goto="b",                 # next node (or a list, or END)
    )
```
`Command` replaces a node return + conditional edge when the routing decision lives *inside* the node. It's the basis of **multi-agent handoffs** (`Command(goto="other_agent")`). See [agents-cheatsheet](./agents-cheatsheet.md).

---

## 💾 Checkpointers (memory / persistence)

```python
from langgraph.checkpoint.memory import MemorySaver

graph = builder.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "user-42"}}
graph.invoke({"messages": [("user", "I'm Sam")]}, config)
graph.invoke({"messages": [("user", "What's my name?")]}, config)  # remembers Sam
```

| Checkpointer | Import | Use |
|---|---|---|
| `MemorySaver` | `langgraph.checkpoint.memory` | dev / tests (in-process) |
| `SqliteSaver` | `langgraph.checkpoint.sqlite` | local persistence |
| `PostgresSaver` | `langgraph.checkpoint.postgres` | production |

> 🐛 **No checkpointer = no memory across `invoke` calls**, and `interrupt`/resume won't work. A `thread_id` in `config` selects the conversation. See [01-checkpointing](../07-langgraph-advanced/01-checkpointing.md).

---

## 🔍 Inspecting & Editing State

```python
state = graph.get_state(config)              # current StateSnapshot
state.values                                  # the state dict
state.next                                    # tuple of nodes about to run

for snap in graph.get_state_history(config):  # newest → oldest (time travel)
    print(snap.config["configurable"]["checkpoint_id"], snap.next)

# Manually patch state (e.g. after human edit), then resume:
graph.update_state(config, {"plan": ["new step"]})
graph.invoke(None, config)                    # None input = continue from checkpoint
```
Essential for debugging — see [debugging-guide](../troubleshooting/debugging-guide.md).

---

## ⏸️ Human-in-the-Loop: `interrupt`

```python
from langgraph.types import interrupt, Command

def approval(state: State):
    decision = interrupt({"question": "Approve this action?", "payload": state["plan"]})
    return {"approved": decision == "yes"}

# Run until the interrupt:
graph.invoke({...}, config)            # pauses; graph.get_state(config).next shows it's waiting
# Resume with the human's answer:
graph.invoke(Command(resume="yes"), config)
```
Requires a **checkpointer**. `interrupt(payload)` surfaces `payload` to the caller and pauses; `Command(resume=value)` injects the human's response back. See [09-human-approval-flows](../07-langgraph-advanced/09-human-approval-flows.md).

> Older API: `interrupt_before=["node"]` / `interrupt_after=[...]` passed to `compile()` still works for static breakpoints.

---

## 📡 Streaming

```python
config = {"configurable": {"thread_id": "1"}}

# stream_mode options:
for chunk in graph.stream({"messages": [("user", "hi")]}, config, stream_mode="updates"):
    print(chunk)   # {node_name: state_delta} after each node
```

| `stream_mode` | Yields |
|---|---|
| `"values"` | full state after each step |
| `"updates"` | only the delta each node produced |
| `"messages"` | LLM tokens as they stream (great for chat UIs) |
| `"custom"` | data emitted via `get_stream_writer()` |
| `"debug"` | verbose checkpoint/task events |

```python
# Token streaming for chat:
for msg, meta in graph.stream(inp, config, stream_mode="messages"):
    print(msg.content, end="", flush=True)

# Multiple modes at once:
graph.stream(inp, config, stream_mode=["updates", "messages"])
```
Async: `async for chunk in graph.astream(...)`. See [04-workflow-orchestration](../07-langgraph-advanced/04-workflow-orchestration.md).

---

## 🤖 Prebuilt: `create_react_agent`

```python
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"It's sunny in {city}."

agent = create_react_agent(
    model,                              # or "anthropic:claude-sonnet-4-6"
    tools=[get_weather],
    prompt="You are a helpful assistant.",   # optional system prompt
    checkpointer=MemorySaver(),              # optional memory
)

agent.invoke({"messages": [("user", "weather in Paris?")]})
```
A batteries-included tool-calling loop (model ↔ `ToolNode`). For the manual loop and multi-agent patterns see [agents-cheatsheet](./agents-cheatsheet.md) and [06-react-agents](../03-tools-and-agents/06-react-agents.md).

---

## 🧰 `ToolNode` (manual loop)

```python
from langgraph.prebuilt import ToolNode, tools_condition

builder.add_node("tools", ToolNode([get_weather]))
builder.add_node("model", lambda s: {"messages": [model_with_tools.invoke(s["messages"])]})
builder.add_conditional_edges("model", tools_condition)   # → "tools" or END
builder.add_edge("tools", "model")                        # loop back
```
`tools_condition` is a prebuilt router: routes to `"tools"` if the last AI message has tool calls, else `END`.

---

## 🖼️ Visualization

```python
graph.get_graph().draw_mermaid_png()        # bytes (PNG) — needs graphviz/online renderer
print(graph.get_graph().draw_mermaid())     # Mermaid text (paste into docs)
graph.get_graph().draw_ascii()              # ASCII art in terminal
```

---

## ⚙️ Compile Options & Recursion Limit

```python
graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],     # static breakpoints
)

# Guard against infinite loops:
graph.invoke(inp, {"recursion_limit": 50, "configurable": {"thread_id": "1"}})
```

> 🐛 **`GraphRecursionError`** = you hit `recursion_limit` (default 25) — usually a loop with no exit edge, not a too-small limit. Fix the routing first. See [error-reference](../troubleshooting/error-reference.md).

---

## 🗺️ The ReAct Agent as a State Machine

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: has tool_calls
    agent --> [*]: no tool_calls
    tools --> agent: append ToolMessages
```
*Notice: the loop continues until the model stops requesting tools; the checkpointer persists `messages` between turns.*

---

## 🐛 Common Pitfalls (quick)

| Symptom | Cause | Fix |
|---|---|---|
| No memory between calls | no checkpointer / no `thread_id` | compile with checkpointer, pass `thread_id` |
| `InvalidUpdateError` | concurrent write to key w/o reducer | add a reducer (e.g. `operator.add`) |
| `GraphRecursionError` | loop without exit | fix conditional edge to reach `END` |
| `interrupt` never pauses | no checkpointer | add a checkpointer |
| Tokens not streaming | wrong `stream_mode` | use `stream_mode="messages"` |
| Resume restarts node | passed input instead of `None`/`Command` | resume with `None` or `Command(resume=...)` |

Full tables → [common-pitfalls](../troubleshooting/common-pitfalls.md) · [error-reference](../troubleshooting/error-reference.md).

---

## 🎯 Key Takeaways
- A graph = state machine: **nodes mutate state, edges route, reducers merge.**
- **Reducers** prevent overwrite/concurrency bugs; `add_messages` for chat.
- **Checkpointer + `thread_id`** unlock memory, HITL, and time travel.
- `Command(update=..., goto=...)` fuses state update and routing — the handoff primitive.
- `create_react_agent` for the common loop; `StateGraph` when you need control.

## 🔗 Related Topics
- [agents-cheatsheet](./agents-cheatsheet.md) · [lcel-cheatsheet](./lcel-cheatsheet.md)
- [06-langgraph-fundamentals](../06-langgraph-fundamentals/) · [07-langgraph-advanced](../07-langgraph-advanced/) · [08-multi-agent-systems](../08-multi-agent-systems/)
