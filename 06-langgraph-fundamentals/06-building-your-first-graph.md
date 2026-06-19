# Building Your First Graph

> **Level:** 🟡 Intermediate
> **Section:** 06-langgraph-fundamentals · **Prerequisites:** [State Graphs](./01-state-graphs.md), [Nodes](./02-nodes.md), [Edges](./03-edges.md), [Conditional Edges](./04-conditional-edges.md), [State & Reducers](./05-state-management-and-reducers.md)
> **You'll be able to:** assemble everything in this section into one real, runnable graph — a tool-calling chatbot — then stream it, give it memory with a checkpointer, and visualize it.

## 📌 What You'll Learn
- How the four primitives (**state, nodes, edges, reducers**) come together in a single, real application.
- The **canonical agent skeleton**: `agent → (conditional) → tools → agent → … → END`, built line-by-line.
- How to **stream** a graph's progress instead of blocking, with the different `stream_mode` options.
- How to add **memory across turns** with a `MemorySaver` checkpointer and a `thread_id`.
- How to **visualize** a compiled graph with `get_graph().draw_mermaid()` for docs and debugging.
- The same thing, the *fast* way, with `create_react_agent` — and why you built it by hand first.

## 🧠 Intuition First (Why This Capstone)

You have spent five lessons taking the machine apart. This lesson **puts it back together**. Every concept so far — a typed `State`, nodes that return partial updates, the `add_messages` reducer, normal edges, and the all-important *conditional edge that creates a loop* — converges into the single most important graph you will ever build: **a chatbot that can decide, on its own, to call a tool, read the result, and keep going until it has an answer.**

This is *the* agent skeleton. Section [07](../07-langgraph-advanced/README.md) will make it durable and resumable; section [08](../08-multi-agent-systems/README.md) will turn its nodes into *other agents*. But it all starts here, with roughly forty lines of Python. If you understand this file deeply, you understand LangGraph.

> 🧠 **Analogy — a research assistant at a desk.** You ask a question. The assistant (the **agent node**) thinks. If they already know the answer, they tell you and stop. If not, they reach for a reference book (the **tool node**), look something up, put the book back, and *think again* with the new information. They repeat that loop until they're satisfied. The conversation log on the desk — growing with every step — is the **state**. That loop, and that growing log, is the entire program.

## 🏗️ Mental Model — The Finished Graph

Here is the graph we are about to build. Keep it in front of you for the rest of the lesson.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> agent: user message
    agent --> should_continue
    should_continue --> tools: model requested a tool call
    should_continue --> [*]: model gave a final answer (END)
    tools --> agent: ToolMessage(s) appended to state
    note right of should_continue
        Conditional edge.
        Inspect the last message:
        has tool_calls?  → tools
        otherwise        → END
    end note
```
*Notice the cycle `agent → tools → agent`. The only thing deciding whether we loop or stop is the **conditional edge** `should_continue`, which looks at the most recent message. Everything else is plumbing.*

And here is how the **state** evolves on a single turn where one tool call happens:

```mermaid
flowchart TD
    S0["state.messages = [Human: 'weather in Paris?']"] --> A1["agent node:<br/>model.invoke(messages)"]
    A1 --> S1["+ AIMessage(tool_calls=[get_weather('Paris')])"]
    S1 --> R1{should_continue?}
    R1 -->|has tool_calls| T1["tools node:<br/>run get_weather → '18°C, clear'"]
    T1 --> S2["+ ToolMessage('18°C, clear')"]
    S2 --> A2["agent node:<br/>model.invoke(messages) again"]
    A2 --> S3["+ AIMessage('It's 18°C and clear in Paris.')"]
    S3 --> R2{should_continue?}
    R2 -->|no tool_calls| E["END → return state"]

    classDef st fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef nd fill:#fff3cd,stroke:#f57f17,color:#000
    class S0,S1,S2,S3 st
    class A1,A2,T1 nd
```
*Notice: the `messages` list only ever **grows** — that is the `add_messages` reducer at work ([lesson 05](./05-state-management-and-reducers.md)). The agent node runs **twice** on one user turn: once to request the tool, once to read the result and answer.*

---

## ⚙️ How It Works — Build It Line by Line

We will build the graph in six small steps. Paste each block into a scratch file as you go; by the end you have a complete program.

### Step 0 — Setup

```python
# pip install -U langgraph langchain-anthropic python-dotenv
from dotenv import load_dotenv
load_dotenv()  # reads ANTHROPIC_API_KEY from a .env file — never hard-code keys

from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
```

### Step 1 — Define the State

The state is just the conversation. We use the **`add_messages` reducer** so that each node's returned messages are *appended* to the running list instead of overwriting it. (Review [reducers](./05-state-management-and-reducers.md) if this is fuzzy.)

```python
class ChatState(TypedDict):
    # `add_messages` = the reducer. Without it, each node would REPLACE the
    # whole conversation. With it, returned messages are appended (and updated
    # by id, so streamed partial messages merge cleanly).
    messages: Annotated[list, add_messages]
```

> 💡 This single-field state is so common that LangGraph ships it prebuilt as `from langgraph.graph import MessagesState`. We spell it out here so you see exactly what it is — `MessagesState` is literally `class MessagesState(TypedDict): messages: Annotated[list, add_messages]`.

### Step 2 — Define a Tool and Bind It to the Model

A tool is any Python function decorated with `@tool`. The model doesn't *run* the tool — it emits a structured request to call it ([tool calling, section 03](../03-tools-and-agents/01-tool-calling-and-function-calling.md)). We `bind_tools` so the model knows the tool exists.

```python
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    # A real implementation would call a weather API. We fake it deterministically
    # so the example runs offline and is reproducible.
    fake = {"paris": "18°C, clear", "london": "12°C, rain", "tokyo": "24°C, humid"}
    return fake.get(city.strip().lower(), f"No data for {city}.")

tools = [get_weather]

# Pick any model available in YOUR account. temperature=0 for deterministic routing.
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
model_with_tools = model.bind_tools(tools)  # the model can now REQUEST get_weather
```

### Step 3 — Write the Nodes

Two nodes. The **agent** node calls the model. The **tools** node runs whatever tools the model asked for — and LangGraph gives us that one prebuilt as `ToolNode`, so we don't have to hand-roll the dispatch loop.

```python
SYSTEM = SystemMessage(content="You are a concise, helpful assistant. Use tools when needed.")

def agent(state: ChatState) -> dict:
    """The 'brain': call the model on the full conversation, return its reply.
    Returns a PARTIAL update — just the new message. add_messages appends it."""
    response = model_with_tools.invoke([SYSTEM] + state["messages"])
    return {"messages": [response]}

# ToolNode reads the last AIMessage, executes every tool_call it contains,
# and returns the results as ToolMessage(s). Equivalent to ~15 lines you'd
# otherwise write by hand (lookup tool by name, call it, wrap errors).
tool_node = ToolNode(tools)
```

> 🧠 Notice the **node contract** from [lesson 02](./02-nodes.md): each node receives the *whole* state but returns only a *partial* update (`{"messages": [...]}`). It never mutates `state` in place.

### Step 4 — Write the Router (the Conditional Edge)

This is the heart of the agent. After the agent node runs, we inspect the last message: **did the model ask to call a tool?** If yes, go to `tools`. If no, we're done — go to `END`.

```python
def should_continue(state: ChatState) -> str:
    """Routing function for a conditional edge. Returns the NAME of the next node
    (or END). It reads state but must NOT modify it."""
    last = state["messages"][-1]
    # If the model emitted tool calls, run them; otherwise the answer is final.
    if getattr(last, "tool_calls", None):
        return "tools"
    return END
```

### Step 5 — Wire and Compile the Graph

Now we assemble the blueprint with `add_node` / `add_edge` / `add_conditional_edges`, then `compile()` it into a runnable. (Review [edges](./03-edges.md) and [conditional edges](./04-conditional-edges.md).)

```python
builder = StateGraph(ChatState)

builder.add_node("agent", agent)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")          # entry point: first run the agent

builder.add_conditional_edges(            # after agent, branch on should_continue
    "agent",
    should_continue,
    {"tools": "tools", END: END},         # mapping: router output → destination node
)

builder.add_edge("tools", "agent")        # after tools, ALWAYS loop back to agent

graph = builder.compile()                 # validate + produce a Runnable
```

> 🐛 The `add_edge("tools", "agent")` is what closes the loop. Forget it and the graph stops after one tool call (or errors with a dead-end). Forget the conditional exit to `END` and you risk an infinite loop. The two together create a **bounded** cycle.

### Step 6 — Run It

```python
result = graph.invoke({"messages": [HumanMessage(content="What's the weather in Paris?")]})

# `result` is the final state. Print the conversation transcript:
for m in result["messages"]:
    m.pretty_print()
```

Expected (abridged) output — note the agent ran twice and a tool ran in between:

```
================================ Human Message ================================
What's the weather in Paris?
================================== Ai Message ==================================
[tool call] get_weather(city='Paris')
================================= Tool Message ================================
18°C, clear
================================== Ai Message ==================================
It's currently 18°C and clear in Paris.
```

You just built and ran an agent. Forty lines. Everything below makes it *production-shaped*.

---

## 💻 Making It Real — Streaming, Memory, Visualization

### Streaming progress

`invoke` blocks until the whole graph finishes — fine for a script, bad for a chat UI where the user stares at a spinner. `stream` yields events as they happen. The most useful modes:

```mermaid
flowchart LR
    INV["graph.invoke()"] -->|"one result,<br/>blocks"| R1["final state"]
    STV["graph.stream(..., stream_mode='values')"] -->|"full state<br/>after each step"| R2["state, state, state…"]
    STU["graph.stream(..., stream_mode='updates')"] -->|"just the delta<br/>each node returns"| R3["{agent:…}, {tools:…}…"]
    STM["graph.stream(..., stream_mode='messages')"] -->|"LLM tokens<br/>as they generate"| R4["tok, tok, tok…"]
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class STV,STU,STM a
```
*Notice: `values` = the whole state each tick (good for debugging), `updates` = only what each node changed (good for logs), `messages` = token-level streaming (good for a typing UI).*

```python
# Stream the per-node updates — see the agent think, the tool run, the agent answer.
for chunk in graph.stream(
    {"messages": [HumanMessage(content="What's the weather in Tokyo?")]},
    stream_mode="updates",
):
    for node_name, update in chunk.items():
        print(f"--- {node_name} ---")
        update["messages"][-1].pretty_print()
```

```python
# Token-level streaming for a chat UI (mode="messages" yields (message_chunk, metadata)).
async def chat_stream(text: str):
    async for token, meta in graph.astream(
        {"messages": [HumanMessage(content=text)]},
        stream_mode="messages",
    ):
        if token.content:
            print(token.content, end="", flush=True)
```

> 💡 You can pass a **list** of modes: `stream_mode=["updates", "messages"]` to get both event streams interleaved.

### Memory across turns (checkpointer)

Right now every `invoke` starts fresh — the bot has amnesia. A **checkpointer** snapshots the state after every superstep and keys it by a `thread_id`, so the next call on the same thread resumes with full history. This is the on-ramp to [persistence](../07-langgraph-advanced/02-persistence.md) and [durable execution](../07-langgraph-advanced/10-durable-execution.md).

```python
memory = MemorySaver()                       # in-memory; swap for SqliteSaver/Postgres in prod
graph = builder.compile(checkpointer=memory) # recompile WITH the checkpointer

config = {"configurable": {"thread_id": "user-42"}}  # identifies the conversation

# Turn 1
graph.invoke({"messages": [HumanMessage(content="My name is Dana.")]}, config)
# Turn 2 — same thread_id, so the bot remembers "Dana" without us resending it
out = graph.invoke({"messages": [HumanMessage(content="What's my name?")]}, config)
print(out["messages"][-1].content)   # → "Your name is Dana."
```

```mermaid
sequenceDiagram
    participant U as User
    participant G as Compiled Graph
    participant C as Checkpointer (thread_id=user-42)
    U->>G: "My name is Dana." (turn 1)
    G->>C: save state [Human, AI]
    U->>G: "What's my name?" (turn 2)
    C->>G: load state [Human, AI]
    G->>G: agent sees full history → "Your name is Dana."
    G->>C: save state (now 4 messages)
```
*Notice: we only ever send the **new** message each turn. The checkpointer rehydrates the rest. Different `thread_id` = a different, isolated conversation.*

> 🐛 A checkpointer only takes effect if you pass `config={"configurable": {"thread_id": ...}}` on **every** call. Compile with a checkpointer but forget the `thread_id`, and you'll get a runtime error.

### Visualize the graph

A compiled graph can draw itself — invaluable for docs, PRs, and debugging a graph you didn't write.

```python
# As Mermaid text (paste into any Markdown file — like this handbook):
print(graph.get_graph().draw_mermaid())

# As a PNG (needs graphviz or the mermaid.ink API):
# graph.get_graph().draw_mermaid_png(output_file_path="agent.png")
```

The generated Mermaid for our graph looks like this:

```mermaid
flowchart TD
    START([__start__]) --> agent
    agent -.->|tool_calls| tools
    agent -.->|none| END([__end__])
    tools --> agent
    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    class agent,tools node
```
*Notice: dotted lines are the **conditional** edge; the solid `tools → agent` line is the unconditional loop-back. This is the same shape as our mental-model diagram — proof the wiring matches the intent.*

---

## 🌍 Real-World Connection

This exact skeleton — *call model, maybe call tools, loop, stop when done* — is the **ReAct agent** ([section 03](../03-tools-and-agents/06-react-agents.md)) and the foundation of nearly every production agent: a customer-support bot that looks up orders, a coding agent that runs tests, a research agent that searches the web. Production teams take this graph and add: a **counter guard** to cap loop iterations ([lesson 04](./04-conditional-edges.md)), a **checkpointer backed by Postgres** for durability, **human-in-the-loop** approval before risky tools ([HITL](../05-reasoning-patterns/05-human-in-the-loop.md)), and **LangSmith tracing** for observability ([section 10](../10-observability-and-evaluation/03-tracing.md)). None of that changes the core loop you just built.

### The shortcut you've earned: `create_react_agent`

Now that you've built it by hand, here's the one-liner that does the same thing — and you understand *exactly* what it expands to:

```python
from langgraph.prebuilt import create_react_agent

graph = create_react_agent(model, tools, checkpointer=MemorySaver())
out = graph.invoke(
    {"messages": [HumanMessage(content="Weather in London?")]},
    config={"configurable": {"thread_id": "1"}},
)
```

Use the prebuilt for standard agents; build by hand when you need custom nodes, extra state fields, or non-standard routing. **Knowing the manual version is what lets you customize the prebuilt one.**

---

## ✅ Best Practices
- ✅ **Start from `MessagesState`** (or the explicit `Annotated[list, add_messages]`) for any chat/agent graph — don't reinvent message accumulation.
- ✅ **Keep nodes small and single-purpose** (`agent`, `tools`); put routing logic in the conditional-edge function, not inside nodes.
- ✅ **Add a loop guard** for any cyclic graph (a turn counter in state, or compile with `.invoke(..., {"recursion_limit": N})`).
- ✅ **Use `ToolNode`** instead of hand-writing tool dispatch — it handles lookup, multiple calls, and error wrapping.
- ✅ **Stream in user-facing apps**, and pass a `thread_id` from day one even before you need persistence — it's free to add later.
- ✅ **Visualize early.** `draw_mermaid()` catches wiring mistakes faster than reading code.

## ❌ Anti-Patterns
- ❌ **Mutating state in place** inside a node (`state["messages"].append(...)`) instead of returning a partial update — breaks reducers and parallelism.
- ❌ **Putting branching `if/else` inside a node** to decide the next step — that's the edge's job; it hides control flow from the graph (and from `draw_mermaid`).
- ❌ **Compiling with a checkpointer but never passing `thread_id`** — you get errors or silent amnesia.
- ❌ **Hand-rolling the tool-execution loop** when `ToolNode` exists.
- ❌ **Forgetting the `tools → agent` edge**, so the agent never sees tool results.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `GraphRecursionError` | Agent loops forever (model keeps requesting tools, or no exit to `END`) | Ensure `should_continue` can return `END`; raise/lower `recursion_limit`; add a turn-counter guard |
| Bot has no memory between calls | No checkpointer, or missing `thread_id` | Compile with a checkpointer **and** pass `config={"configurable": {"thread_id": ...}}` every call |
| Tool results never reach the model | Missing `add_edge("tools", "agent")` | Wire the loop-back edge so the agent re-runs on tool output |
| `messages` gets overwritten, history lost | State field not `Annotated[list, add_messages]` | Use the `add_messages` reducer (or `MessagesState`) |
| `stream` prints nothing | Wrong `stream_mode`, or content is in tool calls not text | Try `stream_mode="updates"` to inspect every node's output |
| Model never calls the tool | Forgot `model.bind_tools(tools)`, or tool docstring is unclear | Bind tools; write a clear one-line docstring the model can reason about |
| `KeyError` on a state field | Node returned a key not in the schema | Return only keys declared in your `TypedDict` |

## 🛠️ Exercise / Mini-Challenge

1. **Add a second tool** `get_time(timezone: str)` and ask a question that needs *both* tools (e.g., "What's the weather and current time in Tokyo?"). Confirm the agent loops twice and `ToolNode` handles both calls. *(Hint: `ToolNode` runs every tool in a single `AIMessage` — you don't change the graph at all, just `tools = [get_weather, get_time]`.)*
2. **Add a loop guard.** Add `steps: int` to the state and increment it in `agent`. In `should_continue`, route to `END` if `steps >= 5` even when tool calls are present. Verify it caps runaway loops. *(See the counter pattern in [lesson 04](./04-conditional-edges.md).)*
3. **Swap the checkpointer.** Replace `MemorySaver` with `SqliteSaver` so memory survives a process restart. Run two turns, restart your script, run a third turn on the same `thread_id`, and confirm the bot still remembers. *(Hint: `from langgraph.checkpoint.sqlite import SqliteSaver`.)*
4. **Print the auto-generated diagram** with `graph.get_graph().draw_mermaid()` and compare it to the mental-model diagram at the top. Do they match?

## 🎯 Key Takeaways
- The **canonical agent graph** is `START → agent → (conditional) → tools → agent → … → END` — a bounded loop created by one conditional edge plus one loop-back edge.
- **State = `MessagesState`** (an `add_messages`-reduced list); **nodes** return partial updates; the **router** reads the last message's `tool_calls` to decide loop-vs-stop.
- **`ToolNode`** runs tool calls for you; **`create_react_agent`** builds this whole graph in one line — but now you know what it expands to.
- **Streaming** (`stream_mode` = `values`/`updates`/`messages`) makes graphs feel responsive; a **checkpointer + `thread_id`** gives them memory across turns.
- `get_graph().draw_mermaid()` lets a compiled graph **draw itself** — use it to verify and document.

## 🔗 Related Topics
- ⬅️ Built on every prior lesson: [State Graphs](./01-state-graphs.md) · [Nodes](./02-nodes.md) · [Edges](./03-edges.md) · [Conditional Edges](./04-conditional-edges.md) · [State & Reducers](./05-state-management-and-reducers.md).
- ➡️ Make it durable & resumable: [Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [Persistence](../07-langgraph-advanced/02-persistence.md) · [Durable Execution](../07-langgraph-advanced/10-durable-execution.md).
- 🔁 The behaviors this loop enables: [ReAct Agents](../03-tools-and-agents/06-react-agents.md) · [Reflection Loops](../07-langgraph-advanced/07-reflection-loops.md) · [Human Approval](../07-langgraph-advanced/09-human-approval-flows.md).
- 🤝 Scale it up: [Multi-Agent Systems](../08-multi-agent-systems/README.md) — nodes become whole agents.

## 📚 Interview Notes / Further Reading
- **Q: Walk me through the simplest agent graph.** *A: A `MessagesState`; an `agent` node that calls a tool-bound model; a `ToolNode`; `START → agent`; a conditional edge that routes to `tools` if the last message has `tool_calls`, else `END`; and a `tools → agent` edge to close the loop.*
- **Q: How does the agent remember past turns?** *A: Compile with a checkpointer and call with a `thread_id`; the checkpointer snapshots state after each superstep and rehydrates it on the next call to that thread.*
- **Q: `invoke` vs `stream`?** *A: `invoke` returns the final state and blocks; `stream` yields intermediate events — `values` (full state per step), `updates` (per-node deltas), or `messages` (token-level) — for responsive UIs and observability.*
- **Q: What stops an agent looping forever?** *A: The conditional edge must be able to return `END`; additionally cap with `recursion_limit` and/or an in-state step counter.*
- Docs: [LangGraph quickstart & agent tutorials](https://langchain-ai.github.io/langgraph/) · [`create_react_agent`](https://langchain-ai.github.io/langgraph/reference/prebuilt/) · [streaming](https://langchain-ai.github.io/langgraph/how-tos/#streaming) · [persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/).
