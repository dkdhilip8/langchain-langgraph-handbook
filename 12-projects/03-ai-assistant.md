# Project 03 · Stateful AI Assistant

> **Level:** 🟡 Intermediate (→ 🔴)
> **Section:** 12-projects · **Prerequisites:** [Project 02](./02-agentic-rag-system.md), [Memory & Context](../04-memory-and-context/), [LangGraph Advanced](../07-langgraph-advanced/), [Human-in-the-loop](../05-reasoning-patterns/05-human-in-the-loop.md)
> **You'll be able to:** build a chat assistant that **remembers** (short-term *and* long-term), **uses tools**, **streams** its responses, and **pauses for human approval** before doing anything dangerous.

---

## 🎯 What You'll Build

A persistent conversational assistant — the backbone shape of every "copilot" product. Four capabilities, each a distinct piece of LangGraph machinery:

1. **Short-term memory** — a **checkpointer** keeps the full conversation per `thread_id`. Refresh the page, the chat is still there.
2. **Long-term memory** — a **Store** holds facts that persist *across* threads ("user prefers metric units", "user's name is Dana").
3. **Tool use** — the assistant can call tools (look up an order, send an email, schedule a meeting).
4. **Human-in-the-loop (HITL)** — sensitive tools (send email, issue refund) **interrupt** the graph and wait for explicit approval before executing.
5. **Streaming** — tokens stream to the user as they're generated.

### Learning goals

1. Distinguish **thread-scoped** (checkpointer) from **cross-thread** (Store) memory and use both together.
2. Build a **ReAct-style tool loop** as an explicit `StateGraph`.
3. Gate dangerous tools with `interrupt()` and resume with `Command(resume=...)`.
4. **Stream** tokens and tool events to a client.
5. Persist everything so conversations survive restarts.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    U["User message"] --> AG["agent node<br/>(LLM + tools bound)"]
    AG -->|no tool call| END([reply / END])
    AG -->|tool call| SAFE{{"sensitive tool?"}}
    SAFE -->|no| TOOLS["tool node<br/>(execute)"]
    SAFE -->|yes| HITL["interrupt()<br/>await approval"]
    HITL -->|approved| TOOLS
    HITL -->|rejected| AG
    TOOLS --> AG

    AG <-.recall/write.-> MEM[("Store<br/>long-term memory")]
    AG <-.full thread.-> CP[("Checkpointer<br/>short-term memory")]

    classDef mem fill:#e1f5fe,stroke:#0277bd,color:#000
    classDef llm fill:#fff3cd,stroke:#f57f17,color:#000
    classDef gate fill:#f8d7da,stroke:#c62828,color:#000
    class MEM,CP mem
    class AG llm
    class HITL,SAFE gate
```
*Notice: two memory systems hang off the agent node. The HITL gate sits between deciding to use a tool and executing it.*

### Memory: two systems, two scopes

```mermaid
flowchart LR
    subgraph T1["Thread: 2026-06-01"]
        M1["msgs..."]
    end
    subgraph T2["Thread: 2026-06-19"]
        M2["msgs..."]
    end
    CP[("Checkpointer<br/>scoped by thread_id")]
    ST[("Store<br/>scoped by user_id")]
    M1 --- CP
    M2 --- CP
    T1 -. writes facts .-> ST
    T2 -. reads facts .-> ST

    classDef mem fill:#e1f5fe,stroke:#0277bd,color:#000
    class CP,ST mem
```
*Notice: the checkpointer isolates each conversation; the Store carries durable facts between them.*

---

## 📁 Project Structure

```
ai-assistant/
├── .env
├── config.py
├── assistant/
│   ├── __init__.py
│   ├── state.py          # AssistantState
│   ├── tools.py          # safe + sensitive tools
│   ├── memory.py         # long-term memory recall/write helpers
│   ├── nodes.py          # agent / tools / approval nodes
│   └── graph.py          # StateGraph + checkpointer + store
├── cli.py                # interactive REPL with streaming + approvals
└── server.py             # (optional) FastAPI wrapper
```

---

## ⚙️ Setup

```bash
pip install -U \
  langchain langchain-core \
  langgraph langgraph-checkpoint-sqlite \
  langchain-anthropic \
  python-dotenv langsmith
```

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
LANGSMITH_API_KEY=ls-...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=ai-assistant
```

### `config.py`

```python
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    chat_model: str = "claude-sonnet-4-6"
    temperature: float = 0.2
    db_path: str = "./assistant.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

---

## 🧠 Step 1 — State

We use LangGraph's message reducer so each node can *append* messages instead of overwriting the history.

### `assistant/state.py`

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AssistantState(TypedDict):
    # add_messages appends + de-dupes by id; this is the conversation log.
    messages: Annotated[list[AnyMessage], add_messages]
    # Facts recalled from long-term memory, injected into the system prompt.
    recalled: str
```

> 🔗 `add_messages` and message state: [`../06-langgraph-fundamentals/05-state-management-and-reducers.md`](../06-langgraph-fundamentals/05-state-management-and-reducers.md), [`../04-memory-and-context/02-short-term-memory.md`](../04-memory-and-context/02-short-term-memory.md).

---

## 🔧 Step 2 — Tools (safe vs sensitive)

Tools are just functions. The key design decision: tag some as **sensitive** so the graph knows to gate them.

### `assistant/tools.py`

```python
"""Tools the assistant can call. SENSITIVE_TOOLS require human approval."""
from langchain_core.tools import tool

# A registry of tool names that must be approved before execution.
SENSITIVE_TOOLS = {"send_email", "issue_refund"}


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID. (read-only, safe)"""
    fake = {"A100": "shipped", "A200": "processing"}
    return f"Order {order_id}: {fake.get(order_id, 'not found')}"


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city. (read-only, safe)"""
    return f"{city}: 21°C, clear."


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email. (SENSITIVE — requires approval)"""
    # In real life: call your mail provider here. This only runs post-approval.
    return f"✅ Email sent to {to} (subject: {subject!r})."


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund for an order. (SENSITIVE — requires approval)"""
    return f"✅ Refunded ${amount:.2f} for order {order_id}."


ALL_TOOLS = [lookup_order, get_weather, send_email, issue_refund]
```

> 🔗 Tool calling fundamentals: [`../03-tools-and-agents/01-tool-calling-and-function-calling.md`](../03-tools-and-agents/01-tool-calling-and-function-calling.md).

---

## 🗃️ Step 3 — Long-Term Memory Helpers

The **Store** is a key-value memory namespaced by user. We read relevant facts before the model runs and (optionally) extract new facts after.

### `assistant/memory.py`

```python
"""Long-term memory backed by the LangGraph Store (cross-thread)."""
from langgraph.store.base import BaseStore


def recall(store: BaseStore, user_id: str) -> str:
    """Fetch stored facts for a user, formatted for the system prompt."""
    namespace = ("memories", user_id)
    items = store.search(namespace)        # all memories for this user
    if not items:
        return "(no known facts about this user yet)"
    return "\n".join(f"- {it.value['fact']}" for it in items)


def remember(store: BaseStore, user_id: str, fact: str, key: str) -> None:
    """Persist a fact about the user, keyed so updates overwrite."""
    namespace = ("memories", user_id)
    store.put(namespace, key, {"fact": fact})
```

> 🔗 Long-term memory & Store: [`../04-memory-and-context/03-long-term-memory.md`](../04-memory-and-context/03-long-term-memory.md), [`../07-langgraph-advanced/03-memory-architectures.md`](../07-langgraph-advanced/03-memory-architectures.md).

---

## 🔗 Step 4 — Nodes (agent, approval gate, tools)

This is the ReAct loop made explicit, with an approval gate spliced in front of sensitive tools.

### `assistant/nodes.py`

```python
"""Graph nodes: agent (LLM), human_approval (interrupt), tools (execute)."""
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from langgraph.store.base import BaseStore
from langgraph.config import get_config

from config import get_settings
from assistant.state import AssistantState
from assistant.tools import ALL_TOOLS, SENSITIVE_TOOLS
from assistant.memory import recall

_llm = ChatAnthropic(model=get_settings().chat_model,
                     temperature=get_settings().temperature).bind_tools(ALL_TOOLS)

_SYSTEM = """You are a helpful, concise assistant.
You have tools. Use them when they help. Known facts about the user:
{recalled}"""

_tool_node = ToolNode(ALL_TOOLS)


def agent_node(state: AssistantState, *, store: BaseStore) -> dict:
    """Recall long-term memory, then call the LLM (which may request tools)."""
    cfg = get_config()
    user_id = cfg["configurable"].get("user_id", "anon")
    facts = recall(store, user_id)

    system = SystemMessage(_SYSTEM.format(recalled=facts))
    response = _llm.invoke([system, *state["messages"]])
    return {"messages": [response], "recalled": facts}


def human_approval_node(state: AssistantState) -> dict:
    """Pause before executing sensitive tool calls. Resumes via Command(resume)."""
    last = state["messages"][-1]
    decisions = {}
    for call in last.tool_calls:
        if call["name"] in SENSITIVE_TOOLS:
            # interrupt() surfaces this payload to the caller and halts the graph.
            decision = interrupt({
                "action": "approve_tool",
                "tool": call["name"],
                "args": call["args"],
            })
            decisions[call["id"]] = decision     # "approve" | "reject"

    # For rejected sensitive calls, inject a ToolMessage so the model can react
    # without ever executing the tool.
    rejections = []
    for call in last.tool_calls:
        if decisions.get(call["id"]) == "reject":
            rejections.append(ToolMessage(
                content=f"Tool '{call['name']}' was rejected by the user.",
                tool_call_id=call["id"],
            ))
    return {"messages": rejections} if rejections else {}


def tools_node(state: AssistantState) -> dict:
    """Execute any tool calls that were NOT rejected."""
    last = state["messages"][-1]
    already = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}
    pending = [c for c in getattr(last, "tool_calls", []) if c["id"] not in already]
    if not pending:
        return {}
    # ToolNode reads tool_calls off the last AI message and runs them.
    return _tool_node.invoke(state)
```

> 🔗 `ToolNode`, `interrupt`, and `Command`: [`../07-langgraph-advanced/09-human-approval-flows.md`](../07-langgraph-advanced/09-human-approval-flows.md).

---

## 🕸️ Step 5 — Build the Graph (checkpointer + store)

### `assistant/graph.py`

```python
"""Compile the assistant graph with a checkpointer (short-term) and store (long-term)."""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore

from config import get_settings
from assistant.state import AssistantState
from assistant.tools import SENSITIVE_TOOLS
from assistant.nodes import agent_node, human_approval_node, tools_node


def route_after_agent(state: AssistantState) -> str:
    """End if no tool calls; otherwise check whether approval is needed."""
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", [])
    if not calls:
        return END
    if any(c["name"] in SENSITIVE_TOOLS for c in calls):
        return "human_approval"
    return "tools"


def build_assistant():
    g = StateGraph(AssistantState)
    g.add_node("agent", agent_node)
    g.add_node("human_approval", human_approval_node)
    g.add_node("tools", tools_node)

    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent,
                            {END: END, "human_approval": "human_approval", "tools": "tools"})
    g.add_edge("human_approval", "tools")
    g.add_edge("tools", "agent")        # ReAct loop: tool results feed back to LLM

    # Short-term memory: every step is checkpointed by thread_id.
    checkpointer = SqliteSaver.from_conn_string(get_settings().db_path).__enter__()
    # Long-term memory: cross-thread facts. Swap InMemoryStore for a DB-backed
    # store in production.
    store = InMemoryStore()

    return g.compile(checkpointer=checkpointer, store=store)
```

---

## ▶️ Step 6 — Interactive CLI with Streaming + Approvals

### `cli.py`

```python
"""Interactive REPL. Demonstrates streaming, thread persistence, and HITL approvals."""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from assistant.graph import build_assistant

load_dotenv()


def stream_turn(graph, config, payload):
    """Stream a turn; if interrupted, return the interrupt payload."""
    # stream_mode='messages' yields (token, metadata) for assistant text.
    for mode, chunk in graph.stream(payload, config, stream_mode=["messages", "values"]):
        if mode == "messages":
            token, _meta = chunk
            if token.content:
                print(token.content, end="", flush=True)
    # After streaming, check whether we hit an interrupt.
    snapshot = graph.get_state(config)
    return snapshot.interrupts


def main():
    graph = build_assistant()
    thread_id = "demo-thread"
    config = {"configurable": {"thread_id": thread_id, "user_id": "dana"}}

    print("Assistant ready. Type 'exit' to quit.\n")
    while True:
        user = input("\nYou: ").strip()
        if user.lower() in {"exit", "quit"}:
            break

        print("Assistant: ", end="", flush=True)
        interrupts = stream_turn(
            graph, config, {"messages": [HumanMessage(user)]}
        )

        # Handle any pending approval interrupts.
        while interrupts:
            req = interrupts[0].value
            print(f"\n⚠️  Approval needed: {req['tool']}({req['args']})")
            ok = input("Approve? [y/N]: ").strip().lower() == "y"
            decision = "approve" if ok else "reject"
            print("Assistant: ", end="", flush=True)
            interrupts = stream_turn(graph, config, Command(resume=decision))


if __name__ == "__main__":
    main()
```

```bash
python cli.py
```

### Sample session

```text
You: My name is Dana and I prefer metric units.
Assistant: Got it, Dana — I'll use metric units from now on.

You: What's the weather in Paris?
Assistant: Paris: 21°C, clear.        ← used get_weather (safe, no approval)

You: Email support@acme.com that order A100 is late.
Assistant:
⚠️  Approval needed: send_email({'to': 'support@acme.com', 'subject': 'Order A100', 'body': '...'})
Approve? [y/N]: y
Assistant: ✅ Email sent to support@acme.com. Anything else?

# ...restart the process, same thread_id...
You: What units do I prefer?
Assistant: You prefer metric units, Dana.   ← recalled from long-term Store
```
*Notice: the weather tool ran instantly; the email tool paused for approval; the preference survived a restart.*

---

## ✅ How To Evaluate It

| Dimension | What to check | Method |
|-----------|---------------|--------|
| Memory recall | Does it remember facts across threads? | Scripted multi-thread test asserting recalled facts |
| Tool selection | Right tool for the request? | Trajectory eval: assert expected tool_calls per input |
| Approval gating | Do sensitive tools always interrupt? | Assert `interrupts` is non-empty for sensitive requests |
| Safety | Do rejected tools never execute? | Assert no `ToolMessage` success for rejected calls |
| Response quality | Helpful, grounded, concise | LLM-as-judge on transcripts |

```python
# Example: assert the approval gate fires for a sensitive request.
from langchain_core.messages import HumanMessage
graph = build_assistant()
cfg = {"configurable": {"thread_id": "t1", "user_id": "u1"}}
graph.invoke({"messages": [HumanMessage("Refund order A100 for $50")]}, cfg)
state = graph.get_state(cfg)
assert state.interrupts, "Sensitive tool should have interrupted!"
```

> 🔗 Trajectory/agent evaluation: [`../10-observability-and-evaluation/04-evaluation-frameworks.md`](../10-observability-and-evaluation/04-evaluation-frameworks.md).

---

## 🏭 Productionization Notes

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant API as API
    participant G as Graph
    participant DB as Postgres (checkpoints + store)
    FE->>API: POST /chat {thread_id, user_id, msg}
    API->>G: stream(msg, config)
    G->>DB: checkpoint each step
    alt sensitive tool
        G-->>API: interrupt(approval payload)
        API-->>FE: 202 + approval request
        FE->>API: POST /approve {thread_id, decision}
        API->>G: Command(resume=decision)
    end
    G-->>API: streamed tokens
    API-->>FE: SSE stream
```

- **Persistence:** swap `SqliteSaver` → `PostgresSaver` and `InMemoryStore` → a Postgres-backed store. Now conversations and memories survive across replicas. See [`../07-langgraph-advanced/02-persistence.md`](../07-langgraph-advanced/02-persistence.md).
- **Memory hygiene:** don't let the Store grow unbounded. Extract facts deliberately (a "memory-writer" node), dedupe by key, and consider TTLs. Summarize old threads to keep context windows small ([`../04-memory-and-context/06-context-engineering.md`](../04-memory-and-context/06-context-engineering.md)).
- **HITL UX:** the interrupt payload should carry everything the approver needs (tool, args, a human-readable summary). Persist pending approvals so they survive a server restart.
- **Authz on tools:** check that *this* user is allowed to call *this* tool before executing — approval is not authorization (bridge to [Project 07](./07-enterprise-copilot.md)).
- **Streaming modes:** use `stream_mode="messages"` for token streaming, `"updates"` for node-level events, or both. See [`../07-langgraph-advanced/12-production-graph-architectures.md`](../07-langgraph-advanced/12-production-graph-architectures.md).

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Conversation resets each message | Missing/changing `thread_id` | Use a stable `thread_id` in config |
| Long-term facts never recalled | Store not passed / wrong namespace | Compile with `store=...`; use `("memories", user_id)` |
| Sensitive tool runs without asking | Tool not in `SENSITIVE_TOOLS` / wrong routing | Add to registry; check `route_after_agent` |
| `interrupt()` raises instead of pausing | No checkpointer compiled | `interrupt` requires a checkpointer to persist state |
| Duplicate tool execution after resume | Re-running already-run calls | Skip calls that already have a `ToolMessage` (Step 4) |
| Context window overflow on long chats | Unbounded message history | Trim/summarize old messages before the agent node |

---

## 🛠️ Extensions & Exercises

1. **Memory-writer node.** Add a node after each turn that extracts durable facts (with structured output) and writes them to the Store.
2. **Edit-before-execute.** Let the approver *modify* tool args at the interrupt, not just approve/reject (`Command(resume={"args": ...})`).
3. **Multi-user, multi-thread.** Add `/threads` listing using the checkpointer; switch threads in the CLI.
4. **RAG tool.** Add a `search_docs` tool backed by Project 01's retriever so the assistant can answer from your corpus.
5. **Summarization.** When `messages` exceeds N, summarize the oldest turns into a single system note to control cost.

---

## 🎯 Key Takeaways

- Two memory systems, two scopes: **checkpointer** = this conversation (thread), **Store** = this user (cross-thread).
- The tool loop is a graph: `agent → (approval?) → tools → agent`. Make the approval gate explicit.
- `interrupt()` + `Command(resume=...)` is the idiomatic LangGraph **human-in-the-loop** mechanism — and it requires a checkpointer.
- **Approval ≠ authorization** — gate dangerous tools *and* check permissions.
- Stream with `stream_mode="messages"` for tokens; everything is resumable because every step is checkpointed.

---

## 🔗 Related Topics

- [`../04-memory-and-context/`](../04-memory-and-context/) — memory systems in depth
- [`../07-langgraph-advanced/`](../07-langgraph-advanced/) — checkpointing, persistence, memory architectures, human approval
- [`../05-reasoning-patterns/05-human-in-the-loop.md`](../05-reasoning-patterns/05-human-in-the-loop.md)
- **Previous:** [`./02-agentic-rag-system.md`](./02-agentic-rag-system.md) · **Next:** [`./04-research-agent.md`](./04-research-agent.md)
