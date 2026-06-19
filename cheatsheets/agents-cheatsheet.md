# 🤖 Agents Cheatsheet

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** cheatsheets · **Prerequisites:** [03-tools-and-agents](../03-tools-and-agents/), [langgraph-cheatsheet](./langgraph-cheatsheet.md)
> **You'll be able to:** define tools, bind them, run the tool loop, build ReAct agents, and wire multi-agent handoffs (supervisor/swarm) with HITL.

An **agent** = an LLM in a loop that can call **tools**, observe results, and decide the next step until it produces a final answer. LangGraph models this loop explicitly as a state machine.

---

## 🛠️ Define a Tool

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""   # ← docstring becomes the tool description (the model reads it!)
    return a * b

multiply.name          # "multiply"
multiply.description    # "Multiply two integers."
multiply.args_schema    # auto-generated from type hints
multiply.invoke({"a": 3, "b": 4})   # 12
```

| Way to define | Use |
|---|---|
| `@tool` on a function | the default; type hints + docstring → schema |
| `@tool(args_schema=MySchema)` | explicit Pydantic schema for rich validation/descriptions |
| `StructuredTool.from_function(...)` | wrap an existing function with custom name/desc |
| Pydantic `BaseModel` as schema | when you want field-level `Field(description=...)` |

```python
from pydantic import BaseModel, Field
class SearchInput(BaseModel):
    query: str = Field(description="search terms")
    top_k: int = Field(default=5, description="number of results")

@tool(args_schema=SearchInput)
def search(query: str, top_k: int = 5) -> str:
    """Search the knowledge base."""
    ...
```

> 🐛 **The docstring and field descriptions ARE the model's instructions.** A vague docstring → wrong/no tool calls. Be specific. See [02-tools](../03-tools-and-agents/02-tools.md).

---

## 🔗 `bind_tools`

```python
model_with_tools = model.bind_tools([multiply, search])

resp = model_with_tools.invoke("What is 6 times 7?")
resp.tool_calls
# [{'name': 'multiply', 'args': {'a': 6, 'b': 7}, 'id': 'call_abc', 'type': 'tool_call'}]
```
The model returns an `AIMessage` with `.tool_calls` (it does **not** execute anything — *you* run the tool and feed back a `ToolMessage`).

```python
# Force / restrict tool choice (provider-dependent):
model.bind_tools([search], tool_choice="search")    # must call search
model.bind_tools([search], tool_choice="any")        # must call some tool
```

---

## 🔁 The Tool Loop (manual)

```python
from langchain_core.messages import ToolMessage

tools_by_name = {t.name: t for t in [multiply, search]}
messages = [("user", "What is 6 * 7?")]

while True:
    ai = model_with_tools.invoke(messages)
    messages.append(ai)
    if not ai.tool_calls:
        break                                   # final answer
    for call in ai.tool_calls:
        result = tools_by_name[call["name"]].invoke(call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

print(messages[-1].content)
```

```mermaid
stateDiagram-v2
    [*] --> LLM
    LLM --> Tools: tool_calls present
    LLM --> [*]: no tool_calls (final answer)
    Tools --> LLM: append ToolMessage(s)
```
*Notice: every tool call's result must come back as a `ToolMessage` with the matching `tool_call_id`.*

See [01-tool-calling-and-function-calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md).

---

## 🚀 `create_react_agent` (the loop, prebuilt)

```python
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

agent = create_react_agent(
    model,                                  # or "anthropic:claude-sonnet-4-6"
    tools=[multiply, search],
    prompt="You are a precise math assistant.",   # system prompt (str or callable)
    checkpointer=MemorySaver(),                    # optional: memory across turns
)

config = {"configurable": {"thread_id": "1"}}
out = agent.invoke({"messages": [("user", "6*7, then search for it")]}, config)
print(out["messages"][-1].content)
```

| Param | Purpose |
|---|---|
| `model` | the LLM (instance or `"provider:model"` string) |
| `tools` | list of tools (or a `ToolNode`) |
| `prompt` | system prompt / modifier function |
| `checkpointer` | enables memory + HITL |
| `response_format` | structured final output (Pydantic) |
| `interrupt_before` / `state_modifier` | HITL / preprocessing hooks |

See [06-react-agents](../03-tools-and-agents/06-react-agents.md).

---

## 🤝 Multi-Agent Handoffs — `Command(goto=...)`

```python
from langgraph.types import Command
from typing import Literal

def researcher(state) -> Command[Literal["writer", "__end__"]]:
    result = model.invoke(state["messages"])
    # Hand off to the writer agent, passing along updated state:
    return Command(goto="writer", update={"messages": [result]})
```
A handoff = a node returning `Command(goto="other_agent", update={...})`. Agents share one graph + state; the `goto` transfers control. See [05-multi-agent-coordination](../08-multi-agent-systems/05-multi-agent-coordination.md).

```mermaid
flowchart LR
    S["Supervisor"] -->|goto| R["Researcher"]
    R -->|goto| W["Writer"]
    W -->|goto| S
    S -->|goto END| E["END"]
    classDef sup fill:#fff3cd,stroke:#f57f17,color:#000
    class S sup
```
*Notice: the supervisor routes; workers hand back. All share the same state object.*

---

## 🧭 Prebuilt: Supervisor & Swarm

```python
# Supervisor: a router agent delegates to named worker agents
from langgraph_supervisor import create_supervisor

supervisor = create_supervisor(
    agents=[research_agent, math_agent],     # each a create_react_agent
    model=model,
    prompt="Route the task to the right specialist; combine results.",
).compile()
```

```python
# Swarm: agents hand off to each other dynamically via handoff tools
from langgraph_swarm import create_swarm, create_handoff_tool

handoff_to_writer = create_handoff_tool(agent_name="writer")
swarm = create_swarm([researcher, writer], default_active_agent="researcher").compile()
```

| Pattern | Control flow | Use when |
|---|---|---|
| **Supervisor** | central router delegates, workers return | clear task decomposition, auditability |
| **Swarm** | peer agents hand off directly | fluid, conversation-driven routing |
| **Network** | any-to-any via `Command(goto)` | custom topologies |

(`pip install langgraph-supervisor langgraph-swarm`.) See [02-supervisor-patterns](../08-multi-agent-systems/02-supervisor-patterns.md) and [03-swarm-architectures](../08-multi-agent-systems/03-swarm-architectures.md).

---

## ⏸️ Human-in-the-Loop (HITL)

```python
from langgraph.types import interrupt, Command

@tool
def transfer_funds(amount: float, to: str) -> str:
    """Transfer money — requires human approval."""
    approved = interrupt({"action": "transfer", "amount": amount, "to": to})
    if approved != "yes":
        return "Cancelled by user."
    return f"Transferred ${amount} to {to}."

# Pause for approval:
agent.invoke({"messages": [("user", "send $500 to Bob")]}, config)
# Resume after human decides:
agent.invoke(Command(resume="yes"), config)
```
Requires a **checkpointer**. Patterns: approve/reject, edit-then-continue, ask-the-human-a-question. See [05-human-in-the-loop](../05-reasoning-patterns/05-human-in-the-loop.md) and [09-human-approval-flows](../07-langgraph-advanced/09-human-approval-flows.md).

---

## 🧰 Toolkits & MCP Tools

```python
# Toolkit = a bundle of related tools
toolkit_tools = some_toolkit.get_tools()

# MCP tools via the adapter:
from langchain_mcp_adapters.client import MultiServerMCPClient
client = MultiServerMCPClient({"fs": {"command": "npx", "args": [...], "transport": "stdio"}})
tools = await client.get_tools()
agent = create_react_agent(model, tools)
```
See [03-toolkits](../03-tools-and-agents/03-toolkits.md) and [09-mcp-integration](../09-mcp-integration/).

---

## 🐛 Common Pitfalls (quick)

| Symptom | Cause | Fix |
|---|---|---|
| Model never calls the tool | vague docstring / not bound | improve docstring; `bind_tools([...])` |
| `tool_call_id` error | missing/mismatched `ToolMessage` | return one `ToolMessage` per call w/ its id |
| Infinite tool loop | no exit / `GraphRecursionError` | check routing; set `recursion_limit`; better prompt |
| Wrong args passed | weak schema | use Pydantic `args_schema` with `Field(description=...)` |
| HITL doesn't pause | no checkpointer | compile with a checkpointer |
| Handoff loses context | didn't pass `update` | include `update={"messages": [...]}` in `Command` |

Full tables → [common-pitfalls](../troubleshooting/common-pitfalls.md) · [error-reference](../troubleshooting/error-reference.md).

---

## 🎯 Key Takeaways
- A tool's **docstring + schema are the model's instructions** — write them carefully.
- `bind_tools` makes the model *request* calls; *you* (or `ToolNode`/`create_react_agent`) execute them.
- `create_react_agent` for the standard loop; drop to `StateGraph` for custom control.
- Multi-agent = shared graph + `Command(goto=..., update=...)` handoffs; supervisor vs swarm vs network.
- HITL and memory both require a **checkpointer**.

## 🔗 Related Topics
- [langgraph-cheatsheet](./langgraph-cheatsheet.md) · [prompting-cheatsheet](./prompting-cheatsheet.md)
- [03-tools-and-agents](../03-tools-and-agents/) · [08-multi-agent-systems](../08-multi-agent-systems/)
