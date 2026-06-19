# MCP with LangChain & LangGraph

> **Level:** 🟡 Intermediate
> **Section:** 09-mcp-integration · **Prerequisites:** [01 · MCP Fundamentals](./01-mcp-fundamentals.md), [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md), [03 · Tools](../03-tools-and-agents/02-tools.md), [06 · Building Your First Graph](../06-langgraph-fundamentals/06-building-your-first-graph.md)
> **You'll be able to:** connect a LangGraph agent to one or many MCP servers (mixing stdio + HTTP), convert MCP tools into LangChain `BaseTool`s, handle auth/sessions/lifecycle, and combine MCP tools with native tools.

## 📌 What You'll Learn
- Install and use **`langchain-mcp-adapters`** — the bridge from MCP to LangChain.
- Use **`MultiServerMCPClient`** to connect to **one or many** servers at once, **mixing stdio and streamable HTTP**.
- Turn MCP tools into LangChain `BaseTool`s with **`get_tools()`** (stateless) or **`load_mcp_tools(session)`** (stateful).
- Plug those tools into **`create_react_agent`** *and* a **custom `StateGraph`** — identical to native tools.
- Handle **authentication**, **sessions & lifecycles** (stateless vs persistent), and **error behavior**.
- **Combine MCP tools with your own `@tool`s** in one agent, plus load **resources** and **prompts**.

---

## 🧠 Intuition First (Why This Exists)

You finished [section 03](../03-tools-and-agents/README.md) knowing how to give an agent tools: define a `@tool`, `bind_tools`, let `create_react_agent` loop. The catch is that those tools live **inside your process** — you wrote their bodies. The whole promise of [MCP](./01-mcp-fundamentals.md) is to consume tools that live **in other processes**, written by other people, reachable over a standard protocol.

`langchain-mcp-adapters` is the **one piece of glue** that makes that seamless. Its job is exactly the field-mapping from [file 01](./01-mcp-fundamentals.md): take an MCP tool's `name` + `description` + `inputSchema` + `tools/call`, and hand you back a normal LangChain `BaseTool`. After that, **your agent code doesn't change at all** — `bind_tools`, `ToolNode`, `create_react_agent` can't tell a remote MCP tool from a local one.

> 🧠 **The mental model.** Think of `langchain-mcp-adapters` as a **customs office** at the border between two worlds. MCP tools arrive in "MCP format"; the adapter stamps them into "LangChain format." Once stamped, they're indistinguishable from citizens (your native tools) and travel freely through the agent loop.

```mermaid
flowchart LR
    subgraph SERVERS["MCP servers (other processes)"]
        S1["📁 filesystem<br/>(stdio)"]
        S2["🐙 github<br/>(streamable HTTP)"]
        S3["🏢 jira<br/>(streamable HTTP)"]
    end

    MC["MultiServerMCPClient<br/>(one client per server)"]
    GT["get_tools()"]
    LT["[ BaseTool, BaseTool, ... ]"]
    NAT["+ your native @tools"]
    AG["create_react_agent /<br/>custom StateGraph"]

    S1 --> MC
    S2 --> MC
    S3 --> MC
    MC --> GT --> LT
    LT --> AG
    NAT --> AG

    classDef srv fill:#dcfce7,stroke:#15803d,color:#000
    classDef cli fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef lc fill:#dbeafe,stroke:#1d4ed8,color:#000
    class S1,S2,S3 srv
    class MC,GT cli
    class LT,NAT,AG lc
```
*Notice the funnel: many heterogeneous servers (any transport) → one `MultiServerMCPClient` → a flat list of `BaseTool`s → your agent, where they sit **side by side with native tools**. The agent is blissfully unaware of the plumbing on the left.*

---

## 🏗️ Mental Model — `MultiServerMCPClient` as a multiplexer

The headline class is **`MultiServerMCPClient`**. You hand it a dictionary mapping a **server name** → a **connection config**, and it manages the [1:1 client-per-server sessions](./01-mcp-fundamentals.md) for you, exposing all their tools through a single `get_tools()` call.

```mermaid
flowchart TB
    CFG["dict config:<br/>{ 'math': {stdio…}, 'weather': {http…} }"] --> MC

    subgraph MC["MultiServerMCPClient"]
        direction LR
        CA["client → 'math'<br/>(stdio subprocess)"]
        CB["client → 'weather'<br/>(HTTP /mcp)"]
    end

    CA <--> SA["math_server.py"]
    CB <--> SB["http://localhost:8000/mcp"]

    MC --> API["get_tools()  → all tools, both servers<br/>get_prompt(server, name)  → prompt messages<br/>get_resources(server)  → resource blobs<br/>session(server)  → a persistent session"]

    classDef cfg fill:#fef3c7,stroke:#b45309,color:#000
    classDef mc fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef srv fill:#dcfce7,stroke:#15803d,color:#000
    classDef api fill:#dbeafe,stroke:#1d4ed8,color:#000
    class CFG cfg
    class CA,CB mc
    class SA,SB srv
    class API api
```
*Notice one config drives N servers of mixed transports, and one `get_tools()` flattens them all. The same client also reaches the other primitives — `get_prompt`, `get_resources` — and can hand you a raw `session` when you need [stateful behavior](#sessions-stateless-vs-persistent).*

The connection config has two shapes, matching the [two transports from file 01](./01-mcp-fundamentals.md#transports--stdio-vs-streamable-http):

```python
{
    # stdio: the client SPAWNS this command as a subprocess and pipes JSON-RPC
    "math": {
        "transport": "stdio",
        "command": "python",
        "args": ["/abs/path/to/math_server.py"],
        # optional: "env": {...}, "cwd": "..."
    },
    # streamable HTTP: the client connects to a running server over the network
    "weather": {
        "transport": "streamable_http",   # alias "http" also accepted
        "url": "http://localhost:8000/mcp",
        "headers": {"Authorization": "Bearer YOUR_TOKEN"},   # optional auth
    },
}
```

> 🐛 **`transport` is required and must match reality.** Use `"stdio"` *only* for a local subprocess (you provide `command`/`args`), and `"streamable_http"` (or `"http"`) for a network URL. A mismatch is the #1 cause of "it won't connect."

---

## ⚙️ How It Works — install, connect, convert

### 0. Install

```bash
pip install -U langchain-mcp-adapters langchain langgraph
# plus a model provider, e.g.:
pip install -U langchain-anthropic   # or langchain-openai
# the official MCP SDK comes in as a dependency; install explicitly if you also build servers:
pip install -U "mcp[cli]"
```

> 🧩 **Version note.** This file targets **`langchain-mcp-adapters >= 0.3`** (the `get_tools()` API, structured-content artifacts, and "tool errors returned to the model as a `ToolMessage(status="error")`"). On `< 0.3`, tool errors raise a `ToolException` instead. The agent entry point is shown as `create_react_agent` (LangGraph v0.x, this handbook's target); on **LangChain v1.0+** the equivalent is `create_agent` from `langchain.agents` — same tools, same loop (see [ReAct Agents · version note](../03-tools-and-agents/06-react-agents.md)).

### 1. The minimal end-to-end (one HTTP server)

```python
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

async def main():
    # 1️⃣ Describe the server(s). One running streamable-HTTP server here.
    client = MultiServerMCPClient(
        {
            "weather": {
                "transport": "streamable_http",
                "url": "http://localhost:8000/mcp",
            }
        }
    )

    # 2️⃣ Convert ALL MCP tools (across all servers) into LangChain BaseTools.
    tools = await client.get_tools()
    print([t.name for t in tools])   # e.g. ['get_weather', 'get_forecast']

    # 3️⃣ Build an ordinary agent — IDENTICAL to section 03. The tools just happen
    #    to be remote. create_react_agent has no idea MCP is involved.
    model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
    agent = create_react_agent(model, tools)

    # 4️⃣ Run it (async, because MCP transports are async under the hood).
    result = await agent.ainvoke(
        {"messages": [("user", "What's the weather in Paris right now?")]}
    )
    print(result["messages"][-1].content)

asyncio.run(main())
```

> 🧠 **The "aha" is step 3.** There is no MCP-specific agent. You spent all of [section 03](../03-tools-and-agents/README.md) learning the agent loop; MCP changes **nothing** about it. It only changes *where the tools come from*.

### 2. Many servers, mixed transports

The real power: one agent, several servers, different transports — local *and* remote at once.

```python
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

async def main():
    client = MultiServerMCPClient(
        {
            # local subprocess (stdio) — e.g. a math/calculator server you run locally
            "math": {
                "transport": "stdio",
                "command": "python",
                "args": ["/abs/path/to/math_server.py"],
            },
            # remote service (streamable HTTP) — e.g. a weather API wrapped as a server
            "weather": {
                "transport": "streamable_http",
                "url": "http://localhost:8000/mcp",
            },
        }
    )

    tools = await client.get_tools()       # tools from BOTH servers, flattened
    agent = create_react_agent(ChatAnthropic(model="claude-sonnet-4-6"), tools)

    # A multi-hop question that needs BOTH servers — the agent routes automatically.
    res = await agent.ainvoke({"messages": [
        ("user", "What's (12.5 * 4) and the weather in Tokyo?")
    ]})
    print(res["messages"][-1].content)

asyncio.run(main())
```

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant A as Agent (create_react_agent)
    participant M as Model (LLM)
    participant Cm as Client→math (stdio)
    participant Cw as Client→weather (HTTP)
    participant Sm as math server
    participant Sw as weather server

    U->>A: "(12.5 * 4) and weather in Tokyo?"
    A->>M: messages + tool schemas (both servers)
    M-->>A: tool_calls: multiply(12.5,4), get_weather("Tokyo")
    par parallel tool execution (ToolNode)
        A->>Cm: call multiply
        Cm->>Sm: tools/call multiply
        Sm-->>Cm: 50.0
        Cm-->>A: ToolMessage 50.0
    and
        A->>Cw: call get_weather
        Cw->>Sw: tools/call get_weather
        Sw-->>Cw: "Tokyo: 24°C, clear"
        Cw-->>A: ToolMessage "Tokyo: 24°C, clear"
    end
    A->>M: messages + both ToolMessages
    M-->>A: "50, and Tokyo is 24°C and clear."
    A-->>U: final answer
```
*Notice the agent loop is the **standard ReAct loop** from [file 03/06](../03-tools-and-agents/06-react-agents.md): the model emits tool calls, `ToolNode` runs them (in parallel here), `ToolMessage`s come back, the model answers. The only new wrinkle is that each tool call is relayed by a per-server MCP **client** to a different server over a different transport.*

### 3. Plug into a **custom** `StateGraph` (not just the prebuilt)

Because the adapter returns plain `BaseTool`s, they slot straight into a hand-rolled graph with `ToolNode` — exactly the pattern from [ReAct Agents › graduating to a StateGraph](../03-tools-and-agents/06-react-agents.md):

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# `tools` came from `await client.get_tools()` — MCP tools, now ordinary BaseTools.
model_with_tools = ChatAnthropic(model="claude-sonnet-4-6").bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def call_model(state: State) -> dict:
    return {"messages": [model_with_tools.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))          # runs MCP tools just like native ones
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
graph = builder.compile()                            # add checkpointer=... for memory
```
*Notice `ToolNode(tools)` doesn't care that the tools are remote. Everything you know about [custom graphs](../06-langgraph-fundamentals/06-building-your-first-graph.md), [checkpointing](../07-langgraph-advanced/01-checkpointing.md), and [human-in-the-loop](../05-reasoning-patterns/05-human-in-the-loop.md) applies to MCP tools unchanged.*

### 4. Combine MCP tools with your **native** tools

You rarely go all-MCP. The common shape is *some* tools from MCP servers (shared, governed) plus *some* native `@tool`s (app-specific). Just concatenate the lists:

```python
from langchain_core.tools import tool

@tool
def store_summary(text: str) -> str:
    """Persist a summary to THIS app's database."""   # app-specific, stays native
    # ... write to your DB ...
    return "saved"

mcp_tools = await client.get_tools()                 # remote, shared
all_tools = mcp_tools + [store_summary]              # 🧩 one flat list
agent = create_react_agent(model, all_tools)         # model sees them uniformly
```

> ✅ **This is the recommended production shape.** Use MCP for capabilities that are *shared across apps or owned by another team* (Jira, the warehouse, GitHub); keep app-specific logic as native tools. The agent treats both identically — see the [decision guide](#-best-practices).

### Sessions: stateless vs persistent

By design, **`MultiServerMCPClient` is stateless**: *"Each tool invocation creates a fresh MCP `ClientSession`"* — connect, `tools/call`, tear down. That's robust and simple, and it's what `get_tools()` gives you. But some servers are **stateful** (a tool sets up context that a later tool reads in the *same* session — e.g. "open a sandbox" then "run code in it"). For those, hold a **persistent session**:

```mermaid
flowchart LR
    subgraph STATELESS["get_tools() — stateless (default)"]
        direction TB
        T1["call tool A"] --> O1["open → call → close"]
        T2["call tool B"] --> O2["open → call → close"]
    end
    subgraph PERSIST["client.session(name) — persistent"]
        direction TB
        OPEN["open session once"] --> CA2["call A"] --> CB2["call B (sees A's state)"] --> CLOSE["close"]
    end
    classDef sl fill:#dcfce7,stroke:#15803d,color:#000
    classDef ps fill:#fef3c7,stroke:#b45309,color:#000
    class T1,T2,O1,O2 sl
    class OPEN,CA2,CB2,CLOSE ps
```
*Notice: stateless re-opens a session per call (no shared server-side state, simplest); persistent keeps **one** session alive so tools can share server-side context. Default to stateless; reach for persistent only when a server genuinely requires it.*

```python
from langchain_mcp_adapters.tools import load_mcp_tools

# Persistent session for a stateful server. load_mcp_tools converts the tools
# bound to THIS live session (so calls reuse it).
async with client.session("sandbox") as session:
    tools = await load_mcp_tools(session)            # tools tied to the open session
    agent = create_react_agent(model, tools)
    result = await agent.ainvoke({"messages": [("user", "Open a sandbox and run my script.")]})
# session closes here
```

> 🧠 **`get_tools()` vs `load_mcp_tools(session)`.** They produce the same kind of `BaseTool`s. `get_tools()` (on the client) is **stateless/convenient** — best default. `load_mcp_tools(session)` binds tools to a **specific live session** you manage — use it for **stateful** servers or when you want explicit control over the connection lifecycle. You'll see `load_mcp_tools` again in [file 03](./03-building-mcp-servers.md) with a raw SDK session.

### Authentication

Remote (streamable-HTTP) servers own their auth ([file 01](./01-mcp-fundamentals.md)). The two common patterns:

```python
# (a) Static headers — bearer token / API key (simplest, very common)
client = MultiServerMCPClient({
    "github": {
        "transport": "streamable_http",
        "url": "https://mcp.example.com/github/mcp",
        "headers": {"Authorization": f"Bearer {os.environ['GITHUB_MCP_TOKEN']}"},
    }
})

# (b) Programmatic auth via httpx.Auth — for OAuth / token refresh flows.
#     Pass an `auth` object (httpx.Auth) on the connection; the client applies it
#     to every request. Use this when a static header isn't enough.
```

> ✅ **Secrets via env vars / `.env`, never hard-coded** (handbook rule). Treat MCP tokens like any other credential. For OAuth-backed servers, prefer the `httpx.Auth` route so tokens refresh automatically.

### Error behavior (≥ 0.3)

When an MCP **tool execution** fails (`CallToolResult(isError=True)`), the adapter (≥ 0.3) returns the error to the model as a `ToolMessage(status="error")` — so the agent can *read* the failure and retry or apologize, instead of crashing. **Transport, session, and content-conversion failures always raise.** To force exceptions on tool errors too, set `handle_tool_errors=False` on the client or on `load_mcp_tools`. This mirrors native [`ToolNode` error handling](../03-tools-and-agents/06-react-agents.md).

### Resources and prompts (the other two primitives)

Tools are 90% of usage, but the client reaches the other [primitives](./01-mcp-fundamentals.md#the-three-primitives) too:

```python
# Resources → read-only data you (the app) pull into context.
blobs = await client.get_resources("docs")                       # all resources
blobs = await client.get_resources("docs", uris=["file:///readme.md"])  # specific
context_text = "\n\n".join(b.data for b in blobs)                # feed into a prompt

# Prompts → reusable server-defined templates, returned as LangChain messages.
messages = await client.get_prompt(
    "reviewer", "code_review",
    arguments={"language": "python", "focus": "security"},
)
# `messages` is a list[BaseMessage] ready to pass to a model or seed an agent.
```
*Notice resources come back as **blobs** (you decide how to fold them into context — they're app-controlled), and prompts come back as ready-to-use **LangChain messages** (the user picked the template).*

---

## 🌍 Real-World Connection

A team building an internal **support copilot** wires `create_react_agent` to three streamable-HTTP MCP servers the platform team maintains — `zendesk`, `orders-db`, `kb-search` — each with its own OAuth scope. The copilot's *own* app-specific tools (`escalate_to_human`, `log_resolution`) stay native `@tool`s in its repo. One `MultiServerMCPClient` config + `get_tools()` + a `+ [native tools]` concat is the entire integration. When the platform team adds a `refunds` server next quarter, the copilot picks it up by adding one dict entry — no client code, no new SDK, no redeploy of the servers it already uses. That additive, N+M growth is the payoff [file 01](./01-mcp-fundamentals.md) promised, realized in LangGraph.

---

## ✅ Best Practices
- **Prefer `get_tools()` (stateless)** as your default; reach for `client.session()` + `load_mcp_tools` only for genuinely **stateful** servers.
- **Use the right transport per server** in the config — `stdio` for local subprocesses, `streamable_http` for remote. Match `transport` to reality.
- **Split tools by ownership:** MCP for shared/cross-team/3rd-party capabilities; native `@tool`s for app-specific logic. Combine freely.
- **Run async** (`.ainvoke`/`.astream`) — MCP transports are async; this is also what you'd use in a server.
- **Keep secrets in env vars**; use `headers` for static tokens and `httpx.Auth` for OAuth/refresh.
- **Cache the tool list** for the lifetime of your app rather than calling `get_tools()` on every request (each call does discovery).
- **Trace it** — MCP tool calls show up in [LangSmith](../10-observability-and-evaluation/01-langsmith.md) like any tool; watch for slow/failing servers there.

## ❌ Anti-Patterns
- ❌ **Calling `get_tools()` on every user request.** Discovery (`initialize` + `tools/list`) has overhead; do it once at startup and reuse.
- ❌ **Holding a persistent session you don't need.** Stateless is simpler and more resilient; persistence is for stateful servers only.
- ❌ **Putting app-specific, single-use logic behind an MCP server.** If only one app will ever call it, a native `@tool` is simpler.
- ❌ **Hard-coding tokens / URLs.** Use env config; rotate via the server.
- ❌ **Assuming sync.** Blocking on a sync wrapper inside an event loop will bite you — embrace async.
- ❌ **Trusting tool output blindly.** A compromised/3rd-party server's results enter your model's context — see prompt-injection notes in [file 03](./03-building-mcp-servers.md) and [guardrails](../10-observability-and-evaluation/05-guardrails.md).

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `get_tools()` hangs / errors on a stdio server | Wrong `command`/`args`, relative path, or server crashes on startup | Use an **absolute** path; run the server standalone first to confirm it boots |
| `ConnectError` / 404 on HTTP server | Wrong `url` (missing `/mcp`), server not running, or wrong `transport` | Verify the endpoint path and that the process is up; set `transport:"streamable_http"` |
| 401/403 from remote server | Missing/expired auth | Add `headers` bearer token or an `httpx.Auth`; refresh the token |
| Tools list is empty | Server exposes only resources/prompts, or init failed | Check server capabilities; try `get_resources`/`get_prompt` |
| `RuntimeError: event loop` / "coroutine never awaited" | Called async API synchronously | Use `asyncio.run(main())`; `await` the async methods |
| Tool error crashes the agent | `handle_tool_errors=False`, or adapters `< 0.3` | Upgrade to ≥ 0.3 (errors → `ToolMessage`), or handle `ToolException` |
| Stateful tool "forgets" previous call | Used stateless `get_tools()` | Use `client.session()` + `load_mcp_tools` for that server |
| Model ignores an MCP tool | Weak description/schema **on the server** | Improve the tool's description/`inputSchema` server-side ([03 · Tools](../03-tools-and-agents/02-tools.md)) |

---

## 🛠️ Exercise / Mini-Challenge

> You'll need a running MCP server. Build the weather server in [file 03](./03-building-mcp-servers.md) first (it runs over both stdio and streamable HTTP), or point at any MCP server you have.

1. **Connect to one server.** Use `MultiServerMCPClient` with a single streamable-HTTP entry, `await client.get_tools()`, and `print` the tool names. Confirm the count matches what the server exposes.
2. **Build & run an agent.** Pass those tools to `create_react_agent` and `await agent.ainvoke(...)` a question that requires the tool. Print `result["messages"]` and find the `ToolMessage`.
3. **Go multi-server, mixed transport.** Add a second entry using `stdio` (a local server). Ask a question needing **both** and confirm the agent calls tools from each (inspect the messages).
4. **Mix in a native tool.** Add a local `@tool` to the list and ask a question that uses both an MCP tool and your native tool.
5. **Stateless vs persistent.** Re-do step 2 using `async with client.session(name) as s: tools = await load_mcp_tools(s)`. Note when you'd actually need this.

<details>
<summary>💡 Solution sketch (steps 1–3)</summary>

```python
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

async def main():
    client = MultiServerMCPClient({
        "weather": {"transport": "streamable_http", "url": "http://localhost:8000/mcp"},
        "math":    {"transport": "stdio", "command": "python",
                    "args": ["/abs/path/to/math_server.py"]},
    })
    tools = await client.get_tools()
    print("tools:", [t.name for t in tools])                       # (1) & (3)

    agent = create_react_agent(ChatAnthropic(model="claude-sonnet-4-6"), tools)
    res = await agent.ainvoke({"messages": [
        ("user", "What's the weather in Paris and what is 19*7?")    # (2) & (3)
    ]})
    for m in res["messages"]:
        m.pretty_print()    # find the AIMessage tool_calls + the ToolMessages

asyncio.run(main())
```
</details>

---

## 🎯 Key Takeaways
- **`langchain-mcp-adapters` is the bridge:** it maps an MCP tool's `name`/`description`/`inputSchema`/`tools/call` onto a LangChain `BaseTool`. After conversion, **your agent code is unchanged**.
- **`MultiServerMCPClient`** connects to **one or many** servers (mixing **stdio** + **streamable HTTP**) from a single dict config; **`get_tools()`** flattens all their tools.
- Tools drop into **`create_react_agent`** *and* **custom `StateGraph` + `ToolNode`** identically — and **combine freely with native `@tool`s**.
- **Stateless is the default** (`get_tools()`, fresh session per call); use **`client.session()` + `load_mcp_tools`** for **stateful** servers.
- **Auth** via `headers` (static tokens) or `httpx.Auth` (OAuth/refresh); **tool errors** (≥ 0.3) come back as `ToolMessage(status="error")` so the agent can recover.
- The client also reaches **resources** (`get_resources` → blobs) and **prompts** (`get_prompt` → messages).

## 🔗 Related Topics
- ← [01 · MCP Fundamentals](./01-mcp-fundamentals.md) — the protocol these adapters wrap.
- → [03 · Building MCP Servers](./03-building-mcp-servers.md) — build a server to connect this client to.
- ← [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md) · [03 · Tools](../03-tools-and-agents/02-tools.md) — the agent loop and tool model that MCP tools slot into.
- ← [06 · Building Your First Graph](../06-langgraph-fundamentals/06-building-your-first-graph.md) · [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) — custom graphs and memory for MCP-powered agents.
- → [08 · Multi-Agent Systems](../08-multi-agent-systems/README.md) — give specialized agents shared, governed MCP tools.
- → [10 · LangSmith](../10-observability-and-evaluation/01-langsmith.md) · [10 · Guardrails](../10-observability-and-evaluation/05-guardrails.md) — trace and guard MCP tool calls.
- 🏗️ [Project 08 · MCP-enabled application](../12-projects/08-mcp-enabled-application.md).

## 📚 Interview Notes / Further Reading
- **Q: What does `langchain-mcp-adapters` actually do?** *It converts MCP tools into LangChain `BaseTool`s by mapping name/description/inputSchema and wrapping `tools/call`, so MCP tools work with `bind_tools`, `ToolNode`, and `create_react_agent` exactly like native tools.*
- **Q: How do you connect to multiple MCP servers at once?** *`MultiServerMCPClient({...})` with one dict entry per server (each declaring its transport — `stdio` or `streamable_http`), then `await client.get_tools()` to get a flat list of all their tools.*
- **Q: `get_tools()` vs `load_mcp_tools(session)`?** *`get_tools()` is stateless (a fresh session per tool call) and the simple default; `load_mcp_tools(session)` binds tools to a persistent session you manage — used for stateful servers or explicit lifecycle control.*
- **Q: Can you mix MCP and native tools?** *Yes — concatenate the lists. The agent can't distinguish them. Use MCP for shared/3rd-party capabilities, native tools for app-specific logic.*
- **Q: How is auth handled for remote servers?** *Per-connection `headers` for static tokens, or an `httpx.Auth` object for OAuth/refresh. Secrets come from env, never hard-coded.*
- **Q: What happens when an MCP tool fails?** *In adapters ≥ 0.3 the error is returned to the model as a `ToolMessage(status="error")` so the agent can recover; set `handle_tool_errors=False` to raise instead. Transport/session failures always raise.*
- Docs: [LangChain MCP guide](https://docs.langchain.com/oss/python/langchain/mcp) · [`langchain-mcp-adapters` (GitHub)](https://github.com/langchain-ai/langchain-mcp-adapters) · [API reference](https://reference.langchain.com/python/langchain-mcp-adapters).
