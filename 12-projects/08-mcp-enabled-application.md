# Project 08 — An MCP-Enabled Agent Application

> **Level:** 🔴 Advanced
> **Section:** 12-projects · **Prerequisites:** [MCP Integration](../09-mcp-integration/), [MCP Fundamentals](../09-mcp-integration/01-mcp-fundamentals.md), [Building MCP Servers](../09-mcp-integration/03-building-mcp-servers.md), [Tools](../03-tools-and-agents/02-tools.md)
> **You'll be able to:** build your own `FastMCP` server, connect to it (plus a third-party server) with `MultiServerMCPClient`, and expose the combined toolset to a LangGraph agent.

## 📌 What You'll Build

An agent that gets its tools **over the Model Context Protocol (MCP)** instead of having them hard-coded in the app. You'll:

1. Write a **custom `FastMCP` server** ("notes" — store/search personal notes) exposing tools over stdio.
2. Run a **second MCP server** (the official filesystem server) over a different transport.
3. Use **`MultiServerMCPClient`** from `langchain-mcp-adapters` to connect to both and pull their tools as LangChain tools.
4. Hand the merged toolset to a **`create_react_agent`** LangGraph agent.

Why this matters: MCP decouples *who owns the tool* from *who uses the tool*. Tools become reusable, versioned services. One agent can compose tools from your own server, a vendor's server, and an open-source server — without bespoke integration code for each.

```mermaid
flowchart LR
    A["LangGraph<br/>ReAct agent"] --> C["MultiServerMCPClient<br/>(langchain-mcp-adapters)"]
    C -- "stdio" --> S1["notes_server.py<br/>(custom FastMCP)"]
    C -- "stdio" --> S2["filesystem server<br/>(@modelcontextprotocol)"]
    S1 --> T1["add_note · search_notes"]
    S2 --> T2["read_file · list_directory"]

    classDef agent fill:#dbeafe,stroke:#1e40af,color:#000
    classDef client fill:#fef9c3,stroke:#a16207,color:#000
    classDef server fill:#dcfce7,stroke:#166534,color:#000
    class A agent
    class C client
    class S1,S2 server
```
*Notice: the agent doesn't know or care where a tool lives. The client adapts MCP tools into ordinary LangChain tools the agent can bind.*

---

## 🔄 Control Flow (sequence)

```mermaid
sequenceDiagram
    participant U as User
    participant Ag as ReAct Agent
    participant Cl as MultiServerMCPClient
    participant N as notes (FastMCP)
    participant F as filesystem MCP

    U->>Ag: "Save a note 'buy milk', then list the data dir"
    Ag->>Cl: (tools loaded at startup)
    Ag->>N: call add_note("buy milk")
    N-->>Ag: ToolMessage "saved note #1"
    Ag->>F: call list_directory("data")
    F-->>Ag: ToolMessage "['data/notes.json']"
    Ag-->>U: "Saved your note and the data dir contains notes.json."
```
*Notice: tool discovery happens once at startup; tool calls are routed by the client to whichever server owns that tool.*

---

## 📁 Project File Tree

```
mcp-app/
├── .env
├── pyproject.toml
├── servers/
│   └── notes_server.py     # custom FastMCP server (stdio)
├── app/
│   ├── __init__.py
│   ├── client.py           # MultiServerMCPClient setup
│   └── agent.py            # LangGraph ReAct agent over MCP tools
└── data/
    └── notes.json          # persisted by the notes server
```

---

## 💻 Build It — Step by Step

### Step 1 — A custom `FastMCP` server

`FastMCP` (shipped with the official `mcp` Python SDK) turns decorated functions into MCP tools. Run it over stdio so a client can spawn it as a subprocess.

```python
# servers/notes_server.py
from __future__ import annotations
import json
from pathlib import Path
from mcp.server.fastmcp import FastMCP

# The server's name shows up in tool discovery / logs.
mcp = FastMCP("notes")

STORE = Path("data/notes.json")
STORE.parent.mkdir(exist_ok=True)
if not STORE.exists():
    STORE.write_text("[]", encoding="utf-8")


def _load() -> list[dict]:
    return json.loads(STORE.read_text(encoding="utf-8"))


def _save(notes: list[dict]) -> None:
    STORE.write_text(json.dumps(notes, indent=2), encoding="utf-8")


@mcp.tool()
def add_note(text: str, tag: str = "general") -> str:
    """Store a personal note with an optional tag. Returns the note id."""
    notes = _load()
    note = {"id": len(notes) + 1, "text": text, "tag": tag}
    notes.append(note)
    _save(notes)
    return f"saved note #{note['id']} (tag={tag})"


@mcp.tool()
def search_notes(query: str) -> str:
    """Search notes by substring match. Returns matching notes as text."""
    hits = [n for n in _load() if query.lower() in n["text"].lower()]
    if not hits:
        return "no matching notes"
    return "\n".join(f"#{n['id']} [{n['tag']}] {n['text']}" for n in hits)


@mcp.tool()
def list_tags() -> str:
    """List all distinct tags currently in use."""
    tags = sorted({n["tag"] for n in _load()})
    return ", ".join(tags) or "(none)"


if __name__ == "__main__":
    # stdio transport: the client launches this file as a subprocess and
    # speaks MCP over stdin/stdout.
    mcp.run(transport="stdio")
```

> `@mcp.tool()` introspects the function signature and docstring to build the tool's JSON schema — exactly the metadata an LLM needs to call it. Keep docstrings crisp; they become the tool descriptions the model reads. See [Building MCP Servers](../09-mcp-integration/03-building-mcp-servers.md).

### Step 2 — Connect to multiple servers with `MultiServerMCPClient`

`langchain-mcp-adapters` bridges MCP servers into LangChain tools. We register two servers: our custom `notes` server (stdio) and the official filesystem server (also stdio, launched via `npx`).

```python
# app/client.py
from __future__ import annotations
import sys
from langchain_mcp_adapters.client import MultiServerMCPClient


def make_client() -> MultiServerMCPClient:
    return MultiServerMCPClient(
        {
            # Our custom server: spawned as a Python subprocess over stdio.
            "notes": {
                "command": sys.executable,           # the current python
                "args": ["servers/notes_server.py"],
                "transport": "stdio",
            },
            # A third-party server: the official filesystem MCP server.
            # Requires Node; launched via npx. Scoped to ./data for safety.
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem", "./data"],
                "transport": "stdio",
            },
        }
    )


async def load_all_tools(client: MultiServerMCPClient):
    """Discover tools from every configured server and return them merged."""
    tools = await client.get_tools()    # returns LangChain Tool objects
    return tools
```

> For HTTP-based servers you'd use `"transport": "streamable_http"` with a `"url"` key instead of `command`/`args`. The agent code below doesn't change — that's the point of the adapter. See [MCP with LangChain/LangGraph](../09-mcp-integration/02-mcp-with-langchain-langgraph.md).

### Step 3 — Build the LangGraph agent over MCP tools

The merged tools are ordinary LangChain tools, so `create_react_agent` consumes them directly.

```python
# app/agent.py
from __future__ import annotations
import asyncio
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

from .client import make_client, load_all_tools

load_dotenv()
LLM = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


async def build_agent():
    client = make_client()
    tools = await load_all_tools(client)
    print("Discovered MCP tools:", [t.name for t in tools])
    # The ReAct agent loops: reason → call MCP tool → observe → repeat.
    agent = create_react_agent(LLM, tools)
    return agent


async def main():
    agent = await build_agent()
    prompt = ("Save a note 'buy milk' tagged 'shopping', then tell me which "
              "tags exist, and finally list the files in the data directory.")
    result = await agent.ainvoke({"messages": [HumanMessage(prompt)]})
    print("\nFINAL:\n", result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
```

> **Async by default.** MCP transports are async, so use `.ainvoke`/`astream`. `get_tools()` is awaited once at startup; after that the agent uses the tools like any other.

---

## ▶️ Setup & Run

```bash
# Python deps
pip install -U langchain-mcp-adapters langgraph langchain-anthropic \
               langchain-core "mcp[cli]" python-dotenv
# Node is needed only for the third-party filesystem server (via npx)
node --version   # ensure Node 18+ is installed

echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
mkdir -p data servers app

# Run the agent (it launches both MCP servers as subprocesses)
python -m app.agent
```

You do **not** start the servers manually — `MultiServerMCPClient` spawns them. To test the notes server standalone with the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector python servers/notes_server.py
```

### Sample output

```
Discovered MCP tools: ['add_note', 'search_notes', 'list_tags', 'read_file',
                       'list_directory', 'write_file', ...]

FINAL:
 Done! I saved your note "buy milk" (#1, tag=shopping). The tags currently in
 use are: shopping. The data directory contains: notes.json.
```

The agent made three tool calls across **two different servers** in one reasoning loop — `add_note` and `list_tags` (notes server) and `list_directory` (filesystem server) — with no per-server glue code in the app.

---

## 📊 Evaluation Approach

| Concern | Method |
|---|---|
| **Tool discovery** | Assert expected tool names appear from each server at startup (catches a server that failed to launch) |
| **Tool-call correctness** | Given a prompt, did the agent pick the right tool + args? Trace-based assertions |
| **Server contract tests** | Unit-test the FastMCP tools directly (call `add_note`, assert persisted JSON) — independent of the LLM |
| **End-to-end** | LangSmith dataset of prompts → expected side effects (note saved? file listed?) |
| **Resilience** | Kill a server mid-run; assert the agent degrades gracefully rather than crashing |

Trace the agent in [LangSmith](../10-observability-and-evaluation/01-langsmith.md) — each MCP tool call shows up as a tool span, so you can see which server served it.

---

## 🏭 Productionization Notes

- **Transport choice.** stdio (subprocess) is great for local/co-located servers; use **streamable HTTP** for networked/shared servers and to scale them independently.
- **Server lifecycle.** In production, run MCP servers as long-lived services (containers) behind HTTP rather than spawning per-process; share them across agent instances.
- **Auth & scoping.** HTTP MCP servers need authentication (bearer tokens / mTLS) and per-caller scoping — an MCP tool is still a privileged action. The filesystem server above is scoped to `./data`; never point it at `/`.
- **Tool namespacing.** When two servers expose same-named tools, namespace them to avoid collisions; review the merged tool list at startup.
- **Latency.** Each MCP call is an IPC/network hop. Cache discovery, keep connections warm, and avoid chatty tools.
- **Versioning.** Pin server versions; an MCP server is an API and its tool schemas are a contract. Test against pinned versions.
- **Observability.** Trace tool calls with the server name as metadata so you can attribute failures to the right server.

## 🚀 Extensions

1. **Add MCP resources & prompts.** Beyond tools, MCP servers expose *resources* (readable data) and *prompts* (templates). Surface them to the agent.
2. **HTTP server.** Re-deploy `notes_server` with `transport="streamable_http"` and connect over a URL — show the app code is unchanged.
3. **Wrap an existing API.** Build a FastMCP server in front of an internal REST API to make it agent-ready org-wide.
4. **Combine with the enterprise copilot** (Project 07): per-user MCP servers with scoped credentials.
5. **Dynamic toolsets.** Reload tools when a server's capabilities change, without restarting the agent.

## 🐛 Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `get_tools()` returns nothing for a server | Server failed to launch (bad command/path) | Run the server standalone / with the Inspector; check `args` and cwd |
| `npx` server hangs on first run | npx downloading the package | Pre-install / pre-warm; pin version with `@x.y.z` |
| `RuntimeError: event loop` | Calling async client from sync code | Use `asyncio.run(...)` / `.ainvoke`; don't mix sync and async |
| Tool name collision | Two servers expose the same name | Namespace tools or disable the duplicate |
| Tool args rejected | Docstring/type hints don't match what the model sent | Tighten type hints; the schema is derived from the signature |
| Filesystem server can't see a file | Server scoped to a different root | Pass the correct root dir in `args`; paths are relative to it |

## 🎯 Key Takeaways

- **MCP decouples tool ownership from tool use.** Servers publish tools; agents consume them through a standard protocol.
- **`FastMCP` + `@mcp.tool()`** turns plain Python functions into MCP tools, schema and all, in a few lines.
- **`MultiServerMCPClient`** connects to many servers (any mix of transports) and yields ordinary LangChain tools — drop them into `create_react_agent` unchanged.
- The app code is **transport-agnostic**: stdio for local, HTTP for networked, same agent.

## 🔗 Related Topics

- [MCP Integration (section)](../09-mcp-integration/) · [MCP Fundamentals](../09-mcp-integration/01-mcp-fundamentals.md)
- [MCP with LangChain/LangGraph](../09-mcp-integration/02-mcp-with-langchain-langgraph.md) · [Building MCP Servers](../09-mcp-integration/03-building-mcp-servers.md)
- [Tools](../03-tools-and-agents/02-tools.md) · [ReAct Agents](../03-tools-and-agents/06-react-agents.md)
- [Project 07 — Enterprise Copilot](./07-enterprise-copilot.md)

## 📚 Interview Notes

- *"What problem does MCP solve?"* — It standardizes how agents discover and call tools/data, so a tool written once is reusable across any MCP-aware client — no per-integration glue.
- *"FastMCP vs. a LangChain `@tool`?"* — `@tool` defines a tool *inside* your app; FastMCP publishes a tool as a *standalone server* that any MCP client (including non-LangChain ones) can consume.
- *"stdio vs. HTTP transport?"* — stdio for co-located/local servers spawned as subprocesses; HTTP for shared, independently-scaled, networked servers (needs auth).
