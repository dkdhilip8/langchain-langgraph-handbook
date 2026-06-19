# 09 · MCP Integration

> **Section goal:** Stop hand-writing a bespoke integration for every tool and data source your agents touch. Learn the **Model Context Protocol (MCP)** — the open standard that lets *any* agent talk to *any* tool server — and wire it into LangChain/LangGraph in both directions: **consuming** MCP servers from your agents, and **building** your own.
>
> **Prerequisites:** [03 · Tools & Agents](../03-tools-and-agents/README.md) (tool calling, `@tool`, `create_react_agent`) and a working knowledge of [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md). A peek at [00 · Foundations](../00-foundations/README.md) helps.

---

## 🧠 Why MCP Matters

Before MCP, connecting an agent to the outside world was an **N × M integration problem**: every agent framework needed custom glue for every tool, database, and SaaS API — and that glue was rewritten in each codebase, in each language, by each team. Want your LangGraph agent, your IDE assistant, and your chatbot to all reach the same internal Jira? That's three separate integrations of the same thing.

**MCP is "USB-C for tools."** It defines one standard wire protocol so that a *tool/data provider* (an **MCP server**) and a *tool consumer* (an **MCP client**, embedded in your agent **host**) can be built independently and still plug together. Write a Postgres server once, and *every* MCP-capable agent — Claude Desktop, your LangGraph app, a coworker's coding assistant — can use it without knowing how it was built. This decouples tools from agents and unlocks an **ecosystem of reusable servers** (filesystem, GitHub, Slack, Sentry, browser automation, your own internal systems) that you compose rather than re-implement. For LangChain/LangGraph specifically, the [`langchain-mcp-adapters`](https://github.com/langchain-ai/langchain-mcp-adapters) package turns any MCP server's tools into ordinary LangChain `BaseTool`s — so MCP becomes *just another source of tools* for the agents you already know how to build.

---

## 🗺️ The MCP Architecture at a Glance

```mermaid
flowchart LR
    subgraph HOST["🧠 Host application (your LangGraph agent / Claude Desktop / IDE)"]
        LLM["LLM + agent loop"]
        C1["MCP Client A"]
        C2["MCP Client B"]
        C3["MCP Client C"]
        LLM --- C1
        LLM --- C2
        LLM --- C3
    end

    C1 -->|"stdio (local subprocess)"| S1["📁 Filesystem<br/>MCP Server"]
    C2 -->|"streamable HTTP"| S2["🐙 GitHub<br/>MCP Server"]
    C3 -->|"streamable HTTP"| S3["🏢 Your internal<br/>Jira MCP Server"]

    S1 --- D1["local files"]
    S2 --- D2["GitHub API"]
    S3 --- D3["Jira API + DB"]

    classDef host fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef client fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef server fill:#dcfce7,stroke:#15803d,color:#000
    classDef data fill:#fef3c7,stroke:#b45309,color:#000
    class LLM host
    class C1,C2,C3 client
    class S1,S2,S3 server
    class D1,D2,D3 data
```
*Notice the **1 client ↔ 1 server** rule: the host spins up one client per server it connects to. The host owns the LLM and the agent loop; each server owns one capability domain and its own auth. Swap, add, or remove a server without touching the others — that's the decoupling MCP buys you.*

The three roles to keep straight:

| Role | What it is | In this section |
|---|---|---|
| **Host** | The app the user interacts with; owns the LLM and orchestration | Your LangGraph agent / `create_react_agent` |
| **Client** | A connector inside the host; maintains a **1:1** session with one server | Managed for you by `MultiServerMCPClient` |
| **Server** | A separate process exposing **tools / resources / prompts** | Existing servers, or one you build with `FastMCP` |

---

## 📁 Files in This Section

| # | File | One-liner |
|---|------|-----------|
| 01 | [MCP Fundamentals](./01-mcp-fundamentals.md) | What MCP *is* and the N×M problem it kills. The host/client/server architecture, the **three primitives** (tools, resources, prompts), **transports** (stdio vs streamable HTTP/SSE), the **JSON-RPC** message flow, capability negotiation, and how MCP relates to LangChain tools. Diagrams: architecture, `initialize→list→call` sequence, primitives map. |
| 02 | [MCP with LangChain & LangGraph](./02-mcp-with-langchain-langgraph.md) | **Consume** MCP servers from your agents: install `langchain-mcp-adapters`, use `MultiServerMCPClient` to connect to one or many servers (mixing stdio + HTTP), turn MCP tools into LangChain `BaseTool`s with `get_tools` / `load_mcp_tools`, then drop them into `create_react_agent` or a custom graph. Auth, sessions, lifecycles, and mixing MCP with native tools. Full runnable example. |
| 03 | [Building MCP Servers](./03-building-mcp-servers.md) | **Build** your own server with `FastMCP`: `@mcp.tool`, `@mcp.resource`, `@mcp.prompt`; run it over stdio and streamable HTTP; test it; connect it back to a LangGraph agent via the adapters; then packaging, deployment, and security (auth, input validation, least privilege). Full runnable server + client. |

---

## 📖 Recommended Reading Order

```mermaid
flowchart LR
    A["01 · Fundamentals<br/>🟡 the protocol & mental model"] --> B["02 · Consume in LangGraph<br/>🟡 client side, adapters"]
    B --> C["03 · Build servers<br/>🔴 server side, FastMCP"]
    C --> P["🏗️ Project 08<br/>MCP-enabled application"]

    classDef yellow fill:#fef3c7,stroke:#b45309,color:#000
    classDef red fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef proj fill:#dcfce7,stroke:#15803d,color:#000
    class A,B yellow
    class C red
    class P proj
```

1. **Read 01 first, always.** The protocol vocabulary (host/client/server, tools/resources/prompts, stdio/HTTP, JSON-RPC) is used in both later files.
2. **Read 02 to *use* the ecosystem today** — most engineers spend 90% of their MCP time here, consuming existing servers.
3. **Read 03 when you need to *expose* your own systems** as reusable servers, or to truly understand what's happening on the other end of the wire.
4. **Then build** the capstone: [Project 08 · MCP-enabled application](../12-projects/08-mcp-enabled-application.md).

> 💡 **Throughout this section** we favor Anthropic Claude and OpenAI in examples, but every pattern is provider-agnostic — MCP is *model-agnostic by design*. Use a model that exists in *your* account.

---

## ✅ What You'll Be Able To Do After This Section

- Explain MCP from first principles — the N×M problem, the host/client/server roles, and the three primitives — and say *why* it's an open standard rather than a LangChain feature.
- Connect a LangGraph agent to **one or many** MCP servers at once, mixing **stdio** (local) and **streamable HTTP** (remote) transports, with auth.
- Convert MCP tools into LangChain `BaseTool`s and combine them seamlessly with your **native** `@tool`s.
- Build a production-shaped MCP server with `FastMCP` exposing tools, resources, and prompts, and serve it over both transports.
- Reason about MCP **security** (auth, validation, least privilege, prompt-injection via tool results) and **deployment** topology.

---

## 🔗 Where This Fits

- ← **[03 · Tools & Agents](../03-tools-and-agents/README.md)** — MCP tools become LangChain tools; everything you learned about `bind_tools` and `create_react_agent` applies unchanged.
- ← **[06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md)** / **[07 · LangGraph Advanced](../07-langgraph-advanced/README.md)** — plug MCP tools into custom graphs and `ToolNode`.
- → **[08 · Multi-Agent Systems](../08-multi-agent-systems/README.md)** — give specialized agents shared, governed tool access via MCP servers.
- → **[10 · Observability & Evaluation](../10-observability-and-evaluation/README.md)** — trace MCP tool calls just like native ones.
- → **[11 · Security Best Practices](../11-production/05-security-best-practices.md)** — harden the servers you expose.
- 🏗️ Capstone: **[Project 08 · MCP-enabled application](../12-projects/08-mcp-enabled-application.md)**.
