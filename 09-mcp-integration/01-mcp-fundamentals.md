# MCP Fundamentals

> **Level:** 🟡 Intermediate
> **Section:** 09-mcp-integration · **Prerequisites:** [03 · Tool Calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md), [03 · Tools](../03-tools-and-agents/02-tools.md), [00 · LLM App Fundamentals](../00-foundations/01-llm-application-fundamentals.md)
> **You'll be able to:** explain what MCP is and the problem it solves, name and use the vocabulary (host/client/server, tools/resources/prompts, stdio/HTTP, JSON-RPC), and relate MCP to LangChain tools.

## 📌 What You'll Learn
- The **N × M integration problem** MCP was created to kill, and why it's an *open standard* rather than a framework feature.
- The **architecture**: host, client, server — and the strict **1 client ↔ 1 server** relationship.
- The **three primitives** — **tools**, **resources**, **prompts** — and who controls each.
- **Transports**: **stdio** for local processes, **streamable HTTP (+ SSE)** for remote servers — and when to use which.
- The **JSON-RPC** message flow: `initialize` → capability negotiation → `tools/list` → `tools/call`.
- Exactly **how MCP relates to LangChain tools** (and why an MCP tool is *almost* a LangChain tool already).

---

## 🧠 Intuition First (Why This Exists)

Picture the world *before* a universal connector. Every phone, camera, and laptop had its own charger; every printer needed its own cable. Adding a new device meant hunting for yet another proprietary plug. Then **USB-C** arrived: one connector, one protocol, and suddenly any device could talk to any peripheral.

Agents had the same mess. An LLM is a brilliant text predictor with **no senses and no hands** (see [why tools exist](../03-tools-and-agents/04-agents.md)). To make it useful you bolt on tools — a web search, a database query, a GitHub call. But until MCP, *each* of those integrations was written **bespoke, per framework, per language, per app**:

```mermaid
flowchart LR
    subgraph BEFORE["❌ Before MCP — N×M bespoke glue"]
        A1["Claude Desktop"] --- T1["GitHub glue"]
        A1 --- T2["Postgres glue"]
        A2["LangGraph app"] --- T3["GitHub glue (again)"]
        A2 --- T4["Postgres glue (again)"]
        A3["IDE assistant"] --- T5["GitHub glue (again!)"]
        A3 --- T6["Postgres glue (again!)"]
    end

    classDef app fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef glue fill:#fee2e2,stroke:#b91c1c,color:#000
    class A1,A2,A3 app
    class T1,T2,T3,T4,T5,T6 glue
```
*Notice the duplication: 3 apps × 2 systems = **6** integrations, and each is rewritten when a 4th app appears. This is the N×M problem — effort grows with the **product** of agents and tools.*

**MCP (Model Context Protocol)** is an **open standard** (introduced by Anthropic, late 2024, now with broad multi-vendor adoption) that collapses N×M into **N + M**. You build each tool provider **once** as an **MCP server**, and each agent embeds an **MCP client** **once**. Any client can use any server:

```mermaid
flowchart LR
    subgraph AFTER["✅ With MCP — N+M reusable servers"]
        A1["Claude Desktop<br/>(client)"]
        A2["LangGraph app<br/>(client)"]
        A3["IDE assistant<br/>(client)"]
        S1["GitHub MCP server<br/>(built once)"]
        S2["Postgres MCP server<br/>(built once)"]
        A1 --> S1
        A1 --> S2
        A2 --> S1
        A2 --> S2
        A3 --> S1
        A3 --> S2
    end

    classDef app fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef server fill:#dcfce7,stroke:#15803d,color:#000
    class A1,A2,A3 app
    class S1,S2 server
```
*Notice: 3 + 2 = **5** components, and adding a 4th app adds **zero** new integrations — it just connects to the servers that already exist. The cost flips from a product to a sum.*

> 🧠 **The one-line mental model.** *MCP is USB-C for AI tools and context.* A server is a peripheral that exposes capabilities through a standard port; a client is the cable; the host is the device that uses them. Build the peripheral once; plug it into anything.

### Why "open standard" is the whole point

This is **not** a LangChain feature, and that's deliberate. Because MCP is a vendor-neutral spec (a wire protocol over JSON-RPC), the *same* server you write works with Claude Desktop, Cursor, OpenAI's Agents SDK, a raw Python client, **and** your LangGraph app. The value compounds with the **ecosystem**: hundreds of community and vendor servers (filesystem, Slack, Sentry, Google Drive, Stripe, browser automation, Kubernetes…) already exist. LangChain's role is simply to provide an **adapter** ([file 02](./02-mcp-with-langchain-langgraph.md)) that lets your agents *consume* that ecosystem — and `FastMCP` ([file 03](./03-building-mcp-servers.md)) lets you *contribute* to it.

---

## 🏗️ Mental Model — Host, Client, Server

Three roles, with a precise relationship between them:

```mermaid
flowchart TB
    subgraph HOST["🧠 HOST — the application the user talks to"]
        direction LR
        ORCH["LLM + agent/orchestration loop"]
        CA["MCP Client A"]
        CB["MCP Client B"]
        ORCH --- CA
        ORCH --- CB
    end

    CA <-->|"JSON-RPC over a transport<br/>(1:1 session)"| SA["MCP Server A<br/>📁 filesystem"]
    CB <-->|"JSON-RPC over a transport<br/>(1:1 session)"| SB["MCP Server B<br/>🐙 GitHub"]

    SA --- EA[("local files")]
    SB --- EB[("GitHub API")]

    classDef host fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef client fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef server fill:#dcfce7,stroke:#15803d,color:#000
    classDef ext fill:#fef3c7,stroke:#b45309,color:#000
    class ORCH host
    class CA,CB client
    class SA,SB server
    class EA,EB ext
```
*Notice the **1 client ↔ 1 server** invariant: the host runs **one client per server**. The host owns the model and decides *what* to do; each client is a dumb, faithful pipe to exactly one server; each server owns one capability domain and **its own authentication and authorization**.*

| Role | Owns | Decides | Analogy |
|---|---|---|---|
| **Host** | The LLM, the conversation, the agent loop, the user's trust | *Which* servers to connect to, *whether* to run a tool | The computer |
| **Client** | One transport connection + session state to one server | Nothing — it relays JSON-RPC faithfully | The USB-C cable |
| **Server** | A set of capabilities + the auth/data behind them | *What* it exposes and how to execute it | The peripheral |

> 🧠 **Why split client from host?** Isolation and trust. A misbehaving server can only ever speak to its own client, never reach into the host's model or another server's data. The host stays the single place that enforces user consent ("allow this tool to run?").

---

## ⚙️ How It Works

### The three primitives

Every MCP server exposes capabilities as some mix of **three primitives**. The distinction is *who is in control* of using them — a subtlety that matters for safety and UX:

```mermaid
flowchart TD
    SRV["MCP Server"] --> TOOLS["🔧 Tools<br/><b>model-controlled</b>"]
    SRV --> RES["📄 Resources<br/><b>app-controlled</b>"]
    SRV --> PR["💬 Prompts<br/><b>user-controlled</b>"]

    TOOLS --> TD["Functions the LLM can <i>call</i><br/>to take action / fetch data.<br/>e.g. create_issue(), run_query()<br/>↔ like a POST endpoint"]
    RES --> RD["Read-only data the app loads<br/>into context.<br/>e.g. file://…, db://schema<br/>↔ like a GET endpoint"]
    PR --> PD["Reusable, parameterized prompt<br/>templates the user invokes.<br/>e.g. /summarize, /code_review<br/>↔ like a saved query / slash command"]

    classDef srv fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef tool fill:#dcfce7,stroke:#15803d,color:#000
    classDef res fill:#fef3c7,stroke:#b45309,color:#000
    classDef prm fill:#ede9fe,stroke:#6d28d9,color:#000
    class SRV srv
    class TOOLS,TD tool
    class RES,RD res
    class PR,PD prm
```
*Notice the control axis. **Tools** are chosen by the **model** (it decides to call `create_issue`). **Resources** are pulled by the **application** (your host decides to load a file into context). **Prompts** are triggered by the **user** (they pick a `/code_review` template). Conflating them is the most common conceptual mistake.*

| Primitive | Controlled by | HTTP analogy | Side effects? | Typical use |
|---|---|---|---|---|
| **Tools** | The **model** (LLM picks them) | `POST` | Yes — actions | `search_web`, `create_ticket`, `run_sql` |
| **Resources** | The **app/host** | `GET` | No — read-only | file contents, DB schema, a config blob |
| **Prompts** | The **user** | A saved query / slash command | No | `/summarize`, `/code_review`, guided workflows |

> 🐛 **The 90% reality for LangChain users.** In practice, the overwhelming majority of MCP value you'll consume is **tools**, because tools map directly onto LangChain's tool-calling agent loop. Resources and prompts are real and useful (file 02 shows `get_resources`/`get_prompt`), but if you only ever use MCP tools you'll still capture most of the benefit. We lead with tools for that reason — and revisit resources/prompts when building servers in [file 03](./03-building-mcp-servers.md).

### Transports — stdio vs streamable HTTP

A transport is just *how the bytes move* between client and server. MCP standardizes two:

```mermaid
flowchart LR
    subgraph LOCAL["stdio — local"]
        HC1["Host + Client"] -->|"writes JSON-RPC to stdin"| SP["Server subprocess"]
        SP -->|"writes JSON-RPC to stdout"| HC1
    end

    subgraph REMOTE["streamable HTTP — remote"]
        HC2["Host + Client"] -->|"HTTP POST (JSON-RPC)"| EP["Server endpoint /mcp"]
        EP -. "SSE stream for server→client msgs" .-> HC2
    end

    classDef l fill:#dcfce7,stroke:#15803d,color:#000
    classDef r fill:#dbeafe,stroke:#1d4ed8,color:#000
    class HC1,SP l
    class HC2,EP r
```
*Notice: **stdio** launches the server as a **child process** and talks over its stdin/stdout pipes — zero network, zero ports. **Streamable HTTP** talks to a server **over the network** at an endpoint (default path `/mcp`), using HTTP POST for requests and an optional Server-Sent Events (SSE) stream for server-initiated messages.*

| | **stdio** | **streamable HTTP** (+ SSE) |
|---|---|---|
| **Where the server runs** | Same machine, as a subprocess of the host | Anywhere reachable over HTTP(S) |
| **Setup** | Host spawns it via a `command` + `args` | Host points at a `url` |
| **Auth** | Implicit (same machine / OS user) | Real auth — headers, bearer tokens, OAuth |
| **Scaling** | One subprocess per client | Many clients → one (load-balanced) service |
| **Best for** | Local dev tools, filesystem, CLIs, desktop apps | Production, shared/team servers, SaaS integrations |
| **Network exposure** | None | Yes — must be secured |

> 🧠 **Rule of thumb.** **stdio = local & private** (the server lives and dies with your process). **streamable HTTP = remote & shared** (the server is a long-lived service many agents call). A legacy **HTTP+SSE** transport also exists from earlier in MCP's life; **streamable HTTP is the current recommendation** for remote servers — prefer it for anything new.

### The wire: JSON-RPC and the connection handshake

Under both transports, the messages are **JSON-RPC 2.0** — a tiny, language-neutral request/response format (`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{…}}`). The lifecycle is the same regardless of transport:

```mermaid
sequenceDiagram
    autonumber
    participant H as Host
    participant C as MCP Client
    participant S as MCP Server

    Note over H,S: 1️⃣ Connection + capability negotiation
    H->>C: connect to server
    C->>S: initialize (protocol version, client capabilities)
    S-->>C: initialize result (server capabilities: tools? resources? prompts?)
    C->>S: notifications/initialized
    Note over C,S: ✅ Session established — both sides know what the other supports

    Note over H,S: 2️⃣ Discovery — "what can you do?"
    C->>S: tools/list
    S-->>C: [ {name, description, inputSchema (JSON Schema)} , ... ]
    Note over C: (optionally) resources/list, prompts/list

    Note over H,S: 3️⃣ Use — happens repeatedly during the agent loop
    H->>C: call tool "search_web" with {query:"..."}
    C->>S: tools/call (name="search_web", arguments={...})
    S-->>C: result content (text / structured / error)
    C-->>H: tool result
```
*Notice the three phases. **Initialize** is a one-time handshake where both sides advertise capabilities (the server says "I have tools and resources, no prompts"; the client says "I support sampling"). **Discovery** (`tools/list`) returns each tool's name, description, and a **JSON Schema** for its arguments. **Use** (`tools/call`) is the part that fires over and over inside the agent loop.*

**Why capability negotiation matters:** the client never assumes. It asks `initialize` and the server *declares* which primitives it offers and which protocol features it supports. This is how MCP stays forward-compatible — a newer client can talk to an older server because each only uses what the other advertised.

> 🐛 **The schema is the contract.** That `inputSchema` (JSON Schema) returned by `tools/list` is *exactly* what makes an MCP tool usable by an LLM — it's the machine-readable description of the arguments. Hold this thought; it's the bridge to LangChain.

### How MCP relates to LangChain tools

Here is the crux for this handbook. Recall from [03 · Tools](../03-tools-and-agents/02-tools.md) that a LangChain tool is essentially **`{ name, description, args schema, a function to call }`** — and the model only ever sees the name, description, and schema (the docstring + type hints *are* the API the model reads).

Now look at what `tools/list` returns from an MCP server: **`{ name, description, inputSchema }`** — and `tools/call` is the "function to call." **These are the same four things.** An MCP tool is a LangChain tool that happens to live in another process and is reached over JSON-RPC.

```mermaid
flowchart LR
    subgraph MCP["MCP tool (over the wire)"]
        M1["name"]
        M2["description"]
        M3["inputSchema (JSON Schema)"]
        M4["tools/call → result"]
    end

    ADP["langchain-mcp-adapters<br/>load_mcp_tools / get_tools"]

    subgraph LC["LangChain BaseTool"]
        L1["name"]
        L2["description"]
        L3["args_schema"]
        L4["_arun() → invokes tools/call"]
    end

    M1 --> ADP --> L1
    M2 --> ADP --> L2
    M3 --> ADP --> L3
    M4 --> ADP --> L4

    LC --> AGENT["create_react_agent / bind_tools<br/>(unchanged — it can't tell the difference)"]

    classDef mcp fill:#dcfce7,stroke:#15803d,color:#000
    classDef adp fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef lc fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef agent fill:#fef3c7,stroke:#b45309,color:#000
    class M1,M2,M3,M4 mcp
    class ADP adp
    class L1,L2,L3,L4 lc
    class AGENT agent
```
*Notice the adapter is a near-mechanical **field mapping**. Once an MCP tool is wrapped as a `BaseTool`, your agent code is **identical** to [everything in section 03](../03-tools-and-agents/README.md) — `bind_tools`, `ToolNode`, `create_react_agent` all work, oblivious to the fact that the tool's body is a remote JSON-RPC call.* That mapping is the entire job of `langchain-mcp-adapters`, which [file 02](./02-mcp-with-langchain-langgraph.md) covers in depth.

---

## 💻 A First Taste (conceptual)

You don't write JSON-RPC by hand — both the client SDK and the LangChain adapter do it for you. But seeing the **shape** of a `tools/list` response cements why the adapter mapping is so direct:

```jsonc
// Server's response to a `tools/list` request (abbreviated)
{
  "tools": [
    {
      "name": "get_weather",
      "description": "Get the current weather for a city.",
      "inputSchema": {                       // <-- this becomes args_schema
        "type": "object",
        "properties": {
          "city": { "type": "string", "description": "City name" }
        },
        "required": ["city"]
      }
    }
  ]
}
```

```jsonc
// A `tools/call` request and its result
// → request
{ "jsonrpc": "2.0", "id": 7, "method": "tools/call",
  "params": { "name": "get_weather", "arguments": { "city": "Paris" } } }
// ← result
{ "jsonrpc": "2.0", "id": 7,
  "result": { "content": [ { "type": "text", "text": "Paris: 18°C, light rain" } ],
              "isError": false } }
```

The Python client that produces these calls looks like this (full runnable versions are in [file 03](./03-building-mcp-servers.md)):

```python
# Raw MCP Python SDK client over stdio — the adapter wraps exactly this.
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server_params = StdioServerParameters(command="python", args=["weather_server.py"])

async with stdio_client(server_params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()                      # 1️⃣ handshake
        listed = await session.list_tools()             # 2️⃣ discovery
        print([t.name for t in listed.tools])           # -> ['get_weather']
        result = await session.call_tool(               # 3️⃣ use
            "get_weather", arguments={"city": "Paris"}
        )
        print(result.content[0].text)                   # -> "Paris: 18°C, light rain"
```

> 💡 You will almost never write this loop directly when using LangChain — `MultiServerMCPClient.get_tools()` ([file 02](./02-mcp-with-langchain-langgraph.md)) does the `initialize` + `list_tools` + per-call `call_tool` for you and hands back `BaseTool`s. We show it here so the abstraction isn't magic.

---

## 🌍 Real-World Connection

A platform team at a mid-size company exposes its internal systems — Jira, the data warehouse, the feature-flag service — as **three streamable-HTTP MCP servers**, each with its own OAuth and least-privilege scopes. Now *every* internal agent (the support copilot, the analytics assistant, the on-call bot) connects to the same governed servers instead of each team re-implementing a Jira client with its own credentials sprawl. When security rotates a token or adds an audit log, they do it **once, in the server** — every agent benefits, and no agent ever sees the raw Jira credentials. That's the organizational payoff of the N+M shape: tools become a **shared, governed platform capability**, not per-app glue. (We build toward exactly this in [Project 08](../12-projects/08-mcp-enabled-application.md).)

---

## ✅ Best Practices
- **Learn the vocabulary precisely.** Host/client/server and tools/resources/prompts are used constantly; muddling them leads to security and design mistakes.
- **Default to consuming existing servers** before building your own — the ecosystem is large ([file 02](./02-mcp-with-langchain-langgraph.md)).
- **Pick the transport by locality:** stdio for local/private, streamable HTTP for remote/shared.
- **Treat the tool `description` + `inputSchema` as the product.** Just like native tools, that text is the API the model reads — make it crisp ([03 · Tools](../03-tools-and-agents/02-tools.md)).
- **Respect the control axis:** model-controlled (tools) vs app-controlled (resources) vs user-controlled (prompts).

## ❌ Anti-Patterns
- ❌ **Thinking MCP is "a LangChain thing."** It's a vendor-neutral standard; LangChain merely adapts it. Treating it as proprietary defeats the ecosystem benefit.
- ❌ **Modeling read-only data as a tool with side-effect-y phrasing** (or an action as a resource). Use the primitive that matches the control model.
- ❌ **Exposing one giant server with 50 unrelated tools.** Servers should be cohesive capability domains; sprawling servers confuse the model and complicate auth.
- ❌ **Using stdio for a multi-user production service** (it's one subprocess per client) — or exposing a streamable-HTTP server with no auth.
- ❌ **Hand-writing JSON-RPC** when an SDK/adapter exists.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "I connected but see no tools" | Server exposes only resources/prompts, or `initialize` failed | Check the `initialize` result's advertised capabilities; call `tools/list` explicitly |
| Model never calls the MCP tool | Vague `description`/schema (model can't tell when to use it) | Improve the tool's description and arg schema on the **server** ([03 · Tools](../03-tools-and-agents/02-tools.md)) |
| Works locally, fails when "deployed" | Used stdio but the server isn't on the same host | Switch to streamable HTTP with a reachable `url` |
| Remote server returns 401/403 | Missing/wrong auth headers | Pass `headers`/`auth` on the client ([file 02](./02-mcp-with-langchain-langgraph.md)) |
| Confusing resources with tools | Mixed up the control model | Resources are app-pulled read-only data; tools are model-called actions |
| Old client can't use new server feature | Capability not negotiated | Both sides only use what `initialize` advertised — upgrade the lagging side |

---

## 🛠️ Exercise / Mini-Challenge

1. **Classify primitives.** For each, decide tool / resource / prompt and justify via the *control axis*: (a) "fetch the contents of `config.yaml`", (b) "open a pull request", (c) "a `/triage-bug` template that walks the model through reproducing and labeling an issue", (d) "the schema of the `orders` table", (e) "send a Slack message".
2. **Pick the transport.** For each, choose stdio or streamable HTTP and say why: (a) a personal CLI that reads your local git repo; (b) a company-wide Jira integration used by five agents; (c) a desktop note-taking app's local file access.
3. **Trace the handshake.** Without looking, list the four JSON-RPC interactions (in order) from connecting to calling a tool, and say which phase each belongs to.

<details>
<summary>💡 Solution sketch</summary>

1. (a) **resource** — read-only data, app-pulled. (b) **tool** — an action, model-called, has side effects. (c) **prompt** — user-invoked reusable template. (d) **resource** — read-only schema. (e) **tool** — action with side effects.
2. (a) **stdio** — local, private, single user, no network needed. (b) **streamable HTTP** — shared, remote, needs real auth and scaling. (c) **stdio** — local subprocess of the desktop app.
3. `initialize` (negotiation) → `notifications/initialized` (negotiation) → `tools/list` (discovery) → `tools/call` (use). The first two establish the session; the third discovers; the fourth uses.
</details>

---

## 🎯 Key Takeaways
- **MCP is an open standard that turns N×M bespoke integrations into N+M reusable components** — "USB-C for AI tools and context."
- **Three roles:** the **host** owns the LLM and loop; each **client** is a 1:1 pipe to one **server**; each server owns one capability domain and its own auth.
- **Three primitives, by control:** **tools** (model-controlled actions), **resources** (app-controlled read-only data), **prompts** (user-controlled templates). For LangChain, **tools** carry ~90% of the value.
- **Two transports:** **stdio** (local subprocess, private) and **streamable HTTP** (remote, authenticated, scalable).
- The wire is **JSON-RPC**, with an `initialize` → `tools/list` → `tools/call` lifecycle and explicit **capability negotiation**.
- An MCP tool is **already** a LangChain tool in disguise (`name` + `description` + `inputSchema` + a callable) — `langchain-mcp-adapters` performs the mechanical mapping ([file 02](./02-mcp-with-langchain-langgraph.md)).

## 🔗 Related Topics
- → [02 · MCP with LangChain & LangGraph](./02-mcp-with-langchain-langgraph.md) — consume servers from your agents.
- → [03 · Building MCP Servers](./03-building-mcp-servers.md) — build your own with `FastMCP`.
- ← [03 · Tools](../03-tools-and-agents/02-tools.md) · [03 · Tool Calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md) — what a LangChain tool is and how the model calls it.
- ← [00 · LLM App Fundamentals](../00-foundations/01-llm-application-fundamentals.md) — why an LLM needs tools at all.
- → [11 · Security Best Practices](../11-production/05-security-best-practices.md) — securing servers you expose.
- 🏗️ [Project 08 · MCP-enabled application](../12-projects/08-mcp-enabled-application.md).

## 📚 Interview Notes / Further Reading
- **Q: What problem does MCP solve?** *The N×M integration problem: without a standard, every agent needs custom glue for every tool, rewritten per framework/app. MCP defines one open protocol so tool providers (servers) and consumers (clients) are built once and plug together — turning N×M into N+M.*
- **Q: Describe the architecture.** *A host application embeds one MCP client per server; each client maintains a 1:1 session with a server over a transport. The host owns the LLM and orchestration; servers own capabilities and their own auth.*
- **Q: Name the three primitives and who controls them.** *Tools (model-controlled actions, like POST), resources (app-controlled read-only data, like GET), prompts (user-controlled reusable templates).*
- **Q: stdio vs streamable HTTP?** *stdio runs the server as a local subprocess over stdin/stdout — private, no network, one process per client; ideal for local/desktop tools. Streamable HTTP serves the server over the network (default path `/mcp`, POST + optional SSE) with real auth and scaling; ideal for remote/shared production servers.*
- **Q: What's on the wire, and what's the lifecycle?** *JSON-RPC 2.0. Lifecycle: `initialize` (capability negotiation) → `notifications/initialized` → `tools/list` (discovery) → `tools/call` (use, repeated).*
- **Q: How does MCP relate to LangChain tools?** *An MCP tool exposes name + description + JSON-Schema input + a callable (`tools/call`) — the same shape as a LangChain `BaseTool`. `langchain-mcp-adapters` maps the fields so MCP tools drop into `bind_tools`/`create_react_agent` unchanged.*
- Official spec & docs: [modelcontextprotocol.io](https://modelcontextprotocol.io/) · [MCP specification](https://modelcontextprotocol.io/specification) · [LangChain MCP guide](https://docs.langchain.com/oss/python/langchain/mcp).
