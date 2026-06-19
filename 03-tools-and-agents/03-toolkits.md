# Toolkits

> **Level:** 🟢 Beginner → 🟡 Intermediate
> **Section:** 03-tools-and-agents · **Prerequisites:** [02 · Tools](./02-tools.md), [01 · Tool Calling](./01-tool-calling-and-function-calling.md)
> **You'll be able to:** group related tools into a coherent toolkit, wire in built-ins like the SQL toolkit, and build your own toolkit class.

## 📌 What You'll Learn
- What a **toolkit** is — and why "a bundle of related tools" is more than just a Python list.
- Built-in toolkits: **SQL**, **filesystem**, **requests**, and others, plus what each exposes.
- How a toolkit exposes a whole *subsystem* (a database, a file tree) as a coherent set of tools.
- How to build a **custom toolkit class** that packages your own tools with shared configuration.

---

## 🧠 Intuition First (Why This Exists)

Once you've written a few [tools](./02-tools.md), a pattern appears: tools come in **families**. To "use a SQL database," a model doesn't need one tool — it needs *four*, and they must agree on the same connection: list the tables, read a table's schema, run a query, and sanity-check a query before running it. To "work with the filesystem," it needs read, write, list, move, search — all rooted at the same directory.

A **toolkit** is the object that packages such a family together. Think of it as the difference between a drawer of loose screwdrivers and a labeled, fitted tool roll: same tools, but now they travel together, share context, and you grab the whole set in one motion.

> 🧠 **The analogy.** A single tool is one app on your phone. A toolkit is an *app suite* — Google Workspace, say — where Docs, Sheets, and Drive share your login and your files. You don't configure each app's account separately; you sign into the suite once and every app inherits it. A toolkit does the same for tools: configure the connection/credentials **once**, and `get_tools()` hands you a ready-to-bind family that all share it.

Concretely, a toolkit solves three problems that a bare list of tools does not:
1. **Shared configuration.** The DB connection, the root directory, the API client — set once, injected into every tool in the family.
2. **Curation.** A vetted, *coherent* set that's known to work together (and not overwhelm the model with near-duplicates).
3. **Discoverability & reuse.** `SQLDatabaseToolkit(db=...).get_tools()` is a one-liner that drops a whole capability into any agent.

---

## 🏗️ Mental Model

```mermaid
flowchart TD
    subgraph TK["🧰 Toolkit (shared config inside)"]
        cfg["shared resource:<br/>DB connection / root dir / API client"]
        t1["tool A"]
        t2["tool B"]
        t3["tool C"]
        cfg -.injected into.-> t1
        cfg -.injected into.-> t2
        cfg -.injected into.-> t3
    end
    TK -->|".get_tools() → list[BaseTool]"| L["[t1, t2, t3]"]
    L -->|bind_tools / pass to agent| AG["🤖 Agent"]

    classDef tk fill:#dcfce7,stroke:#15803d,color:#000
    classDef agent fill:#fef3c7,stroke:#b45309,color:#000
    class cfg,t1,t2,t3 tk
    class AG agent
```
*Notice the one shared resource at the top fanning into every tool, and the single `get_tools()` exit. The agent just sees a flat list — but every tool in it already knows how to reach the same database/directory/client.*

The contract is tiny. Every toolkit subclasses `BaseToolkit` and implements one method:

```python
class SomeToolkit(BaseToolkit):
    def get_tools(self) -> list[BaseTool]:
        ...   # return the family, each wired to this toolkit's shared config
```

That's the whole interface. A toolkit is "an object that knows how to produce a coherent list of tools." Everything else — the connection, the credentials, the helpers — is implementation detail hidden behind `get_tools()`.

---

## ⚙️ How It Works — Built-in Toolkits

LangChain ships many toolkits (mostly in `langchain_community`). A representative sample:

| Toolkit | Wraps | Tools it exposes (roughly) |
|---|---|---|
| `SQLDatabaseToolkit` | a `SQLDatabase` connection | list tables, get schema, run query, query-checker |
| `FileManagementToolkit` | a root directory | read, write, list, copy, move, delete, search files |
| `RequestsToolkit` | an HTTP wrapper | GET / POST / PATCH / PUT / DELETE requests |
| `JsonToolkit` | a JSON spec | list keys, get value at a path |
| Gmail / Slack / GitHub / Jira toolkits | a service API client | send/read messages, create issues, etc. |

> 🐛 **Most live in `langchain_community` and need an extra install + credentials.** E.g. the Gmail toolkit needs `langchain-google-community` and OAuth; the SQL toolkit needs `SQLAlchemy` and a DB URL. Import errors here almost always mean "package not installed," not "wrong code."

### The SQL toolkit — a subsystem as a toolset

The SQL toolkit is the canonical example: a *database* (a whole subsystem) exposed as a small, coherent family of tools that a model can drive to answer questions in natural language.

```python
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_anthropic import ChatAnthropic

# 1) Wrap the database. SQLDatabase is the shared resource the toolkit injects
#    into every tool it produces.
db = SQLDatabase.from_uri("sqlite:///chinook.db")   # any SQLAlchemy URL

# 2) Build the toolkit. It needs the db AND a model (the query-checker tool uses
#    an LLM to validate SQL before it runs).
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
toolkit = SQLDatabaseToolkit(db=db, llm=model)

# 3) Pull the coherent family out as a plain list.
tools = toolkit.get_tools()
for t in tools:
    print(t.name, "—", t.description.splitlines()[0])
# sql_db_list_tables — Input is an empty string, output is a comma-separated list of tables.
# sql_db_schema      — Get the schema and sample rows for the given tables.
# sql_db_query       — Execute a SQL query and return the result.
# sql_db_query_checker — Use an LLM to check a query for common mistakes before running it.
```

How a model *uses* this family to answer "How many customers are in Germany?":

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant AG as Agent (LLM)
    participant LT as sql_db_list_tables
    participant SC as sql_db_schema
    participant QC as sql_db_query_checker
    participant Q as sql_db_query
    participant DB as Database

    U->>AG: "How many customers are in Germany?"
    AG->>LT: (list tables)
    LT->>DB: SHOW TABLES
    DB-->>LT: customers, orders, ...
    LT-->>AG: table names
    AG->>SC: schema("customers")
    SC->>DB: describe customers
    DB-->>AG: columns incl. Country
    Note over AG: drafts SQL using the real schema
    AG->>QC: check "SELECT COUNT(*) ... WHERE Country='Germany'"
    QC-->>AG: looks valid
    AG->>Q: run the query
    Q->>DB: SELECT COUNT(*) ...
    DB-->>Q: 11
    Q-->>AG: 11
    AG-->>U: "There are 11 customers in Germany."
```
*Notice the disciplined order: **discover tables → read schema → check → run**. The toolkit makes this safe-by-default workflow available as a unit; the agent's job is just to walk it. A bare `run_query` tool alone would tempt the model to hallucinate column names.*

> 🔒 **Security: scope the DB user.** A SQL agent runs *model-generated* SQL. Connect with a **read-only**, least-privilege account, never an admin one. The toolkit doesn't make `DROP TABLE` safe — your database permissions do. (More in [Security Best Practices](../11-production/05-security-best-practices.md).)

### Using a toolkit with an agent

You rarely bind a toolkit's tools by hand — you hand the list straight to an agent ([06 · ReAct Agents](./06-react-agents.md)):

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(
    model=model,
    tools=toolkit.get_tools(),     # the whole family, in one line
    prompt=(
        "You are a careful SQL analyst. ALWAYS list tables and inspect the "
        "schema before writing a query, and check the query before running it. "
        "Never issue write or DDL statements."
    ),
)
result = agent.invoke({"messages": [("user", "How many customers are in Germany?")]})
print(result["messages"][-1].content)
```

Notice the **prompt does the procedural steering** ("list → inspect → check → run", "no writes") while the **toolkit provides the capabilities**. That division — capabilities from the toolkit, discipline from the prompt — is the whole pattern. (For stricter guarantees than a prompt can give, you graduate to a custom `StateGraph` with dedicated nodes — see [06](./06-react-agents.md).)

### The file-management toolkit (scoped to a directory)

```python
from langchain_community.agent_toolkits import FileManagementToolkit

# root_dir is the shared config: EVERY tool is sandboxed to this directory.
toolkit = FileManagementToolkit(
    root_dir="./workspace",
    selected_tools=["read_file", "write_file", "list_directory"],  # curate the subset!
)
tools = toolkit.get_tools()   # only the three you asked for
```

> ✅ `selected_tools=` is the toolkit doing **curation** for you: expose `read_file`/`list_directory` to a research agent, but withhold `move_file`/`file_delete` from one that shouldn't mutate anything. Fewer, well-chosen tools also = better model routing.

---

## 🧱 Building a Custom Toolkit

When *your* product has a family of related tools sharing config — say an internal "Orders" service — wrap them in a toolkit so any team/agent can drop the whole capability in with one call.

```python
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool, StructuredTool
from langchain_community.agent_toolkits.base import BaseToolkit


# Pretend this is your real service client.
class OrdersClient:
    def __init__(self, base_url: str, api_key: str):
        self.base_url, self.api_key = base_url, api_key
    def get(self, order_id: str) -> dict: return {"id": order_id, "status": "shipped"}
    def cancel(self, order_id: str) -> dict: return {"id": order_id, "status": "cancelled"}
    def list_for(self, customer_id: str) -> list[dict]: return [{"id": "ORD-1"}]


class OrdersToolkit(BaseToolkit):
    """A coherent set of tools for the internal Orders service.

    The whole point: configure the client (base_url + api_key) ONCE here, and
    every tool returned by get_tools() shares it. Callers never touch creds.
    """
    client: OrdersClient
    model_config = {"arbitrary_types_allowed": True}   # allow the non-pydantic client field

    @classmethod
    def from_credentials(cls, base_url: str, api_key: str) -> "OrdersToolkit":
        return cls(client=OrdersClient(base_url, api_key))

    def get_tools(self) -> list[BaseTool]:
        # Build each tool as a closure over self.client so they all share config.
        class GetOrderInput(BaseModel):
            order_id: str = Field(description="Order id, e.g. 'ORD-1029'.")

        class CancelOrderInput(BaseModel):
            order_id: str = Field(description="Order id to cancel.")

        get_order = StructuredTool.from_function(
            func=lambda order_id: self.client.get(order_id),
            name="get_order",
            description="Fetch the current status and details of an order by id.",
            args_schema=GetOrderInput,
        )
        cancel_order = StructuredTool.from_function(
            func=lambda order_id: self.client.cancel(order_id),
            name="cancel_order",
            description="Cancel an order by id. Use only after confirming with the user.",
            args_schema=CancelOrderInput,
        )
        return [get_order, cancel_order]


# Usage — one line to drop the whole capability into an agent:
toolkit = OrdersToolkit.from_credentials(base_url="https://api.internal", api_key="…from env…")
tools = toolkit.get_tools()
# agent = create_react_agent(model, tools=tools, prompt="You help with order management.")
```

```mermaid
flowchart LR
    Creds["base_url + api_key<br/>(from env)"] --> OC["OrdersClient<br/>(shared)"]
    OC --> GT["get_order"]
    OC --> CT["cancel_order"]
    OC --> LT["list_orders"]
    subgraph OrdersToolkit
      OC
      GT
      CT
      LT
    end
    GT & CT & LT -->|get_tools| AG["🤖 Agent"]
    classDef cfg fill:#dbeafe,stroke:#1d4ed8,color:#000
    class OC cfg
```
*Notice the credentials enter **once** and become a single shared `OrdersClient`; every tool closes over it. Rotate the key in one place and the whole family updates.*

> ✅ **When to build a toolkit vs. just a list:** build a toolkit when tools (a) share configuration/credentials, (b) form a *coherent capability* you'll reuse across agents, or (c) need optional curation (`selected_tools`). For three throwaway tools used once, a plain `[tool_a, tool_b]` list is fine — don't over-engineer.

---

## 🌍 Real-World Connection

Internal platform teams ship toolkits the way library teams ship SDKs. A "Billing toolkit," an "Analytics toolkit," a "Support toolkit" — each a vetted family wired to the right service account, with dangerous operations either omitted via `selected_tools` or gated behind [human approval](../05-reasoning-patterns/05-human-in-the-loop.md). An application team then assembles an agent by *composing* toolkits — `billing.get_tools() + support.get_tools()` — instead of re-implementing API calls. This is also the conceptual bridge to **[MCP](../09-mcp-integration/01-mcp-fundamentals.md)**: an MCP server is, in effect, a *remote, language-agnostic toolkit* — a curated set of tools exposed over a standard protocol so any client can mount the whole family at once.

---

## ✅ Best Practices
- **Group by shared resource/credential.** If tools talk to the same DB/API/dir, a toolkit centralizes that config.
- **Curate aggressively.** Use `selected_tools` (or just return fewer tools) to avoid drowning the model and to withhold dangerous operations.
- **Centralize secrets in the toolkit** (`from_credentials(...)`), sourced from env vars — callers never see keys.
- **Document each tool for the model**, same bar as standalone tools — a toolkit is only as good as its members' descriptions.
- **Scope permissions at the resource**, not the prompt (read-only DB user, sandboxed `root_dir`).

## ❌ Anti-Patterns
- ❌ **Dumping 25 tools from five toolkits** into one agent "just in case." Routing accuracy collapses; cost climbs. Compose only what the task needs.
- ❌ **Re-creating the shared client per tool call.** Build it once in the toolkit; reuse it.
- ❌ **Exposing write/DDL/delete tools** to an agent that should only read.
- ❌ **Wrapping a single tool in a toolkit.** A toolkit's value is the *family* + shared config; one tool doesn't need the ceremony.
- ❌ **Trusting the prompt alone for safety** with a powerful toolkit (SQL, filesystem). Enforce limits at the permission/connection layer too.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ImportError` on a toolkit | It lives in `langchain_community` / a provider extra not installed | `pip install langchain-community` (+ the specific provider package) |
| SQL toolkit constructor errors | Missing `llm=` (the query-checker needs a model) | Pass both `db=` and `llm=` |
| Agent runs destructive SQL / file ops | Over-privileged connection; full toolkit exposed | Use a read-only DB user / `selected_tools`; gate writes behind approval |
| Model ignores half the tools | Too many tools, overlapping descriptions | Curate the set; sharpen descriptions; split into task-specific agents |
| Auth errors at tool-call time | Credentials not threaded into the shared client | Construct the client once in the toolkit from env-sourced creds |
| Custom toolkit: "field type not allowed" | Pydantic rejects the non-model client field | Set `model_config = {"arbitrary_types_allowed": True}` |

---

## 🛠️ Exercise / Mini-Challenge

1. **Use a built-in.** Create a SQLite DB (or download Chinook), wrap it in `SQLDatabase`, build a `SQLDatabaseToolkit`, and print every tool's name + first description line. Then pass `get_tools()` to a `create_react_agent` and ask two natural-language questions. Watch (via the message list) the list → schema → check → run sequence.
2. **Build your own.** Create a `WeatherToolkit` that wraps a single shared "client" (fake it) holding an `api_key`, and exposes two tools: `current_weather(city)` and `forecast(city, days)`. Add a `from_api_key(...)` classmethod. Bind `get_tools()` to a model and confirm both tools are callable.
3. **Stretch:** add `selected_tools` support to `WeatherToolkit` so a caller can request only `["current_weather"]`.

<details>
<summary>💡 Hint</summary>

For (2), mirror the `OrdersToolkit` pattern: a tiny client class, a `from_api_key` classmethod, and a `get_tools()` that builds `StructuredTool`s closing over `self.client`. For (3), store an optional `selected_tools: list[str] | None` field and filter the returned list: `return [t for t in all_tools if self.selected_tools is None or t.name in self.selected_tools]`.
</details>

---

## 🎯 Key Takeaways
- A **toolkit** = a curated *family* of related tools sharing configuration, exposed via one method: `get_tools()`.
- Built-ins (**SQL**, **filesystem**, **requests**, Gmail/Slack/…) expose whole subsystems as coherent, safe-by-default toolsets — mostly in `langchain_community`.
- The SQL toolkit's value is the **disciplined workflow** (list → schema → check → run), not just `run_query`.
- Build a **custom toolkit** when tools share credentials/config or form a reusable capability; subclass `BaseToolkit`, centralize the client, return tools from `get_tools()`.
- **Curate and scope** — `selected_tools` plus least-privilege resource permissions; never rely on the prompt alone for safety.

## 🔗 Related Topics
- ← [02 · Tools](./02-tools.md) — the members a toolkit packages.
- → [06 · ReAct Agents](./06-react-agents.md) — hand a toolkit's tools to an agent.
- → [09 · MCP](../09-mcp-integration/01-mcp-fundamentals.md) — toolkits-over-a-protocol, mountable by any client.
- → [02 · Agentic RAG](../02-rag/08-agentic-rag.md) — retrieval exposed as a tool/toolkit.
- → [11 · Security](../11-production/05-security-best-practices.md) — least-privilege for SQL/filesystem toolkits.

## 📚 Interview Notes / Further Reading
- **Q: What's a toolkit and how does it differ from a list of tools?** *A toolkit is a class (subclassing `BaseToolkit`) that produces a coherent family of related tools sharing configuration/credentials, via `get_tools()`. A plain list has no shared config, curation, or reuse story.*
- **Q: Why is the SQL toolkit four tools, not one?** *To make a safe workflow available: discover tables, read schema, validate the query, then run it — so the model writes SQL against the real schema instead of hallucinating columns and blindly executing.*
- **Q: How do you make a SQL agent safe?** *Connect with a read-only least-privilege account, withhold write/DDL tools, and gate anything sensitive behind human approval — permissions at the resource, not just instructions in the prompt.*
- **Q: When would you write a custom toolkit?** *When several tools share credentials/config or form a reusable capability you'll mount in multiple agents, and you want one-line composition plus optional curation.*
- Official docs: [LangChain — Toolkits](https://python.langchain.com/docs/concepts/tools/#toolkits), [SQL Q&A tutorial](https://python.langchain.com/docs/tutorials/sql_qa/).
