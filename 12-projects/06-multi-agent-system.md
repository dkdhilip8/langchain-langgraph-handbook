# Project 06 — A Supervisor-Based Analytics Team

> **Level:** 🔴 Advanced
> **Section:** 12-projects · **Prerequisites:** [Supervisor Patterns](../08-multi-agent-systems/02-supervisor-patterns.md), [Multi-Agent Coordination](../08-multi-agent-systems/05-multi-agent-coordination.md), [State Graphs](../06-langgraph-fundamentals/01-state-graphs.md)
> **You'll be able to:** build a supervisor that routes work to specialist worker agents using `Command(goto=...)` handoffs, where each worker is its own subgraph.

## 📌 What You'll Build

A **"data analytics team"** — a multi-agent system that answers business questions over a database and produces a written report with a chart. One **supervisor** orchestrates four specialists:

| Agent | Job | Tools |
|---|---|---|
| **Planner** | Break the question into an ordered plan | (LLM only) |
| **SQL agent** | Translate intent → SQL, run it, return rows | `run_sql`, `inspect_schema` |
| **Chart agent** | Turn rows into a chart spec / image | `make_chart` |
| **Writer** | Synthesize a narrative answer | (LLM only) |

The supervisor doesn't do the work — it **decides who works next** and hands off control with `Command(goto=...)`. Each worker is implemented as a **prebuilt ReAct subgraph**, so it has its own internal tool-calling loop. This is the canonical, scalable shape for production multi-agent systems: a thin router over autonomous specialists.

Goals:
- A supervisor that emits **dynamic routing decisions** via `Command(goto, update)`.
- **Worker subgraphs** with isolated tool loops and a shared message channel.
- A **shared state** that accumulates artifacts (SQL, rows, chart, draft) across handoffs.
- Clean termination back to the supervisor, then to `END`.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U["User question<br/>'Top 5 products by revenue in Q2, with a chart'"] --> S{"Supervisor<br/>(router LLM)"}
    S -- "goto: planner" --> P["Planner agent"]
    P -- "Command(goto: supervisor)" --> S
    S -- "goto: sql" --> SQL["SQL agent<br/>(ReAct subgraph)"]
    SQL -- "rows" --> S
    S -- "goto: chart" --> C["Chart agent<br/>(ReAct subgraph)"]
    C -- "chart" --> S
    S -- "goto: writer" --> W["Writer agent"]
    W -- "report" --> S
    S -- "goto: END" --> OUT["Final report + chart"]

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dbeafe,stroke:#1e40af,color:#000
    class S sup
    class P,SQL,C,W worker
```
*Notice: every worker returns to the supervisor. The supervisor is the only node that decides the next hop — workers never call each other directly.*

---

## 🔄 Control Flow (state machine)

```mermaid
stateDiagram-v2
    [*] --> Supervisor
    Supervisor --> Planner: needs a plan
    Supervisor --> SQLAgent: needs data
    Supervisor --> ChartAgent: needs a chart
    Supervisor --> Writer: needs the writeup
    Supervisor --> [*]: all artifacts ready
    Planner --> Supervisor
    SQLAgent --> Supervisor
    ChartAgent --> Supervisor
    Writer --> Supervisor
```
*Notice: a star topology. The supervisor is the hub; routing is data-driven (it looks at which artifacts already exist in state).*

---

## 📁 Project File Tree

```
analytics-team/
├── .env
├── pyproject.toml
├── team/
│   ├── __init__.py
│   ├── state.py          # TeamState (shared channels)
│   ├── db.py             # tiny SQLite demo warehouse + tools
│   ├── workers.py        # planner / sql / chart / writer subgraphs
│   ├── supervisor.py     # routing node returning Command(goto=...)
│   ├── graph.py          # assemble the team graph
│   └── run.py
└── data/
    └── sales.db          # seeded demo database
```

---

## 💻 Build It — Step by Step

### Step 1 — Shared state

All agents read and write one state object. We use `add_messages` for the conversation and plain fields for accumulated artifacts. `next_agent` is what the supervisor sets.

```python
# team/state.py
from __future__ import annotations
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

WorkerName = Literal["planner", "sql", "chart", "writer", "__end__"]


class TeamState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    plan: str
    rows: list[dict]      # SQL result set
    chart_path: str       # path to rendered chart
    report: str           # final narrative
    next_agent: WorkerName
```

### Step 2 — A tiny warehouse + SQL/chart tools

```python
# team/db.py
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from langchain_core.tools import tool

DB = Path("data/sales.db")


def seed():
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript("""
        DROP TABLE IF EXISTS sales;
        CREATE TABLE sales(product TEXT, quarter TEXT, revenue REAL);
        INSERT INTO sales VALUES
          ('Widget','Q2',  52000),('Gadget','Q2', 81000),
          ('Gizmo','Q2',  33000),('Doohickey','Q2', 47000),
          ('Sprocket','Q2', 96000),('Cog','Q2',  21000);
    """)
    con.commit(); con.close()


@tool
def inspect_schema() -> str:
    """Return the table schemas of the analytics warehouse."""
    con = sqlite3.connect(DB)
    rows = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table'").fetchall()
    con.close()
    return "\n".join(r[0] for r in rows if r[0])


@tool
def run_sql(query: str) -> str:
    """Execute a READ-ONLY SQL SELECT and return rows as JSON.

    Rejects anything that isn't a SELECT to prevent mutation.
    """
    q = query.strip().rstrip(";")
    if not q.lower().startswith("select"):
        return "ERROR: only SELECT statements are permitted."
    con = sqlite3.connect(DB)
    try:
        cur = con.execute(q)
        cols = [c[0] for c in cur.description]
        data = [dict(zip(cols, r)) for r in cur.fetchall()]
        return json.dumps(data)
    except Exception as exc:
        return f"SQL ERROR: {exc}"
    finally:
        con.close()


@tool
def make_chart(rows_json: str, x: str, y: str, title: str = "chart") -> str:
    """Render a bar chart from JSON rows and return the saved PNG path."""
    import json as _json
    import matplotlib
    matplotlib.use("Agg")           # headless backend for servers
    import matplotlib.pyplot as plt

    rows = _json.loads(rows_json)
    labels = [str(r[x]) for r in rows]
    values = [float(r[y]) for r in rows]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, values)
    plt.title(title); plt.ylabel(y); plt.xticks(rotation=30, ha="right")
    out = "data/chart.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    return out
```

> 🔒 The `run_sql` tool is **read-only by construction** — it rejects non-`SELECT` statements. In production, enforce this at the *database* layer too (a read-only role / per-tenant view), never trust prompt-level guards alone. See [Enterprise Architectures](../11-production/06-enterprise-architectures.md).

### Step 3 — Worker subgraphs

The SQL and chart agents are full ReAct loops (`create_react_agent`) so they can iterate on tool calls. The planner and writer are single LLM turns. Crucially, every worker ends by handing control back with `Command(goto="supervisor")`.

```python
# team/workers.py
from __future__ import annotations
import json
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

from .state import TeamState
from .db import run_sql, inspect_schema, make_chart

LLM = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# Prebuilt ReAct subgraphs — each has its own internal tool-calling loop.
_sql_agent = create_react_agent(
    LLM, tools=[inspect_schema, run_sql],
    prompt="You are a SQL analyst. Inspect the schema, then write and run a "
           "single SELECT that answers the request. Return the rows."
)
_chart_agent = create_react_agent(
    LLM, tools=[make_chart],
    prompt="You build charts. Given JSON rows, call make_chart with the right "
           "x/y columns and a clear title."
)


def planner_node(state: TeamState) -> Command:
    msg = LLM.invoke([
        SystemMessage("Write a short ordered plan (which agents to use and why) "
                      "to answer the user's analytics question."),
        HumanMessage(state["question"]),
    ])
    return Command(goto="supervisor",
                   update={"plan": msg.content, "messages": [msg]})


def sql_node(state: TeamState) -> Command:
    result = _sql_agent.invoke({"messages": [
        HumanMessage(f"Question: {state['question']}\nPlan: {state['plan']}")
    ]})
    final = result["messages"][-1]
    # Extract rows from the last tool result if present, else parse the text.
    rows = []
    for m in reversed(result["messages"]):
        if getattr(m, "name", "") == "run_sql":
            try:
                rows = json.loads(m.content)
            except (ValueError, TypeError):
                rows = []
            break
    return Command(goto="supervisor",
                   update={"rows": rows, "messages": [final]})


def chart_node(state: TeamState) -> Command:
    result = _chart_agent.invoke({"messages": [
        HumanMessage(f"Make a chart for these rows:\n{json.dumps(state['rows'])}")
    ]})
    final = result["messages"][-1]
    path = ""
    for m in reversed(result["messages"]):
        if getattr(m, "name", "") == "make_chart":
            path = m.content
            break
    return Command(goto="supervisor",
                   update={"chart_path": path, "messages": [final]})


def writer_node(state: TeamState) -> Command:
    msg = LLM.invoke([
        SystemMessage("You are a data writer. Using the rows and chart, write a "
                      "concise executive summary that answers the question."),
        HumanMessage(f"Question: {state['question']}\n"
                     f"Rows: {json.dumps(state['rows'])}\n"
                     f"Chart saved at: {state['chart_path']}"),
    ])
    return Command(goto="supervisor",
                   update={"report": msg.content, "messages": [msg]})
```

> **Why subgraphs?** Each worker has a *different* tool loop and *different* failure modes. Encapsulating each as its own graph keeps the supervisor simple and lets you test, trace, and replace a worker in isolation. See [Multi-Agent Fundamentals](../08-multi-agent-systems/01-multi-agent-fundamentals.md).

### Step 4 — The supervisor (dynamic `Command(goto=...)` routing)

The supervisor is the brain. It looks at what artifacts already exist and decides the next agent. We use structured output so the routing decision is a typed enum, not free text.

```python
# team/supervisor.py
from __future__ import annotations
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command
from pydantic import BaseModel, Field

from .state import TeamState

LLM = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


class Route(BaseModel):
    next: str = Field(description="one of: planner, sql, chart, writer, FINISH")
    reason: str = Field(description="one sentence justification")


SUP_SYS = (
    "You are the supervisor of a data analytics team. Decide which worker acts "
    "next, or FINISH when the report is complete.\n"
    "Workers: planner (makes a plan), sql (gets data), chart (visualizes rows), "
    "writer (writes the report).\n"
    "Rules: plan first if no plan; get data before charting/writing; chart "
    "before writing; FINISH only once a report exists."
)


def supervisor_node(state: TeamState) -> Command:
    # Give the router a compact view of progress so it can route correctly.
    status = (
        f"Question: {state['question']}\n"
        f"Have plan: {bool(state.get('plan'))}\n"
        f"Have rows: {bool(state.get('rows'))}\n"
        f"Have chart: {bool(state.get('chart_path'))}\n"
        f"Have report: {bool(state.get('report'))}"
    )
    decision = LLM.with_structured_output(Route).invoke([
        SystemMessage(SUP_SYS), HumanMessage(status)
    ])
    nxt = decision.next.lower()
    if nxt == "finish":
        return Command(goto=END)
    # Command(goto=...) is the handoff: it transfers control to the chosen node.
    return Command(goto=nxt, update={"next_agent": nxt})
```

### Step 5 — Assemble the team graph

```python
# team/graph.py
from __future__ import annotations
from langgraph.graph import StateGraph, START
from langgraph.checkpoint.memory import MemorySaver

from .state import TeamState
from .supervisor import supervisor_node
from .workers import planner_node, sql_node, chart_node, writer_node


def build_team():
    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("planner", planner_node)
    g.add_node("sql", sql_node)
    g.add_node("chart", chart_node)
    g.add_node("writer", writer_node)

    g.add_edge(START, "supervisor")
    # No static edges out of workers/supervisor: routing is done entirely by
    # the Command(goto=...) returned from each node. This is the key idea.
    return g.compile(checkpointer=MemorySaver())
```

> **Static edges vs. `Command(goto)`.** Because every node returns a `Command` with its own `goto`, we don't add conditional edges. The routing logic lives *in the nodes*, which is cleaner for dynamic, agentic flows. (You *can* mix both styles; for a supervisor this all-`Command` style reads best.)

### Step 6 — Run it

```python
# team/run.py
from __future__ import annotations
from dotenv import load_dotenv
from .db import seed
from .graph import build_team

load_dotenv()


def main():
    seed()
    app = build_team()
    q = "What were the top 5 products by revenue in Q2? Include a chart."
    final = app.invoke(
        {"messages": [], "question": q, "plan": "", "rows": [],
         "chart_path": "", "report": "", "next_agent": "planner"},
        config={"configurable": {"thread_id": "t1"}, "recursion_limit": 40},
    )
    print("PLAN:\n", final["plan"], "\n")
    print("ROWS:", final["rows"], "\n")
    print("CHART:", final["chart_path"], "\n")
    print("REPORT:\n", final["report"])


if __name__ == "__main__":
    main()
```

---

## ▶️ Setup & Run

```bash
pip install -U langgraph langchain-anthropic langchain-core pydantic python-dotenv matplotlib
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
python -m team.run
```

### Sample output

```
PLAN:
 1. SQL agent: query Q2 revenue per product, sort desc, limit 5.
 2. Chart agent: bar chart of revenue by product.
 3. Writer: summarize the leaders.

ROWS: [{'product': 'Sprocket', 'revenue': 96000.0}, {'product': 'Gadget', 'revenue': 81000.0},
       {'product': 'Widget', 'revenue': 52000.0}, {'product': 'Doohickey', 'revenue': 47000.0},
       {'product': 'Gizmo', 'revenue': 33000.0}]

CHART: data/chart.png

REPORT:
 In Q2, Sprocket led revenue at $96K, followed by Gadget ($81K) and Widget ($52K).
 The top three products accounted for ~70% of tracked Q2 revenue ...
```

The trace shows the supervisor being visited **five times** — once before each worker and once to `FINISH`. That ping-back is the signature of the supervisor pattern.

---

## 📊 Evaluation Approach

| Dimension | Method |
|---|---|
| **Routing accuracy** | Did the supervisor pick the right next agent given the state? Log `(state_summary, decision)` pairs; judge against expected sequence |
| **SQL correctness** | Compare returned rows to a gold query on a fixed DB snapshot (exact-match or set-equality) |
| **End-to-end answer quality** | LLM-as-judge over the final report vs. a rubric (grounded in rows? answers the question? |
| **Efficiency** | Number of supervisor hops and total tool calls — detect routing loops |

Wrap the whole graph as a LangSmith experiment with a dataset of `(question, gold_rows, rubric)`. See [Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md) and [Tracing](../10-observability-and-evaluation/03-tracing.md) — per-subgraph traces make it obvious *which* worker failed.

---

## 🏭 Productionization Notes

- **Per-tenant DB isolation.** The SQL tool must connect with a read-only, row-level-scoped credential per user — never a shared admin connection.
- **Guard the router against loops.** Add a hop counter to state and force `FINISH` past a cap, in addition to `recursion_limit`.
- **Stream partial results.** Use `app.stream(..., stream_mode="updates")` so the UI can show "SQL agent running…" → "charting…" live.
- **Worker timeouts & retries.** Wrap each worker subgraph with a retry policy; a flaky SQL connection shouldn't kill the whole run. See [Retry Loops](../07-langgraph-advanced/05-retry-loops.md).
- **Model tiering.** The supervisor's routing decision is cheap — use a small/fast model for it and reserve the strong model for SQL generation and writing.
- **Determinism for the router.** `temperature=0` + structured output keeps routing stable and testable.

## 🚀 Extensions

1. **Add a critic worker** that validates the SQL result before charting (sanity-check totals).
2. **Parallel fan-out:** let the supervisor dispatch SQL *and* a competitor-benchmark agent concurrently, then join.
3. **Swarm variant:** drop the supervisor and let workers hand off to each other directly — compare ergonomics. See [Swarm Architectures](../08-multi-agent-systems/03-swarm-architectures.md).
4. **Memory:** persist past questions/answers per user so the team can answer follow-ups. See [Long-Term Memory](../04-memory-and-context/03-long-term-memory.md).
5. **MCP tools:** expose the warehouse via an MCP server and let workers consume it. See [Project 08](./08-mcp-enabled-application.md).

## 🐛 Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Supervisor loops forever | Router never returns FINISH | Make `FINISH` condition explicit in the prompt + add a hop cap |
| Worker output not visible to next agent | Wrote to a non-reduced field that got overwritten | Use accumulating channels / `add_messages`; return updates, don't mutate |
| `Command(goto=...)` ignored | Returned a dict instead of a `Command`, or wrong node name | Return `Command`; ensure the `goto` string matches a registered node |
| Chart agent gets empty rows | SQL node failed to parse tool output | Robustly extract rows from the `run_sql` ToolMessage, handle errors |
| Routing flip-flops between two agents | `temperature > 0` on the router | Set `temperature=0` and use structured output |

## 🎯 Key Takeaways

- **Supervisor pattern = star topology:** a thin routing brain over autonomous worker subgraphs; workers always return to the supervisor.
- **`Command(goto=update=...)`** unifies *what to do next* and *what to write to state* in one return value — the idiomatic handoff.
- Implement workers as **encapsulated subgraphs** (`create_react_agent`) so each has its own tool loop and can be tested/swapped independently.
- The supervisor routes on **observed state** (which artifacts exist), not on guesswork — keep it deterministic.

## 🔗 Related Topics

- [Supervisor Patterns](../08-multi-agent-systems/02-supervisor-patterns.md) · [Routing Agents](../08-multi-agent-systems/04-routing-agents.md)
- [Multi-Agent Coordination](../08-multi-agent-systems/05-multi-agent-coordination.md) · [Swarm Architectures](../08-multi-agent-systems/03-swarm-architectures.md)
- [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) — the static-routing alternative
- [Project 04 — Research Agent](./04-research-agent.md) · [Project 07 — Enterprise Copilot](./07-enterprise-copilot.md)

## 📚 Interview Notes

- *"Supervisor vs. swarm?"* — Supervisor centralizes routing (easier to reason about, audit, and cap); swarm lets peers hand off directly (more flexible, harder to control). Start with supervisor.
- *"What does `Command(goto)` give you over conditional edges?"* — The node decides both its state update and the next hop together; ideal when the routing target depends on work the node just did.
- *"How do workers share data?"* — Through reduced channels in shared state; never via globals. The supervisor reads accumulated artifacts to route.
