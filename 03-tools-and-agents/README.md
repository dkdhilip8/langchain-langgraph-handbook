# 03 · Tools & Agents

> **Section goal:** Take an LLM that can only *talk* and turn it into a system that can *act* — call functions, query databases, hit APIs, and loop on its own decisions until a task is done.
>
> **Prerequisites:** [01 · LangChain Core](../01-langchain-core/README.md) (chat models, prompts, structured output) and ideally a peek at [00 · Foundations](../00-foundations/README.md).

---

## 🧠 Why This Section Exists

A bare language model is a brilliant **text predictor trapped in a box**. Ask it for today's weather, your account balance, or the result of `4825 * 39.7`, and at best it guesses — at worst it hallucinates with total confidence. It has no senses and no hands.

**Tool calling** is the breakthrough that hands the model a set of buttons it can press, and **agents** are what you get when you let the model press those buttons *in a loop*, deciding for itself what to do next. Everything downstream in this handbook — RAG-as-a-tool, research agents, coding agents, multi-agent swarms — is built on the small pile of ideas in this section.

This section moves from the **protocol** (how a model requests a tool) up to the **autonomous loop** (an agent that reasons, acts, observes, and repeats).

---

## 🗺️ How the Topics Relate

```mermaid
flowchart TD
    TC["01 · Tool / Function Calling<br/>the wire protocol:<br/>model emits a tool call → you run it → return a ToolMessage"]
    T["02 · Tools<br/>the things being called:<br/>@tool, schemas, errors, async, injected args"]
    TK["03 · Toolkits<br/>curated bundles of related tools<br/>(SQL, filesystem, requests…)"]
    AG["04 · Agents<br/>the core idea:<br/>LLM + tools + a loop that decides actions"]
    AE["05 · Agent Executors<br/>the legacy runtime loop<br/>(AgentExecutor) and why LangGraph wins"]
    RA["06 · ReAct Agents<br/>Reason+Act, then the modern<br/>prebuilt create_react_agent"]

    TC --> T
    T --> TK
    T --> AG
    TK --> AG
    AG --> AE
    AG --> RA
    AE -.superseded by.-> RA

    classDef proto fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef thing fill:#dcfce7,stroke:#15803d,color:#000
    classDef agent fill:#fef3c7,stroke:#b45309,color:#000
    classDef legacy fill:#fee2e2,stroke:#b91c1c,color:#000
    class TC proto
    class T,TK thing
    class AG,RA agent
    class AE legacy
```
*Notice the dependency chain: **calling** is the protocol, **tools** are the payloads, **toolkits** bundle them, and **agents** put a decision loop around the whole thing. The legacy `AgentExecutor` (05) is taught so you can read old code — but the arrow makes clear that **ReAct on LangGraph (06) is where you should build**.*

---

## 📁 Files in This Section

| # | File | One-liner |
|---|------|-----------|
| 01 | [Tool Calling & Function Calling](./01-tool-calling-and-function-calling.md) | The protocol underneath everything: how a model *requests* an action and how you complete the loop with a `ToolMessage`. Covers `bind_tools`, tool-call schemas, **parallel tool calls**, `tool_choice`, and the manual loop written out by hand. |
| 02 | [Tools](./02-tools.md) | How to *define* the things a model can call: the `@tool` decorator, `StructuredTool`, Pydantic args schemas, why **docstrings & type hints are the API the model sees**, content-vs-artifact returns, error handling, async, and injected/runtime args. |
| 03 | [Toolkits](./03-toolkits.md) | Curated groups of related tools (SQL, filesystem, requests, Gmail…). How to expose a subsystem as a coherent toolset and how to build your own toolkit class. |
| 04 | [Agents](./04-agents.md) | The core mental model: **agent = LLM + tools + a loop that lets the model decide actions until done.** Reason/act/observe, a short history of `initialize_agent`, and why the modern path is LangGraph. |
| 05 | [Agent Executors](./05-agent-executors.md) | The legacy `AgentExecutor` loop in depth — intermediate steps, `max_iterations`, parsing errors, streaming — and a clear, honest explanation of **why LangGraph supersedes it** (control, state, persistence, HITL), with a migration note. |
| 06 | [ReAct Agents](./06-react-agents.md) | The **ReAct** (Reason+Act) pattern, then the modern prebuilt `create_react_agent` from `langgraph.prebuilt`: build one, inspect its state, customize prompt/tools, stream its steps, and know when to graduate to a custom `StateGraph`. |

---

## 📖 Recommended Reading Order

```mermaid
flowchart LR
    A["01 · Calling<br/>🟢"] --> B["02 · Tools<br/>🟢"]
    B --> C["03 · Toolkits<br/>🟢"]
    C --> D["04 · Agents<br/>🟡"]
    D --> E["05 · Executors<br/>🟡 (legacy)"]
    E --> F["06 · ReAct<br/>🟡 modern"]

    classDef green fill:#dcfce7,stroke:#15803d,color:#000
    classDef yellow fill:#fef3c7,stroke:#b45309,color:#000
    class A,B,C green
    class D,E,F yellow
```

1. **Read 01 → 06 in order the first time.** Each file assumes the previous one.
2. **In a hurry / already know the basics?** Read **01** (protocol) and **06** (modern agents), skim **05** only to recognize legacy code.
3. **Building today?** Your destination is **`create_react_agent`** in [06](./06-react-agents.md). Treat 04–05 as the *why* behind it.

> 💡 **Throughout this section** we favor Anthropic Claude and OpenAI in examples, but every pattern is provider-agnostic — swap `ChatAnthropic` for `ChatOpenAI`, `ChatGoogleGenerativeAI`, etc. Use a model that exists in *your* account.

---

## ✅ What You'll Be Able To Do After This Section

- Explain the tool-calling protocol end-to-end and hand-write the execution loop.
- Define robust tools with validated inputs and graceful error handling.
- Bundle related tools into toolkits and wire in built-ins like the SQL toolkit.
- Articulate what an agent *is*, the reason/act/observe cycle, and its failure modes.
- Read and migrate legacy `AgentExecutor` code.
- Build, customize, stream, and debug a modern `create_react_agent`, and know when to drop down to a hand-rolled `StateGraph`.

---

## 🔗 Where This Leads

- **[04 · Memory & Context](../04-memory-and-context/README.md)** — give your agent state across turns.
- **[05 · Reasoning Patterns](../05-reasoning-patterns/README.md)** — planning, reflection, self-correction, human-in-the-loop.
- **[06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md)** — the graph framework that the modern agent loop is built on.
- **[02 · RAG → Agentic RAG](../02-rag/08-agentic-rag.md)** — retrieval exposed *as a tool* to an agent.
- 📒 Quick reference: [Agents cheatsheet](../cheatsheets/agents-cheatsheet.md).
