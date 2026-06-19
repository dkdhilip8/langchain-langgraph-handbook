# Why LangGraph Exists

> **Level:** 🟡 Intermediate
> **Section:** 00-foundations · **Prerequisites:** [Why LangChain Exists](./02-why-langchain-exists.md), [LLM Application Fundamentals](./01-llm-application-fundamentals.md)
> **You'll be able to:** explain why linear chains and the legacy `AgentExecutor` fall short for agentic systems, and decide when to reach for a graph instead of a chain.

## 📌 What You'll Learn
- The structural limits of **linear chains (DAGs)** — they can't loop or hold explicit state.
- Why the legacy **`AgentExecutor`** was a black box, and what it couldn't give you.
- The seven things real agents need: **loops, explicit state, branching, persistence, human-in-the-loop, streaming, and durability/resumability.**
- How **LangGraph** positions relative to LangChain — when each is the right tool.
- A practical **"chain or graph?"** decision flow.

## 🧠 Intuition First (Why This Exists)

[LangChain](./02-why-langchain-exists.md) gave us a beautiful way to compose components into pipelines: `prompt | model | parser`. Pipelines are great when the work flows in **one direction**, start to finish, with no doubling back. Summarize a document. Classify a ticket. Answer a question from retrieved context. These are **straight lines** — or at most branching trees that never loop. In graph terms, they are **DAGs** (directed *acyclic* graphs): data flows forward and never revisits a step.

But think about how an *agent* actually works — or how *you* solve a hard problem. You don't go in a straight line. You try something, look at the result, realize it's wrong, and **try again**. You call a tool, read its output, and decide whether you need *another* tool. You make a plan, execute a step, check progress, and **revise the plan**. That's a **loop**. It has **state** that evolves. It **branches** on conditions. And if it's a long-running task, you'd like to be able to **pause, get a human's approval, and resume** — possibly after a crash, days later.

> 🧠 **Analogy:** A chain is an **assembly line** — each station does its job and passes the product down the belt, always forward. An agent is a **workshop with a craftsperson** — they pick up a tool, try a cut, inspect it, set it down, pick up a different tool, redo the cut, ask a colleague for a second opinion, and keep iterating until the piece is right. You cannot build a workshop out of conveyor belts. You need cycles, a workbench (state) everyone can see, the ability to branch on what you observe, and the ability to stop and resume. **LangGraph is the workshop; LangChain is the assembly line.**

The honest framing: *LangChain solved composition; LangGraph solves control flow for stateful, cyclic, long-running agents.* They're complementary, not competitors — in fact LangGraph is built on LangChain's primitives.

**What life was like before it.** Early LangChain had a thing called `AgentExecutor` — a built-in loop that ran "think → call tool → observe → repeat" for you. It worked, but it was a **black box**: the loop logic was hidden inside the framework, hard to customize, hard to inspect, hard to insert a human approval into, and hard to make durable. When you wanted *your* control flow — a custom retry policy, a branch to a specialized sub-flow, a pause for human review, a guarantee that a crash mid-task wouldn't lose progress — you were fighting the abstraction. LangGraph was built to make that control flow **explicit, inspectable, and durable**: you draw the graph; you own the loop.

## 🏗️ Mental Model

The leap from chain to graph is the leap from a **fixed pipeline** to a **state machine**:

```mermaid
flowchart LR
    subgraph DAG["Chain = DAG (no cycles)"]
        direction LR
        A1["prompt"] --> A2["model"] --> A3["parser"] --> A4["done"]
    end

    subgraph GRAPH["Graph = nodes + edges (cycles allowed)"]
        direction LR
        G1["agent<br/>(reason)"] --> GD{"need a<br/>tool?"}
        GD -->|yes| G2["tools"]
        G2 --> G1
        GD -->|no| G3["done"]
    end

    DAG --> GRAPH

    classDef chain fill:#fff3cd,stroke:#f57f17,color:#000
    classDef graph fill:#d4f4dd,stroke:#2e7d32,color:#000
    class A1,A2,A3,A4 chain
    class G1,G2,G3,GD graph
```

*Notice the single most important difference: the **back-edge** `tools → agent`. A chain can never draw that arrow — it would create a cycle, which a DAG forbids. The agent calls a tool, the result flows **back** to the agent, and it decides whether to loop again or finish. That cycle is the heart of agentic behavior, and it's exactly what graphs add over chains.*

The other half of the mental model is **shared state**. In a chain, each step's output is the next step's input — there's no persistent, shared "workbench." In a graph, there's an explicit **state object** that every node can read and update, and the graph's edges decide what runs next *based on that state*.

## ⚙️ How It Works — What Agents Need That Chains Can't Give

Seven capabilities separate "stateful agent" from "linear pipeline." Chains give you none of the first six cleanly; LangGraph gives you all seven.

```mermaid
mindmap
  root((Agents<br/>need))
    Loops / cycles
      try → observe → retry
      tool-calling loop
    Explicit state
      shared workbench
      evolves over steps
    Branching
      route on conditions
      choose the next node
    Persistence
      save & restore progress
      threads / sessions
    Human-in-the-loop
      pause for approval
      edit state, then resume
    Streaming
      stream tokens AND steps
      show the agent's progress
    Durability / resumability
      survive crashes
      resume mid-task later
```

*Notice these aren't exotic edge cases — they're the baseline requirements of any serious agent: a research agent that loops over searches, a coding agent that runs tests and fixes failures, a workflow that needs a manager's sign-off before sending money. Each branch is something a DAG structurally cannot express.*

Walking the seven:

**1. Loops / cycles.** The defining feature. Agents iterate: reason, act, observe, repeat until done. A DAG cannot loop; a graph can route an edge backward.

**2. Explicit state.** Agents accumulate context — messages so far, intermediate results, a plan, a scratchpad. LangGraph makes this a first-class **state object** that all nodes share, rather than threading outputs through a pipeline.

**3. Branching (conditional edges).** "If the model asked for a tool, go to the tool node; otherwise, finish." "If the answer failed validation, loop back; otherwise, return it." Graphs route the *next* step based on the current state — covered in [conditional edges](../06-langgraph-fundamentals/04-conditional-edges.md).

**4. Persistence.** Long-lived assistants need to remember a conversation across requests and even across process restarts. LangGraph **checkpointers** snapshot the state so a thread can be resumed later. (See [persistence](../07-langgraph-advanced/02-persistence.md).)

**5. Human-in-the-loop.** Many real workflows must **pause** for a human to approve, edit, or veto — *before* an irreversible action. LangGraph can interrupt at a node, surface state for review, and resume from exactly where it stopped. (See [human-in-the-loop](../05-reasoning-patterns/05-human-in-the-loop.md) and [human approval flows](../07-langgraph-advanced/09-human-approval-flows.md).)

**6. Streaming.** Users shouldn't stare at a spinner while an agent grinds for 30 seconds. LangGraph streams not just LLM **tokens** but also **state updates and node transitions**, so you can show "searching… reading… drafting…" progress.

**7. Durability / resumability.** Built on persistence: if the process crashes mid-task, a checkpointed graph can **resume from the last completed step** instead of starting over — essential for long-running or expensive workflows. (See [durable execution](../07-langgraph-advanced/10-durable-execution.md).)

### The agent loop, expressed as a graph

Here's the classic agent loop drawn as a LangGraph state machine — this is what `AgentExecutor` did *implicitly*, now made *explicit* and yours to control:

```mermaid
stateDiagram-v2
    [*] --> Agent: user message added to state
    Agent --> Decide: model responds
    Decide --> Tools: response contains tool calls
    Decide --> [*]: no tool calls (final answer)
    Tools --> Agent: tool results appended to state
    note right of Agent
        "Agent" node calls the LLM.
        State carries the growing
        message list (the memory).
    end note
    note right of Tools
        "Tools" node executes the
        requested tools and writes
        results back into state.
    end note
```

*Notice the cycle `Agent → Tools → Agent`: the loop runs until the model stops asking for tools and produces a final answer. The transition out (`Decide → [*]`) is a **conditional edge** keyed on the model's output. This exact pattern is so common that LangGraph ships a prebuilt helper for it (see the code below), but the power is that you can now **modify** any part — add a human approval before `Tools`, add a validation step after `Agent`, cap the number of loops, or branch to a specialized sub-flow.*

## 💻 Code Examples

> 💡 These use `langgraph` and a provider package. Install and configure first — see [Environment Setup](./06-environment-setup.md). Full graph mechanics come in [section 06](../06-langgraph-fundamentals/); here we just *feel* the difference.

### 1. A chain can't loop — so a tool-calling agent in pure LCEL is awkward

```python
# With only a chain, you'd have to hand-roll the loop yourself:
# call model → if it asked for a tool, run the tool → call model again → ...
# That manual while-loop is exactly the black-box logic LangGraph makes explicit.
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It's 18°C and sunny in {city}."

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools([get_weather])

# A single chain call gets you ONE step. The model might *ask* for a tool,
# but a chain has no way to run it and loop back. You'd write the loop by hand.
messages = [("human", "What's the weather in Paris?")]
first = model.invoke(messages)
print(first.tool_calls)  # → [{'name': 'get_weather', 'args': {'city': 'Paris'}, ...}]
# Now YOU must: run the tool, append the result, call the model again, repeat.
# That hand-rolled control flow is error-prone and not durable. Enter LangGraph.
```

### 2. The same agent as a LangGraph graph — the loop is the framework's job

```python
from langgraph.prebuilt import create_react_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It's 18°C and sunny in {city}."

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# create_react_agent builds the Agent ⇄ Tools graph (the state machine above) for you.
agent = create_react_agent(model, tools=[get_weather])

result = agent.invoke({"messages": [("human", "What's the weather in Paris?")]})
print(result["messages"][-1].content)
# → "It's currently 18°C and sunny in Paris."
# Under the hood: the graph LOOPED — model asked for the tool, the Tools node ran it,
# the result flowed BACK to the model, which then produced the final answer.
```

### 3. Why a graph (not the prebuilt helper): durability + human-in-the-loop

The prebuilt agent is convenient, but the *reason* to use LangGraph is the control you get when you build the graph yourself. Two capabilities a chain simply cannot offer:

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It's 18°C and sunny in {city}."

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# A checkpointer persists state per "thread" — this is what enables durability,
# resumability, and multi-turn memory across requests.
checkpointer = MemorySaver()  # swap for a SQLite/Postgres saver in production
agent = create_react_agent(model, tools=[get_weather], checkpointer=checkpointer)

# Each conversation is a "thread" identified by a config key.
config = {"configurable": {"thread_id": "user-123"}}

agent.invoke({"messages": [("human", "What's the weather in Paris?")]}, config)
# Later — even after a process restart, with a durable checkpointer — the SAME thread
# remembers the conversation. The graph picks up its persisted state. A chain can't do this.
followup = agent.invoke({"messages": [("human", "And in Tokyo?")]}, config)
print(followup["messages"][-1].content)
# The agent has the full prior context because the checkpointer replayed the thread's state.
```

*Notice: the checkpointer is what turns a stateless model + an in-memory graph into a **durable, resumable, multi-turn** system. That directly solves the statelessness problem from [lesson 01](./01-llm-application-fundamentals.md) — and it's something LCEL chains have no mechanism for. Adding a **human approval pause** before a sensitive tool is a small extension of this same machinery (covered in [human approval flows](../07-langgraph-advanced/09-human-approval-flows.md)).*

## 🌍 Real-World Connection

A coding agent illustrates every one of the seven needs at once. It **loops**: write code → run tests → read failures → fix → run tests again. It carries **explicit state**: the files it has touched, the test output, its current plan. It **branches**: tests passed → finish; tests failed → diagnose and retry; ambiguous requirement → ask the user. It needs **human-in-the-loop**: pause before opening a pull request or running a destructive command, and wait for approval. It must **stream** progress so the developer can watch "running tests… 3 failing… patching auth.py…". And because a full task can run for many minutes and call expensive tools, it needs **durability**: if the process dies, resume from the last green checkpoint, not from scratch. None of that fits a linear chain — it's a textbook LangGraph workflow, which is exactly why the [coding agent project](../12-projects/05-coding-agent.md) is built on a graph.

## ✅ Best Practices
- **Reach for a graph the moment you need a loop, explicit shared state, or a human pause.** Those three are the clearest "use LangGraph" signals.
- **Keep simple, linear work as a chain.** Don't model a one-pass summarizer as a graph; that's over-engineering.
- **Start from the prebuilt agent** (`create_react_agent`) and graduate to a custom `StateGraph` when you need control the prebuilt path doesn't offer.
- **Add a checkpointer early** for anything conversational or long-running — it's how you get memory, durability, and human-in-the-loop.
- **Model the state explicitly.** A clear state schema makes the graph readable and debuggable (see [state graphs](../06-langgraph-fundamentals/01-state-graphs.md)).

## ❌ Anti-Patterns
- **Hand-rolling the agent loop in a `while True:`** around an LCEL chain. You'll reinvent — badly — what LangGraph gives you durably and observably.
- **Using a graph for a strictly linear pipeline.** If there's no cycle, no shared mutable state, and no pause, a chain is simpler.
- **Reaching back for the legacy `AgentExecutor`** for new work. Modern agent orchestration lives in LangGraph; `AgentExecutor` is the black box LangGraph replaced.
- **Skipping persistence,** then being surprised the agent "forgets" across requests or loses everything on a crash.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Agent "forgets" between requests | No checkpointer, or a different `thread_id` each call | Add a checkpointer; reuse a stable `thread_id` per conversation |
| Graph loops forever / hits a recursion limit | Conditional edge never routes to `END`; no loop cap | Ensure a termination branch; set a recursion/step limit; verify the exit condition |
| "Why isn't my chain looping?" | A chain (DAG) structurally **can't** loop | Model it as a graph with a back-edge |
| Progress is invisible during a long run | Using `invoke` (waits for the end) instead of streaming | Stream state updates / tokens to surface progress |
| Lost all work when the process crashed | In-memory state with no durable checkpointer | Use a persistent checkpointer (SQLite/Postgres) for [durable execution](../07-langgraph-advanced/10-durable-execution.md) |
| Trying to pause for human approval in a chain | Chains have no interrupt/resume primitive | Use LangGraph's interrupt + checkpointer |

## 🛠️ Exercise / Mini-Challenge

1. **Find the cycle.** Sketch (on paper or in Mermaid) the control flow of a "research agent" that: searches the web, reads results, decides if it has enough information, and either searches again or writes a summary. Circle the back-edge. Could a DAG express it? Why not?
2. **Run both.** Use `create_react_agent` with one tool (write any toy `@tool`). Ask a question that requires the tool. Then add a `MemorySaver` checkpointer and a `thread_id`, ask a follow-up that depends on the first answer, and confirm the agent remembers. Explain what the checkpointer did.
3. **Decide.** For each, answer *chain or graph?* and justify in one line: (a) translate a paragraph; (b) a customer-service bot that may call a refund API and needs manager approval first; (c) extract fields from an invoice; (d) an agent that keeps querying a database until it can answer a question.

> **Solution sketch for #3:** (a) chain — one pass, no loop; (b) graph — loop + tool + human approval; (c) chain — single extraction; (d) graph — iterate until a condition is met.

## 🎯 Key Takeaways
- **Chains are DAGs** — great for linear/branching-forward pipelines, but they **cannot loop or hold explicit shared state.**
- **Agents need cycles, explicit state, branching, persistence, human-in-the-loop, streaming, and durability** — seven things linear chains don't provide.
- The legacy **`AgentExecutor`** hid the agent loop in a black box; **LangGraph makes the loop explicit, inspectable, and durable** — you draw the graph and own the control flow.
- **LangGraph complements LangChain** (and is built on it): use **chains for linear work**, **graphs for stateful/cyclic/long-running agents.**
- The clearest signals to switch to a graph: **a loop, shared mutable state, or a human pause.**

## 🔗 Related Topics
- [Why LangChain Exists](./02-why-langchain-exists.md) — the composition layer LangGraph builds on.
- [LangGraph Architecture](./05-langgraph-architecture.md) — `StateGraph`, reducers, the superstep model, checkpointers — in depth.
- [Building Your First Graph](../06-langgraph-fundamentals/06-building-your-first-graph.md) and [State Graphs](../06-langgraph-fundamentals/01-state-graphs.md) — hands-on next steps.
- [Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md) · [Durable Execution](../07-langgraph-advanced/10-durable-execution.md) · [Persistence](../07-langgraph-advanced/02-persistence.md).
- [ReAct Agents](../03-tools-and-agents/06-react-agents.md) and [Agent Executors](../03-tools-and-agents/05-agent-executors.md) — the agent-loop pattern and its legacy form.
- [Coding Agent project](../12-projects/05-coding-agent.md) — every one of the seven needs, in a real build.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"When would you use LangGraph instead of a LangChain chain?"* → When you need cycles (loops), explicit shared state, conditional branching, persistence/memory across requests, human-in-the-loop pauses, step-level streaming, or crash-resumable durability.
- *"Why can't a chain (LCEL) build an agent on its own?"* → A chain is a DAG; it can't express the back-edge (loop) that an agent's reason→act→observe cycle requires, and it has no shared evolving state.
- *"What was wrong with `AgentExecutor`?"* → It worked but was a black box: the loop was hidden, hard to customize, hard to inspect, and not durable or pausable. LangGraph makes that control flow explicit and gives you persistence/HITL/durability.
- *"What does a checkpointer do?"* → Persists graph state per thread, enabling multi-turn memory, durable/resumable execution, and human-in-the-loop pause/resume.
- *"Are LangChain and LangGraph competitors?"* → No — complementary. LangGraph is built on LangChain primitives; use chains for linear work and graphs for stateful/cyclic orchestration.

**Further reading:** the [LangGraph docs](https://langchain-ai.github.io/langgraph/) on the agent loop and persistence, and the [LangGraph Architecture](./05-langgraph-architecture.md) lesson next door.
