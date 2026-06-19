# LangGraph — Interview Q&A

> **Level:** 🔴 Advanced
> **Section:** 13-interview-prep · **Prerequisites:** [06-langgraph-fundamentals](../06-langgraph-fundamentals/), [07-langgraph-advanced](../07-langgraph-advanced/), [08-multi-agent-systems](../08-multi-agent-systems/)
> **You'll be able to:** handle the LangGraph framework-depth round — state, reducers, edges, checkpointing, HITL, durable execution, and multi-agent patterns.

---

## 🧩 Fundamentals: State, Nodes, Edges

### Q1. What is LangGraph and why does it exist?
LangGraph is a low-level **orchestration framework for stateful, cyclic, multi-actor LLM applications**, modeled as a graph. It exists because agentic workflows need **loops, branching, persistence, streaming, and human-in-the-loop** — things LCEL chains (linear/DAG) and the black-box `AgentExecutor` couldn't express cleanly. You define a shared **state**, **nodes** (functions that update state), and **edges** (control flow). Think of it as a durable state machine for LLM apps.
🔗 [00-foundations/03-why-langgraph-exists.md](../00-foundations/03-why-langgraph-exists.md)

### Q2. Explain the core building blocks: state, nodes, edges.
- **State:** a shared, typed object (`TypedDict`/Pydantic) passed to every node; the single source of truth.
- **Node:** a function `(state) -> partial_state_update`. It reads state and returns the keys it wants to change.
- **Edge:** control flow connecting nodes — fixed (`A→B`) or **conditional** (a router function picks the next node). `START` and `END` are sentinels.

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: tool_call?
    agent --> [*]: final answer
    tools --> agent: observation
```
*Notice: the cycle (agent↔tools) is exactly what LCEL can't express but LangGraph makes first-class.*
🔗 [06-langgraph-fundamentals/01-state-graphs.md](../06-langgraph-fundamentals/01-state-graphs.md)

### Q3. Show a minimal graph.
```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]   # reducer appends, not overwrites

def chatbot(state: State):
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()
graph.invoke({"messages": [("user", "hi")]})
```
🔗 [06-langgraph-fundamentals/06-building-your-first-graph.md](../06-langgraph-fundamentals/06-building-your-first-graph.md)

### Q4. What is a reducer and why is it the key concept?
A **reducer** defines *how a node's return value merges into existing state* for a given key. Default behavior **overwrites** the key. With `Annotated[list, add_messages]` (or `operator.add`), updates **append/merge** instead. This is essential because: (1) message history must accumulate, not replace; (2) it makes **parallel branches** deterministic — when two nodes write the same key concurrently, the reducer decides how to combine them. Without the right reducer, you lose data or crash on concurrent writes.

```python
import operator
class State(TypedDict):
    messages: Annotated[list, add_messages]   # append + dedupe by id
    visited: Annotated[list[str], operator.add]  # concatenate
    count: int                                # overwrite (no reducer)
```
🔗 [06-langgraph-fundamentals/05-state-management-and-reducers.md](../06-langgraph-fundamentals/05-state-management-and-reducers.md)

### Q5. How do conditional edges and loops work?
A **conditional edge** routes based on a function of state that returns the next node name (or `END`). Looping is just an edge pointing *back* to an earlier node. The canonical agent loop: after the model node, a router checks "did the model request a tool?" → if yes go to `tools`, then back to the model; if no, go to `END`.

```python
def route(state) -> str:
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END

builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")   # loop back
```
🔗 [06-langgraph-fundamentals/04-conditional-edges.md](../06-langgraph-fundamentals/04-conditional-edges.md)

### Q6. How do you run nodes in parallel (fan-out / fan-in)?
Add multiple edges from one node to several nodes — they execute concurrently in the same **superstep**. They fan back in at a downstream node. Concurrent writes to the same state key **require a reducer**, or LangGraph raises an `InvalidUpdateError`. For dynamic fan-out (unknown number of branches at build time) use the **`Send` API** to spawn N parallel node invocations (map-reduce).
🔗 [07-langgraph-advanced/04-workflow-orchestration.md](../07-langgraph-advanced/04-workflow-orchestration.md)

### Q7. What execution model does LangGraph use under the hood?
A **Pregel-style bulk-synchronous (BSP) message-passing** model: execution proceeds in discrete **supersteps**. In each superstep, all active nodes run (in parallel where applicable), their state updates are applied via reducers, and edges determine which nodes activate next. This is what makes parallelism deterministic and checkpointing clean — state is consistent at superstep boundaries.
🔗 [06-langgraph-fundamentals/01-state-graphs.md](../06-langgraph-fundamentals/01-state-graphs.md)

### Q8. `add_messages` vs plain list — what's the difference?
`add_messages` is a smart reducer: it **appends** new messages, **deduplicates/updates by message id**, and coerces tuples/dicts into proper Message objects. A plain list with no reducer would **overwrite** the whole history each node, destroying the conversation. Use `MessagesState` (a prebuilt `TypedDict` with `messages: Annotated[list, add_messages]`) as a shortcut.
🔗 [06-langgraph-fundamentals/05-state-management-and-reducers.md](../06-langgraph-fundamentals/05-state-management-and-reducers.md)

---

## 💾 Checkpointing & Persistence

### Q9. What is checkpointing and what does it unlock?
A **checkpointer** saves a snapshot of graph state after every superstep, keyed by a **thread_id**. This unlocks: **memory** (resume a conversation), **durable execution** (crash → resume from last checkpoint), **time-travel** (inspect/replay/fork past states), and **human-in-the-loop** (pause, wait, resume). You enable it at compile time and pass a thread id at call time.

```python
from langgraph.checkpoint.memory import MemorySaver
graph = builder.compile(checkpointer=MemorySaver())
cfg = {"configurable": {"thread_id": "user-42"}}
graph.invoke({"messages": [("user", "hi")]}, cfg)
graph.invoke({"messages": [("user", "what did I just say?")]}, cfg)  # remembers
```
🔗 [07-langgraph-advanced/01-checkpointing.md](../07-langgraph-advanced/01-checkpointing.md)

### Q10. MemorySaver vs SqliteSaver vs Postgres — which in production?
`MemorySaver` is in-process and ephemeral — dev/tests only. For production use a **durable** checkpointer: `SqliteSaver` (single-node/small) or **`PostgresSaver`** (`langgraph-checkpoint-postgres`) for multi-replica, concurrent, horizontally-scaled deployments. The interface is identical; swap the implementation. LangGraph Platform manages this for you.
🔗 [07-langgraph-advanced/02-persistence.md](../07-langgraph-advanced/02-persistence.md)

### Q11. thread_id vs checkpoint_id?
`thread_id` identifies a **conversation/session** (a sequence of checkpoints). `checkpoint_id` identifies a **specific snapshot within** that thread. Use `thread_id` to resume the latest state; supply a specific `checkpoint_id` to **time-travel** — replay from or fork off a past state (e.g., to try a different branch).
🔗 [07-langgraph-advanced/01-checkpointing.md](../07-langgraph-advanced/01-checkpointing.md)

### Q12. Short-term vs long-term memory in LangGraph?
**Short-term** = the checkpointed thread state (this conversation), via the **checkpointer**. **Long-term** = cross-thread, persisted via the **`Store`** API (`BaseStore`), keyed by namespace (e.g., user id), holding facts/preferences and supporting semantic search. Two different mechanisms for two different scopes.
🔗 [07-langgraph-advanced/03-memory-architectures.md](../07-langgraph-advanced/03-memory-architectures.md)

---

## 🙋 Human-in-the-Loop & Durable Execution

### Q13. How does human-in-the-loop work with `interrupt`?
Call `interrupt(payload)` inside a node to **pause** execution and surface a payload to the client. The graph state is checkpointed; the run halts. The human reviews, then you **resume** by invoking the graph with a `Command(resume=value)` on the same thread — execution continues from the interrupt point with the human's input. Requires a checkpointer.

```python
from langgraph.types import interrupt, Command

def approval(state):
    decision = interrupt({"action": state["proposed_action"]})  # pause here
    return {"approved": decision == "yes"}

# later, after a human responds:
graph.invoke(Command(resume="yes"), config={"configurable": {"thread_id": "t1"}})
```
🔗 [07-langgraph-advanced/09-human-approval-flows.md](../07-langgraph-advanced/09-human-approval-flows.md)

### Q14. `interrupt()` vs static `interrupt_before` / `interrupt_after`?
`interrupt_before`/`interrupt_after=["node"]` are **static breakpoints** set at compile time — pause around a whole node (good for debugging/approval gates). The dynamic `interrupt()` function pauses **mid-node at a precise point**, passing a custom payload and receiving a resume value — the modern, flexible approach for HITL. Use dynamic `interrupt` for real workflows; static for debugging.
🔗 [05-reasoning-patterns/05-human-in-the-loop.md](../05-reasoning-patterns/05-human-in-the-loop.md)

### Q15. What is durable execution and why does it matter?
Durable execution means a workflow can **survive crashes, restarts, and long pauses** and **resume exactly where it left off** without re-running completed work. Because state is checkpointed after each superstep, a process killed mid-run resumes from the last checkpoint. This is what makes long-running workflows (waiting hours/days for human approval or external events) reliable. Caveat: nodes should be **idempotent** since a node may re-execute after a crash before its checkpoint committed.
🔗 [07-langgraph-advanced/10-durable-execution.md](../07-langgraph-advanced/10-durable-execution.md)

### Q16. How do you build a workflow that waits days for human approval?
Model the approval as an `interrupt`. The checkpointed state persists in Postgres while you wait — no process needs to stay alive. When the human acts (via a webhook/UI hours or days later), resume the thread with `Command(resume=...)`. This is the core pattern for long-running, event-driven workflows.
🔗 [07-langgraph-advanced/11-long-running-workflows.md](../07-langgraph-advanced/11-long-running-workflows.md)

### Q17. How do you stream from a graph, and what stream modes exist?
`graph.stream(input, config, stream_mode=...)`. Modes: **`values`** (full state after each step), **`updates`** (only what each node changed), **`messages`** (token-by-token LLM output for chat UIs), **`custom`** (emit your own events via `get_stream_writer`), and **`debug`**. You can combine modes. Streaming `messages` gives the low-TTFT chat experience users expect.
🔗 [07-langgraph-advanced/12-production-graph-architectures.md](../07-langgraph-advanced/12-production-graph-architectures.md)

---

## 🤖 Agents & Multi-Agent

### Q18. What does `create_react_agent` give you?
A prebuilt, production-ready ReAct agent graph: bind tools, get the model↔tools loop, checkpointing, and HITL support out of the box — without hand-wiring nodes/edges. Use it as the default agent and drop to a custom `StateGraph` only when you need bespoke control flow.

```python
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(model, tools=[search, calc], checkpointer=MemorySaver())
```
🔗 [03-tools-and-agents/06-react-agents.md](../03-tools-and-agents/06-react-agents.md)

### Q19. What is `ToolNode`?
A prebuilt node that executes the tool calls found in the last AI message and returns the results as `ToolMessage`s into state. It handles multiple/parallel tool calls and errors. Pair it with `tools_condition` (prebuilt router) to wire the standard agent loop quickly.
🔗 [03-tools-and-agents/02-tools.md](../03-tools-and-agents/02-tools.md)

### Q20. Supervisor vs swarm multi-agent architectures?
**Supervisor:** a central orchestrator agent routes each step to specialized sub-agents and aggregates results — centralized control, easy to reason about and observe, but the supervisor is a bottleneck/single point of decision.
**Swarm:** agents hand off **peer-to-peer** (any agent can transfer control to another) — decentralized, flexible, but harder to trace and prone to handoff loops.

```mermaid
flowchart TD
    subgraph Supervisor
        S(("Supervisor")) --> R["Researcher"]
        S --> W["Writer"]
        S --> C["Coder"]
        R --> S
        W --> S
        C --> S
    end
```
*Notice: in supervisor mode all control flows through the center; in a swarm the arrows would connect peers directly.*
🔗 [08-multi-agent-systems/02-supervisor-patterns.md](../08-multi-agent-systems/02-supervisor-patterns.md) · [03-swarm-architectures.md](../08-multi-agent-systems/03-swarm-architectures.md)

### Q21. How are sub-agents represented and how do handoffs work?
Each agent is typically its own subgraph/node. **Handoffs** are implemented with the `Command` object: a node returns `Command(goto="other_agent", update={...})` to transfer control *and* pass state in one step. The supervisor's routing is just a conditional edge or an LLM that emits the next agent's name.
🔗 [08-multi-agent-systems/05-multi-agent-coordination.md](../08-multi-agent-systems/05-multi-agent-coordination.md)

### Q22. When is multi-agent worth the complexity, and what's the cost?
Use multi-agent when a single agent's context/toolset gets unwieldy or tasks are genuinely separable (research vs write vs review), or you need distinct prompts/permissions per role. Costs: more LLM calls (latency + $), coordination/handoff bugs, harder evaluation, and context-passing overhead. Start single-agent; split only when one agent measurably struggles.
🔗 [08-multi-agent-systems/01-multi-agent-fundamentals.md](../08-multi-agent-systems/01-multi-agent-fundamentals.md)

---

## ⚖️ LangChain vs LangGraph & Design Judgment

### Q23. LangChain vs LangGraph — explain crisply.
**LangChain** = composable building blocks (models, prompts, retrievers, tools, parsers) glued with **LCEL** for mostly **linear/DAG pipelines** (chains, RAG). **LangGraph** = a **stateful, cyclic execution engine** for agents and workflows needing **loops, branching, persistence, streaming, and HITL**. They compose: LangChain components are the nodes; LangGraph is the orchestration around them.
🔗 [00-foundations/05-langgraph-architecture.md](../00-foundations/05-langgraph-architecture.md)

### Q24. Why graphs over the old AgentExecutor?
`AgentExecutor` is a hidden `while` loop — you can't easily inspect/modify control flow, persist and resume mid-run, insert human approval, branch conditionally, or stream intermediate state. LangGraph makes the control flow **explicit, inspectable, durable, and interruptible**: arbitrary branching/loops, checkpointing for resume + time-travel, native HITL via `interrupt`, and rich streaming. That's why the ecosystem migrated agents onto graphs.
🔗 [03-tools-and-agents/05-agent-executors.md](../03-tools-and-agents/05-agent-executors.md)

### Q25. When would you NOT use LangGraph?
For a simple, linear flow (prompt → model → parse, or basic RAG) with no loops, branching, persistence, or HITL, a plain **LCEL chain** is simpler, lighter, and easier to read. Don't pay for a state machine you don't need. Graduate to LangGraph when you hit cycles, conditional routing, durable/resumable runs, human approval, or multi-agent coordination.
🔗 [00-foundations/03-why-langgraph-exists.md](../00-foundations/03-why-langgraph-exists.md)

### Q26. How do you debug and observe a graph in production?
Enable **LangSmith tracing** (every node, tool call, and LLM call shows in the trace tree with latency/token/cost). Use `stream_mode="updates"` to watch state changes live, inspect checkpoints via `graph.get_state(config)` / `get_state_history` for time-travel debugging, and set static breakpoints (`interrupt_before`) to step through. Visualize structure with `graph.get_graph().draw_mermaid_png()`.
🔗 [10-observability-and-evaluation/03-tracing.md](../10-observability-and-evaluation/03-tracing.md)

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Message history gets overwritten each node | No reducer on `messages` | Use `Annotated[list, add_messages]` / `MessagesState` |
| `InvalidUpdateError` on parallel branches | Concurrent writes to a key with no reducer | Add a reducer (e.g., `operator.add`) to that key |
| `GraphRecursionError` | Loop never reaches `END` | Fix the conditional-edge stop condition; raise `recursion_limit` |
| Memory lost between calls | No checkpointer or new `thread_id` each call | Compile with a checkpointer; reuse `thread_id` |
| Conversation lost on restart | `MemorySaver` (in-memory) in prod | Use `PostgresSaver`/`SqliteSaver` |
| `interrupt` doesn't pause | No checkpointer configured | HITL requires a checkpointer |
| Resume re-runs a side effect | Non-idempotent node re-executed after crash | Make nodes idempotent / guard external effects |

---

## 🎯 Key Takeaways
- LangGraph = state + nodes + edges, executed in Pregel supersteps; the **reducer** decides how updates merge.
- Checkpointing (keyed by `thread_id`) is the foundation for memory, durable execution, time-travel, and HITL.
- `interrupt()` + `Command(resume=...)` is the modern HITL pattern; static breakpoints are for debugging.
- Durable execution survives crashes and long waits — keep nodes idempotent.
- Supervisor (centralized) vs swarm (peer handoffs); start single-agent.
- Use LCEL for linear flows; graduate to LangGraph for loops, branching, persistence, and HITL.

## 🔗 Related Topics
- [01-core-concepts-qa.md](./01-core-concepts-qa.md) · [03-system-design-scenarios.md](./03-system-design-scenarios.md) · [04-rapid-fire-flashcards.md](./04-rapid-fire-flashcards.md)
- Deep dives: [06-langgraph-fundamentals](../06-langgraph-fundamentals/), [07-langgraph-advanced](../07-langgraph-advanced/), [08-multi-agent-systems](../08-multi-agent-systems/)
