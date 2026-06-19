# ReAct Agents

> **Level:** 🟡 Intermediate
> **Section:** 03-tools-and-agents · **Prerequisites:** [04 · Agents](./04-agents.md), [05 · Agent Executors](./05-agent-executors.md), [01 · Tool Calling](./01-tool-calling-and-function-calling.md)
> **You'll be able to:** explain the ReAct pattern, build/customize/stream a modern `create_react_agent`, inspect its state, and know when to graduate to a custom `StateGraph`.

## 📌 What You'll Learn
- The **ReAct** (Reason + Act) pattern in depth — and how it shows up in modern tool-calling agents.
- The prebuilt **`create_react_agent`** from `langgraph.prebuilt`: building, inspecting state, customizing prompt & tools.
- How the prebuilt graph is wired (`agent` ↔ `tools` with a conditional edge) — and **`ToolNode`** + `tools_condition` under the hood.
- **Streaming** each reason/act/observe step, adding **memory** with a checkpointer.
- **When to graduate** from the prebuilt to a hand-rolled `StateGraph`.

---

## 🧠 Intuition First (Why This Exists)

"ReAct" comes from the paper *ReAct: Synergizing Reasoning and Acting in Language Models* (Yao et al., 2022). The insight is almost obvious in hindsight: a model that **interleaves thinking and doing** beats one that does all its thinking up front or acts with no thinking at all.

- **Pure reasoning** (chain-of-thought, no tools): the model can plan beautifully but acts on stale or hallucinated facts — it never *checks* anything.
- **Pure acting** (call tools with no deliberation): fast but dumb — it doesn't reflect on results or adapt.
- **ReAct** = reason → act → observe → reason → … : the model **thinks about what to do, does it, looks at the result, and lets that result reshape its next thought.** Grounded *and* adaptive.

> 🧠 **The analogy.** ReAct is how a competent person debugs. You don't write the whole fix blind (pure acting), nor do you theorize endlessly without touching the code (pure reasoning). You form a hypothesis (*reason*), run one experiment (*act*), read the output (*observe*), and update your hypothesis. The loop tightens toward the answer because each action *informs* the next thought.

You've already met this loop three times in this section — as the [tool-calling protocol](./01-tool-calling-and-function-calling.md), as the [agent concept](./04-agents.md), and as the [executor's runtime](./05-agent-executors.md). This file is where it becomes a **production tool you call in one line**: `create_react_agent`. The modern version doesn't even need the model to *write out* "Thought:/Action:" as text — native [tool calling](./01-tool-calling-and-function-calling.md) carries the "act" part as structured data, and the "reason" lives in the model's hidden deliberation (and any prose it emits). Same pattern, far more robust than the original text-parsing implementation.

---

## 🏗️ Mental Model — The ReAct Trace

```mermaid
flowchart TD
    Q["🎯 'Which is warmer right now: Paris or the city the Eiffel Tower is in?'"] --> T1
    T1["💭 Reason: trick question — both are Paris. Just need Paris weather."] --> A1["🔧 Act: get_weather('Paris')"]
    A1 --> O1["👀 Observe: '18°C, light rain'"]
    O1 --> T2["💭 Reason: I have the fact; no more tools needed."]
    T2 --> F["✅ 'They're the same city — Paris is 18°C and lightly raining.'"]

    classDef r fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef a fill:#dcfce7,stroke:#15803d,color:#000
    classDef o fill:#fef3c7,stroke:#b45309,color:#000
    class T1,T2 r
    class A1 a
    class O1 o
```
*Notice the reasoning in `T1` **changed the plan** — it caught the trick and avoided a wasted search. ReAct's power is that the thinking step can prune actions, not just trigger them.*

In LangGraph the trace lives in the **message list**, the agent's single source of truth:

```text
[ HumanMessage("Which is warmer...")          ← the goal
  AIMessage(tool_calls=[get_weather(Paris)])  ← REASON + ACT (structured)
  ToolMessage("18°C, light rain")             ← OBSERVE
  AIMessage("They're the same city — 18°C…")  ← REASON → final answer (no tool calls) ]
```

> 🧠 **The whole ReAct loop is "keep appending messages until the last `AIMessage` has no `tool_calls`."** That's the entire stopping condition. Hold this and the prebuilt has no secrets.

---

## ⚙️ How It Works — the prebuilt graph

`create_react_agent` builds a tiny LangGraph with **two nodes** and **one decision**:

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: last AIMessage HAS tool_calls
    agent --> [*]: last AIMessage has NO tool_calls (done)
    tools --> agent: ToolMessages appended

    note right of agent
      "agent" node = call the model
      (model is bound to the tools)
    end note
    note right of tools
      "tools" node = ToolNode:
      runs every requested tool,
      appends one ToolMessage each
    end note
```
*Notice it's the [agent loop from 04](./04-agents.md) rendered as a graph: the `agent → tools → agent` cycle, with a **conditional edge** out of `agent` that checks "did the model request tools?" The exit is the `agent → [*]` edge — the model answered with no tool calls.*

Two pieces do the work:
- **`agent` node** — invokes the model (already bound to your tools). Returns an `AIMessage` that either requests tools or answers.
- **`tools` node** — a **`ToolNode`**: it reads the `tool_calls` off the latest `AIMessage`, runs each matching tool (in parallel when there are several), and appends one `ToolMessage` per call.
- **the conditional edge** — `tools_condition`: "if the last message has `tool_calls`, go to `tools`; else finish." This is literally the `if not ai.tool_calls: stop` from your [hand-written loop](./01-tool-calling-and-function-calling.md).

### 1. Build one (the one-liner)

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"{city}: 18°C, light rain"

@tool
def web_search(query: str) -> str:
    """Search the web for up-to-date facts."""
    return "The Eiffel Tower is in Paris, France."

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# One call builds the whole graph above: agent node, ToolNode, conditional edge,
# stopping condition. `prompt` becomes the system message.
agent = create_react_agent(
    model=model,
    tools=[get_weather, web_search],
    prompt="You are a helpful assistant. Use tools only when you need live facts.",
)

# Input/output are message lists (the LangGraph convention).
result = agent.invoke(
    {"messages": [("user", "What's the weather where the Eiffel Tower is?")]}
)
print(result["messages"][-1].content)
# -> "It's 18°C with light rain in Paris."
```

> 🧩 **Version note (LangChain v1.0+).** v1.0 ships `create_agent` in `langchain.agents` as the new standard (it runs on LangGraph and adds **middleware**), and renames `prompt` → **`system_prompt`**. The graph, the loop, and everything you learn here are identical — `create_react_agent` is the v0.3 entry point this handbook targets, and the migration to `create_agent` is mostly an import + the keyword rename.

### 2. Inspect the state / messages

The agent's state is just `{"messages": [...]}`. Walking it reveals the full ReAct trace — invaluable for debugging:

```python
result = agent.invoke({"messages": [("user", "Weather where the Eiffel Tower is?")]})

for m in result["messages"]:
    m.pretty_print()      # readable dump of each message
# Human:  Weather where the Eiffel Tower is?
# AI:     [tool_calls: web_search(query='Eiffel Tower location')]
# Tool:   The Eiffel Tower is in Paris, France.
# AI:     [tool_calls: get_weather(city='Paris')]
# Tool:   Paris: 18°C, light rain
# AI:     It's 18°C with light rain in Paris.
```

Every reason/act/observe beat is a message. The default state schema is essentially `MessagesState` (a `messages` key with the `add_messages` reducer that appends rather than overwrites — see [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md)).

### 3. Customize the system prompt and tools

```python
# A richer system prompt = the "rules of engagement" from 04. State the persona,
# tool-use policy, and — crucially — WHEN TO STOP.
agent = create_react_agent(
    model=model,
    tools=[get_weather, web_search],
    prompt=(
        "You are a concise travel assistant.\n"
        "- Use web_search ONLY for facts you don't know (locations, events).\n"
        "- Use get_weather ONLY for current conditions.\n"
        "- If you can already answer, do NOT call any tool — just answer.\n"
        "- Keep answers to one or two sentences."
    ),
)
```

> ✅ The prompt is your highest-leverage knob. "Don't call a tool if you can already answer" alone often cuts tool calls (and cost/latency) substantially. Make the **stopping behavior explicit** — see [Agents › what makes a good agent](./04-agents.md).

**Dynamic prompts** (e.g., inject the user's name from state) are supported by passing a *callable* for `prompt`; in v1.0 this is done with middleware. Tools can also be filtered dynamically at runtime ([see Tools](./02-tools.md)).

### 4. Add memory (persistence across turns)

A bare agent forgets everything between `.invoke` calls. Attach a **checkpointer** and address a conversation by `thread_id`, and the agent remembers — the single biggest practical upgrade over the [legacy executor](./05-agent-executors.md):

```python
from langgraph.checkpoint.memory import MemorySaver

agent = create_react_agent(model, [get_weather, web_search], checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "user-42"}}   # identifies the conversation thread

agent.invoke({"messages": [("user", "Weather in Paris?")]}, config)
# Same thread_id -> the agent SEES the previous turn:
follow = agent.invoke({"messages": [("user", "And Tokyo?")]}, config)
print(follow["messages"][-1].content)   # understands "And Tokyo?" means weather
```

`MemorySaver` is in-memory (great for dev). For production use a durable checkpointer (e.g., Postgres/SQLite) — [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md). This same machinery powers **human-in-the-loop** pauses ([05 · HITL](../05-reasoning-patterns/05-human-in-the-loop.md)).

### 5. Stream the steps

For responsive UIs, stream the agent's progress instead of waiting for the final answer:

```python
# stream_mode="values" -> the full state after each node (watch messages accumulate)
for state in agent.stream(
    {"messages": [("user", "Weather where the Eiffel Tower is?")]},
    stream_mode="values",
):
    state["messages"][-1].pretty_print()   # newest message at each step

# stream_mode="updates" -> only WHAT CHANGED at each node (which node ran + its output)
for update in agent.stream({"messages": [("user", "Weather in Paris?")]}, stream_mode="updates"):
    for node_name, node_output in update.items():
        print(f"[{node_name}] produced {len(node_output['messages'])} message(s)")
# [agent] produced 1 message(s)    ← the tool-call request
# [tools] produced 1 message(s)    ← the observation
# [agent] produced 1 message(s)    ← the final answer
```

Streaming for **token-by-token** output uses `stream_mode="messages"` (or `astream_events`). This fine-grained, multi-mode streaming is exactly what the [legacy executor couldn't give you](./05-agent-executors.md). Async variants (`.ainvoke`, `.astream`) exist for all of the above and are what you'd use in a server.

---

## 🪜 When to Graduate to a Custom `StateGraph`

The prebuilt is excellent — until you need to reach **inside** the loop. The signal to graduate is wanting any of these:

```mermaid
flowchart TD
    P["create_react_agent<br/>(prebuilt: agent ↔ tools)"] -->|"need more control?"| Q{Which need?}
    Q -->|"custom state fields<br/>(counters, plans, scratch)"| G["✋ Custom StateGraph"]
    Q -->|"extra nodes<br/>(validate, grade, rewrite, summarize)"| G
    Q -->|"multi-step branching<br/>beyond agent↔tools"| G
    Q -->|"dedicated node PER tool<br/>(force list→schema→check→run)"| G
    Q -->|"none of the above"| Stay["👍 Stay on the prebuilt"]

    classDef stay fill:#dcfce7,stroke:#15803d,color:#000
    classDef grad fill:#fef3c7,stroke:#b45309,color:#000
    class Stay stay
    class G grad
```
*Notice the dividing line: the prebuilt gives you the **agent↔tools** cycle and nothing more. The moment your flow needs *other* nodes or *custom* state, you've outgrown it — and that's expected, not a failure.*

A hand-rolled ReAct graph is short and demystifies the prebuilt entirely:

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

tools = [get_weather, web_search]
model_with_tools = model.bind_tools(tools)   # bind tools so the model can request them

class State(TypedDict):
    # add_messages = append new messages instead of overwriting the list
    messages: Annotated[list, add_messages]

def call_model(state: State) -> dict:
    # The "agent" node: ask the model for the next step.
    return {"messages": [model_with_tools.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))     # runs requested tools, appends ToolMessages
builder.add_edge(START, "agent")
# tools_condition: if last AIMessage has tool_calls -> "tools", else -> END
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")             # the loop-back edge
graph = builder.compile()                      # (optionally checkpointer=...)

print(graph.invoke({"messages": [("user", "Weather in Paris?")]})["messages"][-1].content)
```

This **is** `create_react_agent`, unrolled. Now you can add a `validate` node before `tools`, a `grade_results` node after, custom `State` fields (a step counter, a running plan), or dedicated nodes per tool (the controlled [SQL pattern from 03](./03-toolkits.md)). That power is what [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md) and [07 · LangGraph Advanced](../07-langgraph-advanced/README.md) develop in full, and what [agentic RAG](../02-rag/08-agentic-rag.md) and the [research/coding agents](../12-projects/04-research-agent.md) are built on.

> ✅ **Rule of thumb:** prototype on `create_react_agent`; drop to a `StateGraph` the day you need a node that isn't "call model" or "run tools," or state that isn't just messages. Don't pre-build the custom graph "just in case" — start simple.

---

## 🌍 Real-World Connection

`create_react_agent` is the default starting point for most production agents today: a support copilot, a data-analysis assistant, a documentation Q&A bot. Teams ship the prebuilt + a checkpointer (memory) + tracing in an afternoon, then iterate on the *prompt and tool descriptions* — which is where almost all the quality lives. When a hard requirement appears — *"grade retrieved docs before answering,"* *"force a query-validation step,"* *"pause for human approval on writes"* — that's the cue to graduate to a custom `StateGraph`. The progression **prebuilt → custom graph** mirrors the journey of this whole section: start with the packaged loop, drop down for control exactly when you need it.

---

## ✅ Best Practices
- **Start with `create_react_agent`.** It's the right default for the overwhelming majority of agents.
- **Invest in the prompt** — persona, tool policy, and an explicit *when to stop*. Highest ROI knob you have.
- **Add a checkpointer + `thread_id`** for any multi-turn experience; use a durable one in prod.
- **Stream with the mode that fits** (`updates` for step UIs, `messages` for token output, `values` for full-state debugging).
- **Inspect `result["messages"]`** to debug — the whole ReAct trace is right there.
- **Graduate to a `StateGraph`** the moment you need custom nodes or state — and not before.

## ❌ Anti-Patterns
- ❌ **Hand-rolling a `StateGraph` before you need it.** Start with the prebuilt; add complexity only when a requirement forces it.
- ❌ **Skimping on the prompt** and then blaming the model for over-calling tools or never stopping.
- ❌ **Expecting memory without a checkpointer.** Each `.invoke` is amnesiac otherwise.
- ❌ **Treating the prebuilt as a black box.** It's a tiny graph — `print(graph.get_graph().draw_ascii())`, read the messages, understand it.
- ❌ **Cramming a non-ReAct workflow** (fixed multi-stage pipeline) into the prebuilt instead of using a chain or a purpose-built graph.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `GraphRecursionError` | Loop never terminates (model keeps calling tools) | Raise `recursion_limit` only if legitimately needed; fix the tool/prompt so results are actionable and it knows when to stop |
| Agent forgets prior turns | No checkpointer, or a new `thread_id` each call | Add `checkpointer=...` and reuse the same `thread_id` |
| Over-calls tools / never just answers | Prompt lacks a stopping rule | Add "answer directly if you already have enough; only use tools for missing info" |
| Wrong tool chosen | Too many/overlapping tools; weak descriptions | Trim tools; sharpen descriptions ([02](./02-tools.md)) |
| Tool error crashes the run | Unhandled exception in a tool | `ToolNode(tools, handle_tool_errors=...)`; raise `ToolException` for recoverable cases ([02](./02-tools.md)) |
| Need a step the prebuilt can't express | Outgrown agent↔tools | Build a custom `StateGraph` ([06 · LangGraph](../06-langgraph-fundamentals/README.md)) |
| `prompt=` keyword rejected | On LangChain v1.0 `create_agent` | Use `system_prompt=` (see version note) |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build & inspect.** Create a `create_react_agent` with `get_weather` and `web_search`. Ask a two-hop question and print `result["messages"]` with `.pretty_print()`. Identify each Reason/Act/Observe beat in the output.
2. **Tune the prompt.** Add a rule that forbids tool use when the model already knows the answer. Ask "What is the capital of France?" and confirm it answers with **zero** tool calls; then ask "What's the weather in Paris?" and confirm it **does** call a tool.
3. **Add memory.** Attach a `MemorySaver` and a `thread_id`. Ask about Paris, then ask "And Tokyo?" — verify the follow-up is understood as a weather question via context.
4. **Stream it.** Re-run with `stream_mode="updates"` and print which node ran at each step.
5. **Graduate.** Re-implement the agent as a custom `StateGraph` using `ToolNode` + `tools_condition`. Then add a tiny `pre_tools` node that prints `"about to run tools"` before the `tools` node — something the prebuilt can't express.

<details>
<summary>💡 Solution sketch (steps 3 & 5)</summary>

```python
# (3) Memory
from langgraph.checkpoint.memory import MemorySaver
agent = create_react_agent(model, [get_weather, web_search], checkpointer=MemorySaver())
cfg = {"configurable": {"thread_id": "demo"}}
agent.invoke({"messages": [("user", "Weather in Paris?")]}, cfg)
print(agent.invoke({"messages": [("user", "And Tokyo?")]}, cfg)["messages"][-1].content)

# (5) Custom graph with an extra node the prebuilt can't add
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

tools = [get_weather, web_search]
mwt = model.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def call_model(s): return {"messages": [mwt.invoke(s["messages"])]}
def pre_tools(s):  print("about to run tools"); return {}   # extra node!

b = StateGraph(State)
b.add_node("agent", call_model)
b.add_node("pre_tools", pre_tools)
b.add_node("tools", ToolNode(tools))
b.add_edge(START, "agent")
b.add_conditional_edges("agent", tools_condition, {"tools": "pre_tools", END: END})
b.add_edge("pre_tools", "tools")
b.add_edge("tools", "agent")
graph = b.compile()
```
Step 5 is the punchline: once it's a `StateGraph`, inserting nodes is trivial — and *that* is the whole reason to graduate.
</details>

---

## 🎯 Key Takeaways
- **ReAct = reason + act interleaved** — think, do, observe, let the observation reshape the next thought. Grounded *and* adaptive.
- The modern implementation uses native [tool calling](./01-tool-calling-and-function-calling.md) (no fragile "Thought:/Action:" text-parsing) and lives entirely in the **message list**.
- **`create_react_agent`** builds a tiny graph: `agent` node ↔ `tools` (`ToolNode`) with a `tools_condition` edge — your hand-written loop, packaged.
- Add **memory** with a checkpointer + `thread_id`; **stream** steps via `stream_mode`; **debug** by reading `result["messages"]`.
- **Graduate to a custom `StateGraph`** when you need nodes beyond "call model / run tools" or state beyond messages — the prebuilt is the floor, not the ceiling.

## 🔗 Related Topics
- ← [04 · Agents](./04-agents.md) · [05 · Agent Executors](./05-agent-executors.md) — the concept and its legacy runtime.
- ← [01 · Tool Calling](./01-tool-calling-and-function-calling.md) — the loop ReAct automates.
- → [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md) — build the custom graph you graduate to.
- → [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) — durable memory for production agents.
- → [05 · Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md) — pause the loop for approval.
- → [02 · Agentic RAG](../02-rag/08-agentic-rag.md) · [Projects 04–05](../12-projects/04-research-agent.md) — ReAct agents in real systems.
- 📒 [Agents cheatsheet](../cheatsheets/agents-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: What is the ReAct pattern?** *Interleaving reasoning and acting: the model reasons about what to do, takes an action (tool call), observes the result, and uses it to inform the next reasoning step — looping until it answers. It beats pure reasoning (ungrounded) and pure acting (unreflective).*
- **Q: How is modern ReAct different from the original?** *The original prompted the model to emit "Thought/Action/Observation" as text and parsed it (brittle). Modern ReAct uses native tool calling, so the "act" is structured data — far more robust.*
- **Q: What does `create_react_agent` build?** *A two-node LangGraph — an `agent` node (the model bound to tools) and a `tools` node (`ToolNode`) — connected by a conditional edge (`tools_condition`) that loops back while the model requests tools and exits when it answers.*
- **Q: How do you give a prebuilt agent memory?** *Pass a checkpointer (e.g. `MemorySaver`, or a durable store in prod) and invoke with a `thread_id`; reusing the thread id lets the agent see prior turns.*
- **Q: When do you move off the prebuilt to a custom `StateGraph`?** *When you need nodes beyond "call model / run tools" (validation, grading, summarization, per-tool nodes) or custom state beyond messages, or non-trivial branching.*
- **Q: What's the stopping condition?** *Keep looping while the latest `AIMessage` contains `tool_calls`; stop when it doesn't (plus a recursion/iteration cap as a circuit breaker).*
- Source paper: *ReAct: Synergizing Reasoning and Acting in LMs* (Yao et al., 2022). Official docs: [LangGraph — `create_react_agent`](https://langchain-ai.github.io/langgraph/reference/prebuilt/#langgraph.prebuilt.chat_agent_executor.create_react_agent), [LangGraph — Agents](https://langchain-ai.github.io/langgraph/agents/overview/).
