# Agents

> **Level:** 🟡 Intermediate
> **Section:** 03-tools-and-agents · **Prerequisites:** [01 · Tool Calling](./01-tool-calling-and-function-calling.md), [02 · Tools](./02-tools.md), [03 · Toolkits](./03-toolkits.md)
> **You'll be able to:** explain precisely what an agent is, the reason/act/observe cycle, and why the modern path runs on LangGraph.

## 📌 What You'll Learn
- The one-sentence definition: **agent = LLM + tools + a loop that lets the model decide actions until done.**
- The **reason → act → observe** cycle, and what makes the loop *terminate*.
- A short, honest history: legacy `initialize_agent`/agent types, and why they've been superseded.
- What separates a *good* agent from a flailing one: clear tools, sharp prompts, and hard stopping conditions.

---

## 🧠 Intuition First (Why This Exists)

A **chain** ([LCEL](../01-langchain-core/06-chains-and-lcel.md)) is a fixed pipeline: prompt → model → parse, every time, in the same order. You, the engineer, decided the control flow up front. That's perfect when the steps are known.

But many real tasks aren't a fixed pipeline. *"Research this competitor and write a one-paragraph summary"* might take one web search or seven; it might need to read a page, realize it's irrelevant, and search again. You can't hard-code that flow — the number and order of steps **depend on what the model discovers along the way**.

An **agent** hands the *control flow itself* to the model. Instead of you scripting "do A, then B," you give the model a set of [tools](./02-tools.md) and a goal, and let **it** decide — at each step — what to do next, looping until it judges the task complete.

> 🧠 **The analogy.** A chain is a **recipe**: fixed steps, same every time. An agent is a **cook** with a goal ("make dinner from what's in the fridge") and equipment (the tools). The cook *looks* (observe), *decides* what to do next (reason), *does it* (act), tastes the result (observe again), and repeats until dinner's done. You didn't write the steps — you provided the kitchen and the objective. The trade-off is right there in the metaphor: more flexible, but less predictable, and you'd better have a smoke alarm (a stopping condition).

You already built the engine of an agent by hand in [Tool Calling](./01-tool-calling-and-function-calling.md): the `while`-loop that keeps calling the model and executing tools until the model returns plain text. **That loop, plus a stopping condition, *is* an agent.** Everything else is ergonomics, safety, and state.

---

## 🏗️ Mental Model — The Agent Loop

```mermaid
stateDiagram-v2
    [*] --> Reason: user goal + tools
    Reason --> Act: model emits tool call(s)
    Reason --> Done: model emits final answer (no tool calls)
    Act --> Observe: tool(s) executed
    Observe --> Reason: results appended to context
    Done --> [*]

    note right of Reason
      LLM decides: another action,
      or am I finished?
    end note
    note right of Act
      App runs the requested tool(s).
      Model never executes anything.
    end note
```
*Notice the single decision point: every time control returns to **Reason**, the model chooses **Act again** or **Done**. The arrow `Reason → Done` (the model answers with no tool calls) is the only exit — which is exactly why a confused model can loop forever without a cap.*

The defining property of an agent is that **loop-back edge**: `Observe → Reason`. A chain is a straight line; an agent is a line *with a cycle*, and the model controls how many times you go around. That's the whole conceptual leap.

A clean way to hold all of it:

> **Agent = `f(LLM, tools, prompt, stopping_condition)` run as a loop.**
> - **LLM** — the reasoner that decides.
> - **tools** — the actions it can take ([02](./02-tools.md)).
> - **prompt** — the goal, persona, and rules of engagement.
> - **stopping condition** — when to halt (model says done, or a hard cap trips).

---

## ⚙️ How It Works — Reason · Act · Observe (ReAct)

The dominant agent pattern is **ReAct** = **Rea**son + **Act**, interleaved. The model alternates between *thinking* about what to do and *doing* it, using each observation to inform the next thought. (The full pattern and the modern prebuilt get a dedicated deep-dive in [06 · ReAct Agents](./06-react-agents.md) — here we build the intuition.)

```mermaid
flowchart TD
    G["🎯 Goal: 'What's the weather where the Eiffel Tower is?'"] --> R1
    R1["🤔 Reason: I need the location, then its weather"] --> A1["🔧 Act: search('Eiffel Tower location')"]
    A1 --> O1["👀 Observe: 'Paris, France'"]
    O1 --> R2["🤔 Reason: now get Paris weather"]
    R2 --> A2["🔧 Act: get_weather('Paris')"]
    A2 --> O2["👀 Observe: '18°C, light rain'"]
    O2 --> R3["🤔 Reason: I have everything I need"]
    R3 --> F["✅ Answer: 'It's 18°C and lightly raining in Paris.'"]

    classDef reason fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef act fill:#dcfce7,stroke:#15803d,color:#000
    classDef obs fill:#fef3c7,stroke:#b45309,color:#000
    class R1,R2,R3 reason
    class A1,A2 act
    class O1,O2 obs
```
*Notice how each observation **feeds the next reasoning step** — the agent couldn't ask for Paris's weather until the search told it the tower is in Paris. This data-dependency between steps is exactly why a static chain can't express the task: you don't know step 2 until step 1 runs.*

### What actually terminates the loop?

This deserves its own moment, because runaway loops are the #1 way agents go wrong:

1. **Natural completion** — the model returns an `AIMessage` with **no** `tool_calls`. It has decided it's done; the loop exits and that message is the answer. (This is the healthy path.)
2. **Iteration cap** — a hard limit on how many reason→act cycles are allowed (`max_iterations` in the legacy executor; LangGraph's `recursion_limit`). Prevents infinite loops when the model gets stuck re-calling a tool.
3. **Time / budget cap** — wall-clock or token ceiling.
4. **Explicit terminal tool** — sometimes a "finish"/"submit_answer" tool the model must call to end.

> 🐛 **Never run an agent without a cap.** A model that misreads a tool result can re-call the same failing tool indefinitely, burning tokens and money until something else stops it. The cap is not optional — it's a circuit breaker.

---

## 🕰️ A Short, Honest History (and why it matters)

You will encounter old tutorials and Stack Overflow answers using APIs that **no longer represent best practice**. Recognizing them saves hours of confusion.

```mermaid
flowchart LR
    A["2022–23<br/>initialize_agent(...)<br/>AgentType.ZERO_SHOT_REACT_DESCRIPTION<br/>(prompt-parsed 'Thought/Action/Observation' text)"]
    B["2023–24<br/>create_react_agent / create_tool_calling_agent<br/>+ AgentExecutor<br/>(constructor + a runtime loop)"]
    C["2024+<br/>LangGraph: create_react_agent (prebuilt)<br/>or a custom StateGraph<br/>(loop as an explicit graph)"]
    A --> B --> C
    classDef old fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef mid fill:#fef3c7,stroke:#b45309,color:#000
    classDef new fill:#dcfce7,stroke:#15803d,color:#000
    class A old
    class B mid
    class C new
```
*Notice the trajectory: from **parsing free-text** ("Thought:/Action:") the model emitted, to **native tool calling**, to representing **the loop itself as an inspectable graph**. Each step traded magic for control.*

- **`initialize_agent` + `AgentType.*`** (legacy). The earliest API. It relied on **prompt-format parsing** — the model wrote `Thought: ... Action: ... Action Input: ...` as *text*, and a regex parser pulled out the action. Brittle (one stray token broke parsing) and predates reliable native tool calling. **Deprecated. Don't use in new code.**
- **`create_*_agent` + `AgentExecutor`** (transitional). Replaced text-parsing with native [tool calling](./01-tool-calling-and-function-calling.md) and split "build the agent" from "run the loop" (`AgentExecutor`). A real improvement — covered in depth in [05 · Agent Executors](./05-agent-executors.md) — but the executor is an *opaque* loop: hard to add custom state, persistence, or a human-approval pause.
- **LangGraph** (current). The agent loop is modeled as an explicit **graph** with state, so you can inspect it, persist it, pause it for human input, stream every step, and customize control flow. The prebuilt `create_react_agent` from `langgraph.prebuilt` gives you a production-grade ReAct agent in one call; when you need more, you drop to a custom `StateGraph`. **This is where you build today.**

> 🧩 **Version note (LangChain v1.0+).** v1.0 introduces `create_agent` in `langchain.agents` as the new standard front door — it runs on LangGraph and adds a **middleware** system for customizing the loop. Conceptually it's the same agent loop with a cleaner extension model. This handbook teaches the LangGraph `create_react_agent` path (per our [conventions](../CONVENTIONS.md)); the *ideas* here — reason/act/observe, stopping conditions, good tools and prompts — are exactly what `create_agent` runs too.

**Why we still teach the legacy bits:** not to use them, but so you can *read* the mountain of existing code and tutorials written against them, and migrate confidently ([05](./05-agent-executors.md) has a migration note).

---

## 💻 The Smallest Real Agent

We won't reteach the API here — the deep dive is [06](./06-react-agents.md) — but seeing how little it takes drives home that an agent really is "the loop, packaged":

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
    """Search the web for up-to-date information."""
    return "The Eiffel Tower is in Paris, France."

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# This single call wires up the reason→act→observe loop, a tool node, the
# stopping condition (stop when the model emits no tool calls), and a cap.
agent = create_react_agent(
    model=model,
    tools=[get_weather, web_search],
    prompt="You are a helpful assistant. Use tools when you need live facts.",
)

result = agent.invoke({"messages": [("user", "What's the weather where the Eiffel Tower is?")]})
print(result["messages"][-1].content)
# -> "It's 18°C with light rain in Paris."
```

Behind that one constructor is exactly the loop from the diagrams: it searches to find Paris, observes, reasons, fetches the weather, observes, and answers — choosing the number of steps on its own.

---

## 🌟 What Makes a *Good* Agent

The framework gives you a loop; **you** make it reliable. Three levers, in order of impact:

```mermaid
flowchart LR
    P["📝 Sharp prompt<br/>goal · persona · rules · when to stop"] --> Q["Quality agent"]
    T["🔧 Few, distinct tools<br/>clear descriptions, validated inputs"] --> Q
    S["🛑 Hard stopping conditions<br/>iteration / time / budget caps"] --> Q
    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    class Q good
```

1. **Clear, distinct tools.** The model routes far better among 5 sharp, single-purpose tools than 25 overlapping ones. Tool *descriptions* are prompt engineering (see [02 · Tools](./02-tools.md)). Too many tools is a leading cause of wrong-tool errors.
2. **A prompt that sets the rules of engagement.** State the goal, the persona, *which* tools to prefer when, and — crucially — **when to stop and answer**. "If you can answer from what you already have, do not call more tools."
3. **Hard stopping conditions.** Iteration/time/budget caps (above). Always present in production.

And two more that separate demos from products: **observability** (trace every reason/act/observe step — [LangSmith](../10-observability-and-evaluation/01-langsmith.md)) and **human-in-the-loop** for risky actions (pause before `delete_*`/`refund_*` — [05](../05-reasoning-patterns/05-human-in-the-loop.md)).

> ✅ **Heuristic — do you even need an agent?** If the steps are known and fixed, write a **[chain](../01-langchain-core/06-chains-and-lcel.md)** — it's cheaper, faster, and predictable. Reach for an agent only when *the control flow genuinely depends on intermediate results*. Many "agents" in the wild should have been chains.

---

## 🌍 Real-World Connection

A research agent answering "Summarize the latest on solid-state batteries" is the loop in production: it searches, reads, decides whether it has enough, searches again with a refined query, and finally writes — taking a *different number of steps for every question*. A coding agent does the same with `read_file`/`run_tests`/`write_file`: edit, run tests, observe failures, fix, repeat until green. Both are unthinkable as static chains, because step *N* is unknowable until step *N−1* runs. Both also live or die on the three levers above — and on a cap, because a coding agent stuck on a flaky test will otherwise "fix" it forever. These exact systems are built end-to-end in [Projects 04–05](../12-projects/04-research-agent.md).

---

## ✅ Best Practices
- **Prefer a chain unless the flow is dynamic.** Agents cost more and behave less predictably. Earn the agent.
- **Give few, sharp, well-described tools.** Routing quality drops as tool count and overlap rise.
- **Write the stopping behavior into the prompt** *and* set a hard cap. Belt and suspenders.
- **Always cap iterations/time/budget.** No exceptions in production.
- **Trace everything.** You cannot debug an agent you can't see; wire up observability from day one.
- **Build on LangGraph** (prebuilt `create_react_agent`, then custom `StateGraph`). Skip legacy `initialize_agent` in new code.

## ❌ Anti-Patterns
- ❌ **Agentifying a fixed pipeline.** If you know the steps, a chain is the right tool.
- ❌ **The kitchen-sink toolbox.** 30 tools "for flexibility" tanks routing accuracy and inflates cost.
- ❌ **No stopping condition.** Invites infinite loops and runaway bills.
- ❌ **`initialize_agent` in 2024+ code.** Legacy text-parsing; brittle and superseded.
- ❌ **A vague prompt** ("you are a helpful agent") with no guidance on tool choice or when to stop.
- ❌ **Running blind** (no tracing). When it misbehaves you'll have no idea *why* it took that action.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Agent loops forever / huge bill | No stopping condition; model re-calls a failing tool | Set `recursion_limit`/`max_iterations`; improve the tool so its result is actionable |
| Picks the wrong tool | Too many/overlapping tools; weak descriptions | Cut the toolset; sharpen descriptions; consider routing to sub-agents |
| Calls tools when it could just answer | Prompt doesn't tell it when to stop | Add "answer directly if you already have enough; only use tools for missing info" |
| Behaves unpredictably across runs | Non-zero temperature; ambiguous goal | Lower temperature for tool-using agents; tighten the prompt's goal & rules |
| "Why did it do that?" is unanswerable | No tracing | Enable [LangSmith](../10-observability-and-evaluation/01-langsmith.md)/tracing to see each reason/act/observe step |
| Old tutorial code won't run | Uses deprecated `initialize_agent`/`AgentType` | Migrate to LangGraph `create_react_agent` ([06](./06-react-agents.md)); see migration note in [05](./05-agent-executors.md) |

---

## 🛠️ Exercise / Mini-Challenge

**No new framework — reason about the concept.**

1. **Chain or agent?** For each task, decide and justify in one line: (a) translate a fixed field from English to French; (b) "book me the cheapest flight to Lisbon next month under $400"; (c) extract name+email from a contact form; (d) "investigate why our error rate spiked and summarize the likely cause." *(Hint: dynamic, result-dependent flow ⇒ agent; fixed steps ⇒ chain.)*
2. **Trace the loop by hand.** For task (b), sketch a plausible reason→act→observe trace (which tools, in what order, and what each observation changes about the next step). Mark exactly where the loop would terminate.
3. **Design the stop.** List three stopping conditions you'd set for task (d) and what each protects against.

<details>
<summary>💡 Answer sketch</summary>

(1) **a = chain** (single fixed transform), **b = agent** (search → compare → maybe re-search → book; step count unknown), **c = chain** (one structured-extraction step), **d = agent** (investigation branches on what the logs reveal).
(2) e.g. `search_flights(Lisbon, <dates>)` → observe options → `filter(<$400)` → observe none under budget → `search_flights(±3 days)` → observe a $380 fare → `book(...)` → done. Terminates when the model returns a confirmation with no further tool call.
(3) iteration cap (stuck-loop), time cap (don't hang the on-call engineer), and human approval before any *write/remediation* action (don't let it "fix" prod unsupervised).
</details>

---

## 🎯 Key Takeaways
- **Agent = LLM + tools + a loop where the model decides the next action until done.** It's the [tool-calling loop](./01-tool-calling-and-function-calling.md) plus a stopping condition.
- The signature move is the **`Observe → Reason` loop-back**: a chain is a line, an agent is a line with a cycle the *model* controls.
- The dominant pattern is **ReAct** — reason and act interleaved, each observation feeding the next decision.
- **History:** `initialize_agent` (text-parsing, legacy) → `AgentExecutor` (native tool calling) → **LangGraph** (the loop as a graph: control, state, persistence, HITL). Build on the last one.
- A good agent comes from **few sharp tools + a prompt that says when to stop + hard caps + tracing** — and from *not* using an agent when a chain would do.

## 🔗 Related Topics
- ← [01 · Tool Calling](./01-tool-calling-and-function-calling.md) — the loop you're now automating.
- → [05 · Agent Executors](./05-agent-executors.md) — the legacy runtime loop and why LangGraph wins.
- → [06 · ReAct Agents](./06-react-agents.md) — the pattern + the modern prebuilt, with full code.
- → [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md) — the graph engine under modern agents.
- → [05 · Reasoning Patterns](../05-reasoning-patterns/README.md) — planning, reflection, self-correction, HITL.
- → [Projects 04–05](../12-projects/04-research-agent.md) — research & coding agents end-to-end.

## 📚 Interview Notes / Further Reading
- **Q: What is an agent, in one sentence?** *An LLM given tools and a goal, run in a loop where the model itself decides the next action at each step until it judges the task complete.*
- **Q: When should you use an agent vs. a chain?** *Use a chain when the steps are known and fixed; use an agent only when the control flow depends on intermediate results. Agents cost more and are less predictable.*
- **Q: What is the ReAct pattern?** *Reason + Act interleaved: the model thinks about what to do, takes an action via a tool, observes the result, and uses it to decide the next step — looping until done.*
- **Q: Why has the field moved from `initialize_agent`/`AgentExecutor` to LangGraph?** *To replace an opaque loop with an explicit, inspectable state graph that supports custom control flow, persistence, streaming, and human-in-the-loop — things the old executor couldn't cleanly provide.*
- **Q: How do you stop an agent from looping forever?** *A hard iteration/recursion cap, plus time/budget limits, plus a prompt that instructs it to answer once it has enough — never rely on natural completion alone.*
- Official docs: [LangChain — Agents](https://python.langchain.com/docs/concepts/agents/), [LangGraph — Agentic concepts](https://langchain-ai.github.io/langgraph/concepts/).
