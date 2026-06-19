# Multi-Step Reasoning

> **Level:** 🟡 Intermediate
> **Section:** 05-reasoning-patterns · **Prerequisites:** [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md), [01 · Prompts & Templates](../01-langchain-core/03-prompts-and-prompt-templates.md), [01 · Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** explain why a single LLM call underperforms on hard tasks, decompose problems into steps, apply Chain-of-Thought / ReAct / least-to-most, and tell prompt-level reasoning apart from orchestration-level reasoning.

## 📌 What You'll Learn
- Why a **single LLM call** is often not enough — the mechanics of *why* "think then answer" beats "answer."
- How to **decompose** a complex task into steps the model can actually handle.
- **Chain-of-Thought (CoT)**, **ReAct** (reason + act), and **least-to-most** prompting — what each is and when to reach for it.
- The idea of giving the model **"room to think"** — and why hidden reasoning tokens matter.
- The pivotal distinction between **prompt-level** reasoning (inside one call) and **orchestration-level** reasoning (across many calls / graph nodes).

---

## 🧠 Intuition First (Why This Exists)

Ask a person a hard question and they don't blurt the answer — they think. They scribble, list sub-problems, check a fact, revise. A large language model, by default, does the opposite: you give it a prompt and it commits to an answer **one token at a time, left to right, with no take-backs.** Each token is sampled from the probabilities induced by everything *before* it. There is no scratchpad, no "wait, let me reconsider," no separate planning phase — unless you *build one*.

That single-pass design is fine for easy tasks ("translate this sentence", "what's the capital of France"). It falls apart on tasks that need **several dependent reasoning steps**, because the model is forced to produce the conclusion *before it has done the work that justifies it*.

> 🧠 **The analogy.** Imagine being asked a multi-step math word problem and forced to **say the final number first, then explain.** You'd guess, then rationalize. That's a single LLM call on a hard task. Now imagine being allowed to **work it out on paper first, then state the answer.** Same brain, vastly better results. Multi-step reasoning is the art of giving the model that paper — and sometimes a calculator, a search engine, and a plan to go with it.

There are two distinct ways to give it that "paper," and confusing them is the most common mistake in this area:

- **Prompt-level reasoning** — make the model *think out loud within a single call* before answering (Chain-of-Thought). The reasoning is just more generated tokens in the same response.
- **Orchestration-level reasoning** — make the model take *many calls*, each a discrete step, with code (or a graph) deciding what happens between them: call a tool, validate, loop, branch. The reasoning lives in the **control flow around the model**, not inside one response.

Most of this *section* is about orchestration-level reasoning (planning, reflection, self-correction are all multi-call loops). This *file* starts at the prompt level because it's the foundation — and then shows exactly where the prompt level runs out and orchestration takes over.

---

## 🏗️ Mental Model — One Shot vs. Many Steps

```mermaid
flowchart LR
    subgraph SINGLE["❌ Single-shot (hard task)"]
        direction TB
        Q1["Complex question"] --> M1["🤖 LLM (one pass)"]
        M1 --> A1["Answer<br/>(guessed, then rationalized)"]
    end

    subgraph MULTI["✅ Multi-step"]
        direction TB
        Q2["Complex question"] --> S1["Step 1: understand /<br/>decompose"]
        S1 --> S2["Step 2: solve sub-problem<br/>(maybe call a tool)"]
        S2 --> S3["Step 3: combine /<br/>verify"]
        S3 --> A2["Answer<br/>(derived, grounded)"]
    end

    classDef bad fill:#fde2e4,stroke:#b91c1c,color:#000
    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    class Q1,M1,A1 bad
    class Q2,S1,S2,S3,A2 good
```
*Notice the failure mode on the left isn't "the model is dumb" — it's that the architecture forces a conclusion before the work. On the right, each step's output becomes the next step's input, so the final answer is *derived* rather than *guessed*.*

The key realization: **transformer decoders do a fixed amount of computation per token.** A token is the model's only unit of "thinking time." If a problem needs ten reasoning steps but the answer is one token, the model has ten steps' worth of work to do and one token to do it in. Giving it room to *emit intermediate tokens* (CoT) or *take more calls* (orchestration) literally buys it more computation. That's not a metaphor — it's the mechanical reason these patterns work.

> 🧠 **Tokens are think-time.** Reasoning tokens (whether visible CoT or a model's hidden reasoning trace) are *compute you're spending so the answer doesn't have to be guessed in one step.* "Room to think" = "more forward passes before committing."

---

## ⚙️ How It Works

### Pattern 1 — Chain-of-Thought (CoT): think *then* answer

The simplest, most famous trick: ask the model to **show its reasoning before the answer.** Wei et al. (2022) showed this dramatically improves multi-step tasks (math, logic, multi-hop QA). The reasoning tokens give the model the intermediate computation it otherwise can't do.

```mermaid
flowchart TD
    P["Prompt:<br/>'...Let's think step by step.'"] --> R1["💭 Step 1 reasoning token(s)"]
    R1 --> R2["💭 Step 2 reasoning..."]
    R2 --> R3["💭 Step 3 reasoning..."]
    R3 --> F["✅ Final answer<br/>(conditioned on all the reasoning above)"]

    classDef think fill:#fef3c7,stroke:#b45309,color:#000
    classDef ans fill:#dcfce7,stroke:#15803d,color:#000
    class R1,R2,R3 think
    class F ans
```
*Notice the final answer token is generated **after** all the reasoning tokens — so it is conditioned on them. The reasoning isn't decoration; it changes the probability distribution the answer is sampled from.*

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# ❌ Single-shot: forces the answer with no room to work.
direct = ChatPromptTemplate.from_template("Q: {q}\nAnswer with just the number.")
print((direct | model | StrOutputParser()).invoke({
    "q": "A shop had 23 apples. It sold 7 in the morning and twice that many "
         "in the afternoon, then received a delivery of 15. How many now?"
}))
# Often wrong on harder variants — it has to compute everything in one token.

# ✅ Chain-of-Thought: explicit room to reason, THEN the answer.
cot = ChatPromptTemplate.from_template(
    "Q: {q}\n"
    "Think step by step, showing each calculation. "
    "Then on the last line write: 'ANSWER: <number>'."
)
print((cot | model | StrOutputParser()).invoke({
    "q": "A shop had 23 apples. It sold 7 in the morning and twice that many "
         "in the afternoon, then received a delivery of 15. How many now?"
}))
# 23 - 7 = 16; afternoon sold 2*7 = 14 -> 16 - 14 = 2; +15 delivery -> 17
# ANSWER: 17
```

> 🧩 **A modern nuance: reasoning models.** Newer "reasoning" models (and Claude's *extended thinking*) do CoT *internally* — they emit a hidden reasoning trace before the visible answer. With those, you often *don't* prompt "think step by step"; you enable a thinking budget and let the model deliberate. The principle is identical (spend tokens before committing); only *who writes the CoT* changes — you, or the model's built-in reasoning phase. Either way, **don't parse a model's hidden reasoning as if it were the answer** — read the final answer.

**When CoT struggles:** the reasoning is still *ungrounded* — the model can reason fluently toward a wrong premise (it has no calculator, no source of truth). For arithmetic it can slip; for facts it can confidently hallucinate a step. That limitation is exactly what the next pattern fixes.

### Pattern 2 — ReAct: reason **and act** (interleave thinking with tools)

CoT lets the model think; **ReAct** (Yao et al., 2022) lets it *think and then check reality.* It interleaves **Reason → Act (call a tool) → Observe (read the result) → Reason → …**, so each thought can be grounded by an action's result. You met this as the engine of [ReAct agents](../03-tools-and-agents/06-react-agents.md); here we frame it as a *reasoning pattern* — the bridge from prompt-level CoT to orchestration-level loops.

```mermaid
flowchart TD
    G["🎯 'What's the population density of the country<br/>whose capital is Canberra?'"] --> T1["💭 Reason: I need the country, its population, its area."]
    T1 --> A1["🔧 Act: search('capital Canberra')"]
    A1 --> O1["👀 Observe: 'Australia'"]
    O1 --> T2["💭 Reason: now get Australia's population & area."]
    T2 --> A2["🔧 Act: search('Australia population area')"]
    A2 --> O2["👀 Observe: '~26.6M, 7.69M km²'"]
    O2 --> T3["💭 Reason: density = 26.6M / 7.69M ≈ 3.46 /km²"]
    T3 --> F["✅ '~3.5 people per km².'"]

    classDef r fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef a fill:#dcfce7,stroke:#15803d,color:#000
    classDef o fill:#fef3c7,stroke:#b45309,color:#000
    classDef ans fill:#e9d5ff,stroke:#7c3aed,color:#000
    class T1,T2,T3 r
    class A1,A2 a
    class O1,O2 o
    class F ans
```
*Notice each **Observe** feeds the next **Reason** — the loop is grounded by real tool results, not just the model's priors. CoT thinks in a vacuum; ReAct thinks against the world. This is the first step from prompt-level reasoning into orchestration: the loop is now controlled by code that runs tools and feeds results back.*

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def search(query: str) -> str:
    """Look up a fact on the web."""
    facts = {
        "capital Canberra": "The country with capital Canberra is Australia.",
        "Australia population area": "Australia: population ~26.6M, area ~7.69M km².",
    }
    return facts.get(query, "No result.")

# create_react_agent IS the orchestration of the diagram above: it loops
# reason->act->observe until the model answers with no tool call. See 03/06-react-agents.
agent = create_react_agent(
    model=ChatAnthropic(model="claude-sonnet-4-6", temperature=0),
    tools=[search],
    prompt="Reason step by step. Use `search` for facts you don't know. "
           "Stop and answer once you have enough.",
)
out = agent.invoke({"messages": [
    ("user", "What's the population density of the country whose capital is Canberra?")
]})
print(out["messages"][-1].content)   # ~3.5 people per km²
```

> 🧠 **CoT vs ReAct in one line:** CoT = *think harder* (more reasoning tokens, no grounding). ReAct = *think and check* (reasoning grounded by tool results). Use CoT for self-contained reasoning (math, logic on given facts); use ReAct the moment the task needs **information or computation the model can't reliably produce itself.**

### Pattern 3 — Least-to-Most: solve easy sub-problems first

For tasks with a natural difficulty gradient, **least-to-most** prompting (Zhou et al., 2022) does decomposition explicitly in two phases: **(1) decompose** the problem into a sequence of simpler sub-problems, then **(2) solve them in order, feeding each answer into the next.** It's CoT with an explicit "break it down first" stage — and it generalizes better to problems harder than any single example you showed.

```mermaid
flowchart TD
    P["Hard problem"] --> D["🧩 Decompose:<br/>list sub-problems q1, q2, q3<br/>(easiest → hardest)"]
    D --> S1["Solve q1 → a1"]
    S1 --> S2["Solve q2 (given a1) → a2"]
    S2 --> S3["Solve q3 (given a1,a2) → a3 = answer"]

    classDef d fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef s fill:#dcfce7,stroke:#15803d,color:#000
    class D d
    class S1,S2,S3 s
```
*Notice the two-phase shape: **plan the sub-problems, then chain their solutions.** Each solved sub-problem is context for the next — earlier answers literally appear in the later prompts.*

```python
# Phase 1: decompose (one call) -> Phase 2: solve sub-problems in sequence (more calls).
# This is already ORCHESTRATION-level: code drives the two phases and threads answers through.
from langchain_core.output_parsers import JsonOutputParser

decompose = ChatPromptTemplate.from_template(
    "Break this problem into 2-4 ordered sub-questions (easiest first). "
    'Return JSON: {{"subquestions": ["...", "..."]}}\n\nProblem: {problem}'
)
solve = ChatPromptTemplate.from_template(
    "Context so far:\n{context}\n\nNow answer ONLY this sub-question concisely: {subq}"
)

problem = "If a train leaves at 14:30 going 80 km/h and the destination is 200 km away, " \
          "and it stops 15 minutes en route, what time does it arrive?"

subqs = (decompose | model | JsonOutputParser()).invoke({"problem": problem})["subquestions"]
context = ""
for sq in subqs:                      # solve least → most, accumulating context
    ans = (solve | model | StrOutputParser()).invoke({"context": context, "subq": sq})
    context += f"\nQ: {sq}\nA: {ans}"
print(context)   # the final sub-answer is the solution; the trace is fully auditable
```

> ✅ Least-to-most shines when sub-problems **build on each other** and when the target problem is *harder* than your examples. If sub-problems are independent, you don't need the ordering — just decompose and solve (and consider running them in parallel via `RunnableParallel` / a fan-out graph).

### The dividing line: prompt-level vs orchestration-level reasoning

Everything above lives on a spectrum. The single most useful mental model in this file:

```mermaid
flowchart LR
    subgraph PROMPT["🟡 Prompt-level reasoning (inside ONE call)"]
        direction TB
        CoT["Chain-of-Thought:<br/>reasoning = generated tokens<br/>in the same response"]
    end
    subgraph ORCH["🟢 Orchestration-level reasoning (across MANY calls)"]
        direction TB
        L["Loop / branch in CODE or a GRAPH:<br/>call → tool → validate → loop<br/>(ReAct, plan-execute, reflect, correct)"]
    end
    CoT -->|"task needs tools, validation,<br/>branching, or revision"| L

    classDef p fill:#fef3c7,stroke:#b45309,color:#000
    classDef o fill:#dcfce7,stroke:#15803d,color:#000
    class CoT p
    class L o
```
*Notice the trigger to cross the line: the moment reasoning must involve **something other than generating more text** — running a tool, checking a result, branching on an outcome, looping to revise — you've left prompt-level and entered orchestration-level. CoT can't call a calculator; an orchestrated loop can.*

| | **Prompt-level** (CoT) | **Orchestration-level** (loops/graphs) |
|---|---|---|
| Where reasoning lives | Tokens in one response | Control flow across many calls |
| Can use tools mid-reasoning? | No | Yes |
| Can validate & retry? | No | Yes (this is [self-correction](./04-self-correction.md)) |
| Can branch on outcomes? | Only via generated text | Yes (conditional edges) |
| Cost | One call | Several calls (more tokens/latency) |
| Observability | One trace | Step-by-step, inspectable |
| Built with | Prompt engineering | [LangGraph](../06-langgraph-fundamentals/) (`StateGraph`, conditional edges) |

> 🧠 **Don't over-orchestrate, and don't under-orchestrate.** If a clean CoT prompt solves it reliably, *don't* build a graph — that's wasted complexity. But if you find yourself writing ever-longer prompts begging the model to "also check X, and if Y then Z, and verify W" — that's the universe telling you the reasoning belongs in **orchestration** (code/graph), where each concern is a discrete, testable, observable step. The rest of this section is the orchestration toolbox: [planning](./02-planning.md), [reflection](./03-reflection.md), [self-correction](./04-self-correction.md), [human-in-the-loop](./05-human-in-the-loop.md).

---

## 💻 Code Examples — orchestration-level reasoning as a graph

Here's the smallest *orchestration-level* multi-step reasoner: a LangGraph that **decomposes**, then **solves each sub-step in a loop**, then **synthesizes**. This is the seed every later pattern in the section grows from (it's why cycles are central — see [conditional edges](../06-langgraph-fundamentals/04-conditional-edges.md)).

```python
from typing import Annotated, TypedDict
import operator
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langgraph.graph import StateGraph, START, END

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

class ReasonState(TypedDict):
    task: str
    steps: list[str]                          # the decomposed plan
    cursor: int                               # which step we're on
    # operator.add appends; each solved step accumulates (a reducer — see 06/05)
    findings: Annotated[list[str], operator.add]
    answer: str

def decompose(state: ReasonState) -> dict:
    prompt = ChatPromptTemplate.from_template(
        'Break the task into 2-4 ordered steps. Return JSON {{"steps": ["...","..."]}}.'
        "\n\nTask: {task}"
    )
    steps = (prompt | model | JsonOutputParser()).invoke({"task": state["task"]})["steps"]
    return {"steps": steps, "cursor": 0}

def solve_step(state: ReasonState) -> dict:
    i = state["cursor"]
    prompt = ChatPromptTemplate.from_template(
        "Task: {task}\nFindings so far:\n{ctx}\n\nNow do step {n}: {step}\nBe concise."
    )
    out = (prompt | model | StrOutputParser()).invoke({
        "task": state["task"],
        "ctx": "\n".join(state["findings"]) or "(none yet)",
        "n": i + 1,
        "step": state["steps"][i],
    })
    return {"findings": [f"Step {i+1}: {out}"], "cursor": i + 1}

def synthesize(state: ReasonState) -> dict:
    prompt = ChatPromptTemplate.from_template(
        "Task: {task}\nFindings:\n{ctx}\n\nGive the final answer."
    )
    out = (prompt | model | StrOutputParser()).invoke(
        {"task": state["task"], "ctx": "\n".join(state["findings"])}
    )
    return {"answer": out}

def more_steps(state: ReasonState) -> str:
    # The conditional edge: loop back while steps remain, else synthesize.
    return "solve_step" if state["cursor"] < len(state["steps"]) else "synthesize"

builder = StateGraph(ReasonState)
builder.add_node("decompose", decompose)
builder.add_node("solve_step", solve_step)
builder.add_node("synthesize", synthesize)
builder.add_edge(START, "decompose")
builder.add_edge("decompose", "solve_step")
builder.add_conditional_edges("solve_step", more_steps,
                              {"solve_step": "solve_step", "synthesize": "synthesize"})
builder.add_edge("synthesize", END)
graph = builder.compile()

result = graph.invoke({
    "task": "Plan a 3-day Lisbon itinerary for a foodie who hates crowds.",
    "steps": [], "cursor": 0, "findings": [], "answer": "",
})
print(result["answer"])
```

```mermaid
stateDiagram-v2
    [*] --> decompose
    decompose --> solve_step
    solve_step --> solve_step: cursor < len(steps)
    solve_step --> synthesize: all steps done
    synthesize --> [*]

    note right of solve_step
      Each pass solves ONE step,
      appends to findings,
      advances the cursor.
      This is the LOOP.
    end note
```
*Notice the self-loop on `solve_step` — that cycle is the whole point. A chain (`a | b | c`) can't loop; a graph can. Every later pattern in this section ([reflection](./03-reflection.md), [self-correction](./04-self-correction.md)) adds a **check** node and loops back on failure — same skeleton, different condition.*

> 🧩 **Why a graph and not just a Python `for` loop?** For a fixed count, a loop is fine. You reach for [LangGraph](../06-langgraph-fundamentals/) when you want **durable state** (resume after a crash — [checkpointing](../07-langgraph-advanced/01-checkpointing.md)), **streaming** of each step to a UI, **human pauses** mid-loop ([HITL](./05-human-in-the-loop.md)), or **conditional branching** that isn't a simple counter. Those are exactly the production needs the rest of the section hits.

---

## 🌍 Real-World Connection

Every serious LLM product is multi-step under the hood. A **coding agent** (read the error → reason about a fix → edit → run tests → read results → reason again) is a ReAct loop with a grounded check ([self-correction](./04-self-correction.md)). A **research assistant** decomposes a question, searches per sub-question, and synthesizes (least-to-most + ReAct — see [research agents](../08-multi-agent-systems/06-research-agents.md)). A **data-analysis copilot** plans the analysis, writes SQL, runs it, inspects errors, and repairs them. None of these would work as a single call — and none would work as pure CoT either, because they all need to *touch reality* (run code, query a DB, search). The job of an AI engineer is largely **choosing the right reasoning altitude** for each task: a prompt for the simple parts, an orchestrated loop for the parts that need tools, validation, or revision.

---

## ✅ Best Practices
- **Match the altitude to the task.** Simple/self-contained → CoT prompt. Needs tools/validation/branching/revision → orchestration (graph). Don't build a graph for a one-call problem; don't cram a ten-step process into one prompt.
- **Give the model room to think before it commits.** Ask for reasoning *then* the answer (or enable a reasoning/thinking budget on models that support it). Put the answer **last**.
- **Decompose explicitly for hard problems.** Least-to-most (plan sub-problems, solve in order) generalizes better than hoping one CoT pass nails it.
- **Ground reasoning with tools the moment facts/compute are involved.** ReAct beats CoT whenever the model can't reliably produce the needed information itself.
- **Make each step inspectable.** Orchestration's payoff is observability — log/stream each step ([tracing](../10-observability-and-evaluation/03-tracing.md)) so you can see *where* reasoning went wrong.
- **Cap the loop.** Any cycle needs a circuit breaker (max steps / `recursion_limit`) so a confused model can't spin forever.

## ❌ Anti-Patterns
- ❌ **One mega-prompt for a multi-step task.** Stuffing "do A, then B, verify C, and if D then E" into a single prompt is brittle — each concern should be a step you can test.
- ❌ **Forcing the answer first, reasoning after.** "Give the number, then explain" defeats CoT — the answer is already locked in before the reasoning. Reasoning must come *before* the answer.
- ❌ **CoT for tasks that need grounding.** Asking a model to reason about live data / arithmetic it can't verify produces confident, wrong chains. Give it a tool.
- ❌ **Parsing a reasoning model's hidden chain as the output.** The thinking trace is scratch work, not the deliverable — read the final answer.
- ❌ **Over-orchestrating trivial tasks.** A 5-node graph to answer "what's 2+2 in words" is cargo-culting. Reach for complexity only when the task demands it.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model gives confident wrong answers on multi-step tasks | Single-shot — no room to reason | Add CoT ("think step by step, answer last") or decompose |
| CoT reasoning looks right but the final answer doesn't match it | Answer not conditioned on the reasoning (asked for answer first, or parsing wrong line) | Put the answer **after** the reasoning; parse the explicit `ANSWER:` line |
| Reasoning is fluent but factually wrong | Ungrounded CoT hallucinating premises | Switch to ReAct — give it `search`/calculator tools |
| Hard problems fail even with CoT | Too much for one pass | Least-to-most: decompose into ordered sub-problems |
| Prompt keeps growing with "also check X, and if Y…" | Reasoning belongs at orchestration level | Move to a [graph](../06-langgraph-fundamentals/) — one node per concern |
| Loop never ends | No termination condition | Add a step cap / `recursion_limit`; ensure the loop condition can become false |
| Steps don't see prior results | Findings not threaded into later prompts | Accumulate context (a reducer like `operator.add`) and pass it forward |

---

## 🛠️ Exercise / Mini-Challenge

1. **CoT vs single-shot.** Take a 3-operation word problem. Solve it (a) with "answer with just the number" and (b) with "think step by step, answer on the last line." Run each 5×. Compare accuracy and note *where* the single-shot version slips.
2. **CoT → ReAct.** Take a question requiring a live fact ("population density of the country whose capital is Canberra"). Show that CoT alone may hallucinate a number; then give the model a `search` tool via `create_react_agent` and confirm it grounds the answer.
3. **Least-to-most.** Implement the decompose-then-solve pipeline for a multi-step planning task. Print the sub-questions and the accumulating context. Try a problem *harder* than your decomposition example and see if the structure still holds.
4. **Cross the line.** Re-implement exercise 3 as a LangGraph with a `solve_step` self-loop (use the skeleton above). Stream `stream_mode="updates"` and watch each step. Then add a step cap and confirm it stops.

<details>
<summary>💡 Solution sketch (exercise 2)</summary>

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def search(q: str) -> str:
    """Web lookup."""
    return {"capital Canberra": "Australia",
            "Australia pop area": "26.6M people, 7.69M km²"}.get(q, "no result")

agent = create_react_agent(
    ChatAnthropic(model="claude-sonnet-4-6", temperature=0), [search],
    prompt="Reason step by step; use search for facts you don't know; then answer.")
print(agent.invoke({"messages": [("user",
    "Population density of the country whose capital is Canberra?")]})["messages"][-1].content)
# The ReAct loop searches for the country, then its pop/area, then computes ~3.46/km².
```
The lesson: CoT *thinks*; ReAct *thinks and checks*. The tool turns a guess into a grounded computation.
</details>

---

## 🎯 Key Takeaways
- A **single LLM call** must commit to an answer in one left-to-right pass — fine for easy tasks, brittle for multi-step ones. **Tokens are think-time;** more reasoning = more compute before committing.
- **Chain-of-Thought** = think *then* answer (more reasoning tokens, no grounding). **ReAct** = think *and* check (reasoning grounded by tool results). **Least-to-most** = decompose into ordered sub-problems, solve in sequence.
- Modern reasoning models do CoT internally — same principle (spend tokens before committing), the model writes the chain. Don't parse the hidden chain as the answer.
- The big distinction: **prompt-level** reasoning (inside one call, just text) vs **orchestration-level** reasoning (a loop/graph across many calls that can use tools, validate, branch, and revise).
- Cross from prompt-level to orchestration the moment reasoning needs to do *more than generate text*. The rest of this section is the orchestration toolbox.

## 🔗 Related Topics
- ← [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md) — the reason/act loop, packaged.
- ← [01 · Prompts](../01-langchain-core/03-prompts-and-prompt-templates.md) · [01 · Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md) — building blocks for the prompt-level pieces.
- → [02 · Planning](./02-planning.md) — formalize "decompose first" into a planner + executor.
- → [04 · Self-Correction](./04-self-correction.md) — add a *grounded check* and loop on failure.
- → [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/) — [conditional edges](../06-langgraph-fundamentals/04-conditional-edges.md) & [reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) make the loop real.
- 📒 [Prompting cheatsheet](../cheatsheets/prompting-cheatsheet.md) · [LangGraph cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: Why does Chain-of-Thought improve accuracy?** *Transformers do fixed compute per token; the answer is normally one token. Emitting reasoning tokens first gives the model more forward passes to do the work, and the final answer is conditioned on that reasoning. It buys think-time.*
- **Q: CoT vs ReAct — when each?** *CoT for self-contained reasoning (math/logic on given facts) — it has no grounding. ReAct when the task needs information or computation the model can't reliably produce: it interleaves reasoning with tool calls and grounds each thought on observed results.*
- **Q: What is least-to-most prompting?** *Two phases: decompose the problem into ordered, simpler sub-problems, then solve them in sequence feeding each answer into the next. It generalizes to problems harder than the examples shown.*
- **Q: Prompt-level vs orchestration-level reasoning?** *Prompt-level = reasoning is generated text within one call (CoT). Orchestration-level = reasoning is control flow across many calls/graph nodes that can call tools, validate, branch, and loop. You move up a level when reasoning needs to do more than produce text.*
- **Q: When NOT to add multi-step machinery?** *When a single CoT prompt solves it reliably. Extra calls/graphs add latency, cost, and complexity; reach for them only when the task needs tools, validation, branching, or revision.*
- Sources: *Chain-of-Thought Prompting* (Wei et al., 2022), *ReAct* (Yao et al., 2022), *Least-to-Most Prompting* (Zhou et al., 2022). Docs: [LangGraph](https://langchain-ai.github.io/langgraph/), [LangChain prompting](https://python.langchain.com/docs/concepts/).
