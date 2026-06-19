# Planning

> **Level:** 🟡 Intermediate
> **Section:** 05-reasoning-patterns · **Prerequisites:** [05 · Multi-Step Reasoning](./01-multi-step-reasoning.md), [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md), [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md)
> **You'll be able to:** build a plan-and-execute agent (planner + executor), generate a structured plan, execute its steps, re-plan when reality diverges, and choose between ReAct and plan-execute.

## 📌 What You'll Learn
- The **plan-and-execute** (a.k.a. plan-and-solve) architecture: a **planner** that thinks once and an **executor** that does the work.
- How to generate a **structured plan** (a typed list of steps) — and why structure beats free-text plans.
- How to **execute** steps and, crucially, **re-plan** when an executed step changes what the plan should be.
- **ReAct (interleaved)** vs **plan-and-execute (upfront plan)** — the trade-offs and when each wins.
- How this becomes a durable LangGraph loop (with a forward pointer to [07 · Planning Loops](../07-langgraph-advanced/08-planning-loops.md)).

---

## 🧠 Intuition First (Why This Exists)

A pure [ReAct agent](../03-tools-and-agents/06-react-agents.md) decides its *next* action one step at a time. That's flexible, but it has a weakness: it never sees the whole road. For a long task ("migrate this codebase to a new API", "write a research report", "book a multi-leg trip"), step-by-step deciding tends to **wander** — it loses the thread, repeats work, or gets stuck in a local detour because it never committed to an overall route.

Planning fixes this the way a good engineer tackles a big task: **think about the whole thing first, write down the steps, then execute them.** You separate two cognitive jobs that a single ReAct loop conflates:

- **Planning** — the strategic, "what's the overall route?" thinking. Done by a strong model, once (or a few times).
- **Execution** — the tactical, "do this one step" work. Can use a cheaper/faster model or specialized tools, repeated per step.

> 🧠 **The analogy.** ReAct is hiking by only ever looking at your next footstep — responsive to the terrain, but you might circle the same hill. Plan-and-execute is **drawing the route on a map first, then walking it** — and *redrawing the map* when you hit a washed-out bridge (re-planning). The map keeps you globally on-course; re-planning keeps the map honest about reality.

The third ingredient — and the one beginners skip — is **re-planning**. A plan made before you start is a *hypothesis*. The moment an executed step returns surprising information ("that API doesn't exist", "this file is already migrated"), the rest of the plan may be wrong. A good planning agent **revisits the plan with what it has learned** instead of blindly marching through stale steps.

---

## 🏗️ Mental Model — Two Roles, One Loop

```mermaid
flowchart TD
    Goal["🎯 Goal"] --> Planner["🧠 PLANNER<br/>(strong model)<br/>'What are ALL the steps?'"]
    Planner --> Plan["📋 Structured plan<br/>[step1, step2, step3, ...]"]
    Plan --> Executor["🔧 EXECUTOR<br/>(does ONE step,<br/>may use tools)"]
    Executor --> Outcome["📥 Step result"]
    Outcome --> Decide{"Plan still<br/>valid?"}
    Decide -->|"yes, more steps"| Executor
    Decide -->|"reality diverged"| Replanner["♻️ RE-PLANNER<br/>revise remaining steps<br/>given what we learned"]
    Replanner --> Plan
    Decide -->|"done"| Answer["✅ Final answer"]

    classDef plan fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef exec fill:#dcfce7,stroke:#15803d,color:#000
    classDef replan fill:#fde68a,stroke:#b45309,color:#000
    class Planner,Plan plan
    class Executor,Outcome exec
    class Replanner replan
```
*Notice the **separation of concerns**: the planner thinks about the whole task; the executor handles one step; the re-planner closes the loop by updating the plan with reality. The planner runs rarely (expensive, strategic); the executor runs often (cheap, tactical). That asymmetry is the cost/quality lever planning gives you.*

This split has real engineering payoffs beyond "staying on course":
- **Cost control** — plan with `gpt-4o`/`claude-sonnet`, execute with a cheaper model (see [cost optimization](../11-production/04-cost-optimization.md)).
- **Observability** — the plan is an *artifact you can inspect, log, even show the user* before any action runs (great for [HITL](./05-human-in-the-loop.md) approval).
- **Specialization** — different executors for different step types (a search executor, a code executor, a write executor).

---

## ⚙️ How It Works

### Step 1 — Generate a *structured* plan

The first instinct is to ask for a plan as prose. Don't. A free-text plan is hard to execute step-by-step and hard to revise. Use [structured output](../01-langchain-core/05-structured-outputs.md) so the plan is a typed list your code can iterate over.

```python
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

class Plan(BaseModel):
    """An ordered plan to accomplish the goal."""
    steps: list[str] = Field(description="Ordered steps; each a single, concrete action.")

planner_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
planner_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a planner. Given a goal, produce a short ordered list of concrete steps. "
     "Each step should be doable on its own. Do NOT execute anything; only plan."),
    ("human", "Goal: {goal}"),
])
# with_structured_output guarantees a Plan object (no manual parsing — see 01/05).
planner = planner_prompt | planner_model.with_structured_output(Plan)

plan = planner.invoke({"goal": "Write a 3-paragraph briefing on the 2023 EU AI Act."})
for i, s in enumerate(plan.steps, 1):
    print(f"{i}. {s}")
# 1. Identify the EU AI Act's purpose and scope.
# 2. Summarize its risk-tier classification system.
# 3. Note key obligations and timelines, then draft the 3-paragraph briefing.
```

> ✅ **Structured plan = executable plan.** A `list[str]` (or richer: a list of `{action, tool, args}`) lets you loop, track a cursor, mark steps done, and re-plan precisely. Free text forces you to re-parse the model's mind every iteration.

### Step 2 — Execute steps (the executor can be a full ReAct agent)

The executor takes **one step** plus the goal and the work-so-far, and does it. A common, powerful choice: make the executor itself a small [ReAct agent](../03-tools-and-agents/06-react-agents.md) with tools — so planning handles the *macro* structure and ReAct handles the *micro* "how do I actually do this step."

```mermaid
flowchart LR
    subgraph Macro["📋 Plan-execute (macro)"]
        direction TB
        P["Plan: [s1, s2, s3]"] --> E1["Execute s1"]
        E1 --> E2["Execute s2"]
        E2 --> E3["Execute s3"]
    end
    subgraph Micro["🔧 Each execution (micro = ReAct)"]
        direction TB
        R["Reason"] --> A["Act (tool)"] --> O["Observe"] --> R
    end
    E1 -.->|"each step is a<br/>mini reason/act loop"| Micro

    classDef p fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef e fill:#dcfce7,stroke:#15803d,color:#000
    class P p
    class E1,E2,E3 e
```
*Notice the **nesting**: the plan gives global structure (macro), and each step's execution can be a grounded ReAct loop (micro). Planning and ReAct aren't rivals — the best agents use planning for the route and ReAct for the steps.*

### Step 3 — Re-plan when reality diverges

After each step, ask: *given what we just learned, is the rest of the plan still right?* If yes, continue. If the world surprised us, **re-plan the remaining steps.** This is the difference between an agent that adapts and one that marches off a cliff.

```mermaid
stateDiagram-v2
    [*] --> Plan
    Plan --> Execute: pop next step
    Execute --> Replan: step done, evaluate
    Replan --> Execute: plan still valid → next step
    Replan --> Plan: reality diverged → revise remaining steps
    Replan --> [*]: goal achieved (no steps left)

    note right of Plan
      Planner: produce ordered steps
      (runs once + on each re-plan)
    end note
    note right of Execute
      Executor: do ONE step
      (may be a ReAct agent w/ tools)
    end note
    note right of Replan
      Decide: continue / revise / finish
      using results so far
    end note
```
*Notice the two transitions out of `Replan`: **back to `Execute`** (plan holds, take the next step) or **back to `Plan`** (regenerate the remaining steps from what we learned). The loop only exits when the goal is met. This state machine is the heart of [plan-and-execute](../07-langgraph-advanced/08-planning-loops.md) — and re-planning is what separates it from a dumb `for` loop over steps.*

---

## 💻 Code Examples — a plan-and-execute graph with re-planning

This is the canonical **plan → execute → re-plan** loop as a LangGraph. The re-planner can either emit a revised list of remaining steps *or* declare the goal done by returning a final response. (The deep, production version — typed plan items, parallel steps, durable checkpoints — is [07 · Planning Loops](../07-langgraph-advanced/08-planning-loops.md).)

```python
from typing import Annotated, TypedDict, Union
import operator
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent

# ---- Tools + executor (executor is itself a ReAct agent) -------------------
@tool
def web_search(query: str) -> str:
    """Search the web for facts."""
    return f"[search results for '{query}']"

executor_agent = create_react_agent(
    ChatAnthropic(model="claude-sonnet-4-6", temperature=0),
    tools=[web_search],
    prompt="Execute the single step you are given, using tools if needed. "
           "Return only the result of that step.",
)

# ---- Structured plan & re-plan schemas -------------------------------------
class Plan(BaseModel):
    """Ordered steps to accomplish the goal."""
    steps: list[str] = Field(description="Ordered, concrete steps.")

class Response(BaseModel):
    """A final answer to return to the user."""
    answer: str

class Replan(BaseModel):
    """Either revise the remaining steps OR finish with a final answer."""
    action: Union[Plan, Response] = Field(
        description="Return a Plan to continue with revised steps, or a Response to finish."
    )

planner_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
plan_prompt = ChatPromptTemplate.from_messages([
    ("system", "Make a short ordered plan of concrete steps for the goal. Do not execute."),
    ("human", "Goal: {goal}"),
])
planner = plan_prompt | planner_model.with_structured_output(Plan)

replan_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are re-planning. Given the goal, the original plan, and the results of the steps "
     "executed so far, decide what remains. If the goal is achieved, return a Response with "
     "the final answer. Otherwise return a Plan containing ONLY the steps that still remain "
     "(revise them if results changed what's needed)."),
    ("human", "Goal: {goal}\n\nOriginal plan: {plan}\n\nDone so far:\n{past}"),
])
replanner = replan_prompt | planner_model.with_structured_output(Replan)

# ---- Graph state -----------------------------------------------------------
class PlanExec(TypedDict):
    goal: str
    plan: list[str]                                   # remaining steps
    past: Annotated[list[tuple[str, str]], operator.add]  # (step, result) pairs
    answer: str

def plan_step(state: PlanExec) -> dict:
    plan = planner.invoke({"goal": state["goal"]})
    return {"plan": plan.steps}

def execute_step(state: PlanExec) -> dict:
    step = state["plan"][0]                            # take the first remaining step
    result = executor_agent.invoke(
        {"messages": [("user", f"Goal: {state['goal']}\nStep to do: {step}")]}
    )["messages"][-1].content
    # Append (step, result); drop the executed step from the remaining plan.
    return {"past": [(step, result)], "plan": state["plan"][1:]}

def replan_step(state: PlanExec) -> dict:
    decision = replanner.invoke({
        "goal": state["goal"],
        "plan": state["plan"],
        "past": "\n".join(f"- {s}: {r}" for s, r in state["past"]),
    })
    if isinstance(decision.action, Response):
        return {"answer": decision.action.answer, "plan": []}
    return {"plan": decision.action.steps}             # revised remaining steps

def should_continue(state: PlanExec) -> str:
    # Finished if we have an answer or no steps remain; else execute the next step.
    if state.get("answer") or not state["plan"]:
        return END
    return "execute"

builder = StateGraph(PlanExec)
builder.add_node("plan", plan_step)
builder.add_node("execute", execute_step)
builder.add_node("replan", replan_step)
builder.add_edge(START, "plan")
builder.add_edge("plan", "execute")
builder.add_edge("execute", "replan")                 # after each step, re-plan
builder.add_conditional_edges("replan", should_continue, {"execute": "execute", END: END})
graph = builder.compile()

out = graph.invoke(
    {"goal": "Summarize the key obligations of the EU AI Act in 3 bullets.",
     "plan": [], "past": [], "answer": ""},
    {"recursion_limit": 25},   # circuit breaker for the loop
)
print(out["answer"])
```

```mermaid
stateDiagram-v2
    [*] --> plan
    plan --> execute
    execute --> replan
    replan --> execute: steps remain
    replan --> [*]: answer ready / no steps

    note right of replan
      Re-planner returns either:
      • Plan(revised remaining steps) → loop
      • Response(answer) → done
    end note
```
*Notice the loop is `execute → replan → execute …` — we re-plan **after every step**, not just at the start. That's what makes the agent adaptive. The circuit breaker (`recursion_limit`) guarantees termination even if the re-planner never says "done."*

> 🧩 **Design note: re-plan every step vs only on surprise.** Re-planning every step is simplest and very robust but costs an extra (planner) call per step. A cheaper variant: only invoke the re-planner when an executor reports an anomaly (error, unexpected result), otherwise pop the next step. Choose based on how volatile your task's "reality" is.

---

## ⚖️ ReAct vs Plan-and-Execute

These are the two dominant agent architectures. They are **complementary**, not opposed — but the trade-off matters.

```mermaid
flowchart LR
    subgraph RA["🔧 ReAct (interleaved)"]
        direction TB
        r1["decide next action"] --> r2["act + observe"] --> r1
    end
    subgraph PE["📋 Plan-and-Execute (upfront)"]
        direction TB
        p1["plan ALL steps"] --> p2["execute step"] --> p3["re-plan"] --> p2
    end

    classDef ra fill:#dcfce7,stroke:#15803d,color:#000
    classDef pe fill:#dbeafe,stroke:#1d4ed8,color:#000
    class r1,r2 ra
    class p1,p2,p3 pe
```
*Notice ReAct commits to only the **next** action (maximally adaptive, no global view), while plan-execute commits to a **whole route** (globally coherent, must re-plan to adapt). ReAct's risk is wandering; plan-execute's risk is following a stale plan — which re-planning mitigates.*

| | **ReAct (interleaved)** | **Plan-and-Execute (upfront)** |
|---|---|---|
| Decision horizon | Next step only | Whole task, then revise |
| Best for | Short, exploratory, unpredictable tasks | Long, multi-step tasks with structure |
| Strength | Maximally adaptive; simple | Stays globally on-course; plan is inspectable |
| Weakness | Can wander / lose the thread | Plan can go stale (needs re-planning) |
| Calls to the strong model | Every step | Once + on re-plan (cheaper executors between) |
| Cost profile | Uniform | Front-loaded (planning), cheap execution |
| Human approval | Hard (no plan to show) | Easy — approve the plan before acting ([HITL](./05-human-in-the-loop.md)) |
| LangGraph form | `agent ↔ tools` loop | `plan → execute → replan` loop |

> 🧠 **Pick by task length and predictability.** Short and unpredictable → ReAct. Long and structured (research reports, migrations, multi-stage workflows) → plan-and-execute with re-planning. And remember the nesting: **plan-and-execute where each step's executor is a ReAct agent** is often the best of both — global coherence with grounded, adaptive step execution.

---

## 🌍 Real-World Connection

Plan-and-execute is the backbone of serious **research agents** and **autonomous task agents**. A research agent plans the questions to investigate, dispatches sub-tasks (often in parallel to specialist executors — see [multi-agent coordination](../08-multi-agent-systems/05-multi-agent-coordination.md)), and re-plans as findings come in. A **deep-research / report-writing** system plans the report outline, drafts each section (executor), and re-plans the outline if a section reveals the structure was wrong. In **coding agents**, a planner lays out the change ("update the schema, then the migration, then the callers, then tests"), and each step is executed (and [self-corrected](./04-self-correction.md) against test failures). The recurring theme: **the plan is a first-class artifact** — logged, shown to users for approval, and revised as reality teaches the agent something new. A [supervisor in a multi-agent system](../08-multi-agent-systems/02-supervisor-patterns.md) is, fundamentally, a planner that delegates steps to worker agents.

---

## ✅ Best Practices
- **Generate plans as structured output** (`with_structured_output` → a typed `Plan`), not prose. It makes execution and re-planning mechanical.
- **Separate planner from executor** — and use a stronger/cheaper model for each respectively. This is where planning earns its keep on cost.
- **Always have a re-plan path.** A plan is a hypothesis; let executed results revise it. Re-plan every step (robust) or on anomalies (cheap).
- **Make the plan inspectable / approvable.** Show it before destructive execution — natural [HITL](./05-human-in-the-loop.md) gate.
- **Cap the loop** with `recursion_limit` (and ideally a step budget in state) so a stuck re-planner can't spin forever.
- **Keep steps concrete and self-contained.** "Search for X and summarize" beats "do the research" — vague steps make poor executor inputs.
- **Let the executor be a ReAct agent** for steps that need grounded, adaptive tool use.

## ❌ Anti-Patterns
- ❌ **Plan once, never re-plan.** Marching through a stale plan after reality diverged is the #1 plan-execute failure.
- ❌ **Free-text plans.** "First I'll look into… then maybe…" can't be reliably iterated or revised. Use structure.
- ❌ **Planning trivial tasks.** A 2-step task doesn't need a planner; ReAct (or one call) is simpler. Reserve planning for genuinely multi-step work.
- ❌ **One giant model doing plan + execute in the same prompt.** You lose the cost split, the inspectable plan, and the clean re-plan boundary.
- ❌ **Over-detailed plans.** A 30-step plan made blind is mostly fiction — early steps invalidate later ones. Plan at a coarse grain; let re-planning add detail.
- ❌ **No termination guarantee.** A re-planner that never returns `Response` + no `recursion_limit` = an infinite loop.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Agent follows a now-wrong plan | No re-planning step | Add a `replan` node after `execute`; revise remaining steps from results |
| Plan can't be executed step-by-step | Plan is prose / vague | Structured `Plan` of concrete, atomic steps via `with_structured_output` |
| Loop never terminates | Re-planner never returns a final `Response` | Ensure the re-plan schema can finish; set `recursion_limit`; add a step budget |
| Expensive | Strong model used for every execution | Use a cheaper executor; reserve the strong model for planning/re-planning |
| Steps lose context of prior results | `past` not threaded into executor/re-planner | Accumulate `(step, result)` (a reducer) and pass it into both |
| Re-planner keeps re-deriving the same plan | Re-plan prompt not given the executed results | Feed `past` results into the re-plan prompt explicitly |
| Plan too detailed and brittle | Over-planning upfront | Plan coarsely; rely on re-planning to refine |

---

## 🛠️ Exercise / Mini-Challenge

1. **Structured planner.** Write a planner that returns a `Plan` (Pydantic, `list[str]`) for "Plan a launch checklist for a small SaaS product." Print the steps. Re-run at `temperature=0.7` and compare plan stability.
2. **Plan → execute (no re-plan).** Loop over the plan, executing each step with a simple LLM call that sees prior results. Observe where a *fixed* plan would go wrong if a step's result contradicted a later step.
3. **Add re-planning.** Extend exercise 2 with the `replan` node from the graph above. Force a divergence (make one executor return "that's already done") and confirm the re-planner drops/rewrites the remaining steps.
4. **ReAct vs plan-execute.** Give the same long task to (a) `create_react_agent` and (b) your plan-execute graph. Compare: number of strong-model calls, whether each stayed on-task, and which plan you could show a user for approval.

<details>
<summary>💡 Solution sketch (exercise 3 — forcing a re-plan)</summary>

```python
# Stub an executor that reports a step is already done, to trigger re-planning.
def execute_step(state):
    step = state["plan"][0]
    result = ("ALREADY DONE — skip remaining duplicates"
              if "checklist" in step.lower() else f"completed: {step}")
    return {"past": [(step, result)], "plan": state["plan"][1:]}

# The replan_step (from the chapter graph) sees "ALREADY DONE" in `past` and,
# prompted to return ONLY remaining steps, prunes the now-redundant ones —
# or returns Response(answer=...) if nothing meaningful remains.
```
The takeaway: re-planning lets the agent *react to what execution revealed* instead of blindly finishing a stale list.
</details>

---

## 🎯 Key Takeaways
- **Plan-and-execute** separates **planning** (strategic, whole-task, strong model, runs rarely) from **execution** (tactical, one step, cheaper model/tools, runs often).
- Generate the plan as **structured output** (a typed list of steps) so it's executable and revisable — never free text.
- **Re-planning is the keystone.** A plan is a hypothesis; revising it from executed results is what makes the agent adaptive rather than a `for` loop marching off a cliff.
- **ReAct vs plan-execute:** interleaved/adaptive (short, unpredictable) vs upfront/coherent (long, structured). They compose beautifully — plan globally, execute each step with a ReAct agent.
- The plan is an **inspectable artifact** — log it, show it for [human approval](./05-human-in-the-loop.md). Always cap the loop with `recursion_limit`.

## 🔗 Related Topics
- ← [01 · Multi-Step Reasoning](./01-multi-step-reasoning.md) — decomposition; this formalizes "decompose first."
- ← [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md) — the interleaved alternative; also the best executor.
- ← [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md) — how the typed `Plan` is produced.
- → [03 · Reflection](./03-reflection.md) — critique a plan/result before acting on it.
- → [05 · Human-in-the-Loop](./05-human-in-the-loop.md) — approve the plan before execution.
- → [07 · Planning Loops](../07-langgraph-advanced/08-planning-loops.md) — **the deep, durable LangGraph treatment of this pattern.**
- → [08 · Supervisor Patterns](../08-multi-agent-systems/02-supervisor-patterns.md) — a supervisor is a planner that delegates to workers.
- 📒 [Agents cheatsheet](../cheatsheets/agents-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: What is plan-and-execute and why use it over ReAct?** *Separate a planner (devises the whole sequence of steps) from an executor (does one step at a time). It keeps long tasks globally coherent, makes the plan inspectable/approvable, and lets you use a cheaper model for execution. ReAct only decides the next step, so it can wander on long tasks.*
- **Q: Why is re-planning essential?** *The initial plan is made before execution reveals anything. Re-planning revises the remaining steps using actual results, so the agent adapts when reality diverges instead of following a stale plan.*
- **Q: How do you represent a plan?** *As structured output — a typed list of concrete steps (e.g., Pydantic `Plan(steps: list[str])`), not prose — so code can iterate, track a cursor, and revise it.*
- **Q: When does ReAct beat plan-execute?** *Short, exploratory, unpredictable tasks where committing to a full plan is wasteful — flexibility matters more than global coherence. You can also nest them: plan-execute with ReAct executors.*
- **Q: How do you guarantee termination?** *A re-plan schema that can return a final Response, plus a `recursion_limit` and/or an explicit step budget in state as a circuit breaker.*
- Source: *Plan-and-Solve Prompting* (Wang et al., 2023); the LangGraph "plan-and-execute" reference. Docs: [LangGraph plan-and-execute](https://langchain-ai.github.io/langgraph/), [structured output](https://python.langchain.com/docs/concepts/structured_outputs/).
