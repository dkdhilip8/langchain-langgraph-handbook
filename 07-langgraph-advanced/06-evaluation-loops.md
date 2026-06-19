# Evaluation Loops (In-Graph Quality Gates)

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Retry Loops](./05-retry-loops.md), [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [Structured Outputs](../01-langchain-core/05-structured-outputs.md), [Self-Correction](../05-reasoning-patterns/04-self-correction.md)
> **You'll be able to:** add a **quality gate** to a graph — a node that *scores* the current output (programmatically or via LLM-as-judge), a conditional edge that loops back to improve it when it's below threshold, and a **bounded** max-attempts guard so the improve-loop always terminates.

## 📌 What You'll Learn
- What an **evaluation loop** is and why "generate then *check*, and only ship if it passes" is the backbone of reliable LLM systems.
- The two kinds of evaluator: **programmatic checks** (fast, deterministic, free) and **LLM-as-judge** (flexible, subjective, costs a call) — and how to combine them.
- How to produce a **structured grade** (`score`, `passed`, `feedback`) with `with_structured_output` so the edge can branch on it cleanly.
- The **generate → evaluate → branch** loop, and the **bounded** `max_attempts` guard that stops it spinning.
- How to feed the evaluator's **feedback back into the generator** so each iteration actually improves (not just retries).
- How in-graph gates relate to **offline evaluation** in [10 · Observability & Evaluation](../10-observability-and-evaluation/04-evaluation-frameworks.md) — same scoring ideas, different time and place.

## 🧠 Intuition First (Why This Exists)

LLMs are confident on the first try and *sometimes* right. For a throwaway script that's fine. For anything that ships — a customer-facing summary, generated SQL, a support reply, extracted fields — "sometimes right" is a liability. You need a way to **catch a bad output before it leaves the building** and, ideally, give the model a chance to fix it.

An **evaluation loop** bakes that discipline into the graph itself: after the generator produces a candidate, an **evaluator node scores it against a bar**, and a **conditional edge** decides — *ship it* (passed) or *send it back to improve* (failed). It's a quality gate on the assembly line: parts that pass inspection move forward; parts that fail go back to the station that made them, *with a note about what was wrong*.

> 🧠 **Analogy — a code review you can't merge without.** A junior writes a PR (generate). A reviewer reads it against a rubric — tests pass? edge cases handled? style ok? (evaluate). If it falls short, the reviewer leaves comments and sends it back (loop with feedback). The PR merges only once it clears the bar (gate passes). And crucially: the reviewer doesn't send it back *infinitely* — after a few rounds, if it's still not landing, they escalate or merge with caveats rather than block forever (the **bounded** guard). An evaluation loop is automated PR review wired into your graph.

**What life was like before.** People shipped first-draft model output and discovered the failures in production (or never). Or they bolted on a post-hoc "is this good?" check with no path to *fix* a bad result — so a failed check just meant a thrown error, not a better answer. The graph formulation gives you both halves: a place to **judge** and a **loop back to improve**, with a hard ceiling so it can't run away. This is the same machinery as a [retry loop](./05-retry-loops.md), but the trigger is *low quality* rather than *an exception* — and that subtle shift is what powers [reflection](./07-reflection-loops.md) and [self-correction](../05-reasoning-patterns/04-self-correction.md).

## 🏗️ Mental Model — Generate, Judge, Gate

```mermaid
flowchart LR
    START([START]) --> G["generate<br/>produce a candidate output"]
    G --> E["evaluate<br/>score it vs. the bar<br/>(programmatic and/or LLM-judge)"]
    E --> R{"passed?<br/>(score ≥ threshold?)"}
    R -->|"yes"| OUT([END · ship it])
    R -->|"no AND attempts &lt; MAX"| G
    R -->|"no AND attempts ≥ MAX"| BEST["return best-so-far<br/>(or escalate / flag)"]
    BEST --> ENDM([END · degraded])

    classDef gen fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef eval fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef gate fill:#fff3cd,stroke:#f57f17,color:#000
    classDef fail fill:#f8d7da,stroke:#c62828,color:#000
    class G gen
    class E eval
    class R gate
    class BEST,ENDM fail
```
*Notice the structure is identical to a [retry loop](./05-retry-loops.md), but the **router branches on a quality score, not an exception**, and the back-edge carries **feedback** so the next generation is informed. And just like a retry loop, there are **three** branches: pass, bounded-improve, and "out of budget → return the best we have." The third branch is non-negotiable — without it the loop can churn forever on output the model simply can't get over the bar.*

Two mental anchors:
1. **Separate "make it" from "judge it."** The generator and the evaluator are different nodes (often different prompts, sometimes different models). Mixing them — asking the model to grade its own output in the same call — is weaker and harder to tune.
2. **The gate is a conditional edge over a structured score.** Get a typed `{score, passed, feedback}` out of the evaluator and the routing logic becomes trivial and testable.

## ⚙️ How It Works

### Choosing your evaluator: programmatic vs. LLM-as-judge

```mermaid
flowchart TB
    Q{"Can the quality bar be<br/>expressed as a deterministic check?"}
    Q -->|"Yes (compiles? schema valid?<br/>length? regex? tests pass?<br/>contains required fields?)"| P["Programmatic evaluator<br/>✅ fast · free · deterministic · trustworthy<br/>Use whenever possible."]
    Q -->|"No (is it helpful? faithful?<br/>on-tone? complete? well-reasoned?)"| J["LLM-as-judge<br/>flexible · handles subjective quality<br/>⚠️ costs a call · needs a rubric · can be noisy"]
    P --> C["Combine: run cheap programmatic gates FIRST<br/>(reject obvious failures for free),<br/>then LLM-judge only what survives."]
    J --> C

    classDef prog fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef judge fill:#ede9fe,stroke:#6d28d9,color:#000
    class P prog
    class J judge
```
*Notice the **funnel**: programmatic checks are essentially free and never wrong about what they measure, so run them first and let them reject the obvious garbage. Spend the LLM-judge call only on candidates that already pass the cheap gates. This keeps the loop fast and cheap while still catching subjective quality.*

| | Programmatic | LLM-as-judge |
|---|---|---|
| **Measures** | Objective, checkable properties | Subjective quality (helpfulness, faithfulness, tone) |
| **Cost / latency** | ~free, instant | One model call per evaluation |
| **Determinism** | Fully deterministic | Stochastic — set `temperature=0`, expect some noise |
| **Examples** | JSON parses, schema valid, length bounds, required keywords present, code compiles/tests pass, regex match, citation present | "Does the answer fully address the question?", "Is it grounded in the provided context?", "Rate clarity 1–5" |
| **Best for** | Hard constraints, format, safety floors | Open-ended generation where "good" is judgmental |

### The structured grade — make the edge's job trivial

The evaluator should return a **typed object**, not prose. That's what lets the conditional edge branch cleanly and what makes the gate **testable**.

```mermaid
stateDiagram-v2
    [*] --> generate
    generate --> evaluate: candidate written to state
    evaluate --> gate: Grade{score, passed, feedback} written to state
    gate --> [*]: passed == True  (SHIP)
    gate --> generate: passed == False AND attempts < MAX  (improve, carry feedback)
    gate --> done_best: attempts >= MAX  (return best-so-far)
    done_best --> [*]

    note right of evaluate
        Evaluator returns a STRUCTURED grade
        (score, passed, feedback) — not free text.
        The gate reads `passed` + `attempts`.
    end note
    note right of generate
        On the loop-back, the generator
        receives `feedback` so the next
        draft is BETTER, not just different.
    end note
```
*Notice the two annotations: the evaluator emits **structure**, and the generator **consumes feedback** on the way back. Those two details are what separate a real improvement loop from a glorified "try again."*

### The bound — three ways to guarantee termination

You must cap the loop. Pick the cheapest sufficient bound (you can combine them):
- **Attempt counter in state** (`attempts < MAX_ATTEMPTS`) — the explicit, recommended bound.
- **A `recursion_limit`** on `invoke` — a graph-wide circuit breaker that raises `GraphRecursionError`; a safety net, not your primary control.
- **A "good enough" early exit** — if the score crosses a *high* bar, stop early even before max attempts (don't over-polish).

## 💻 Code Examples

> 💡 Requires `langgraph`, a provider package, and `pydantic` — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. Programmatic quality gate (deterministic, free) — the place to start

A summarizer that must stay under a word budget and mention a required term. No model call in the gate.

```python
from typing import Optional, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

MAX_ATTEMPTS = 3
WORD_BUDGET = 60
REQUIRED_TERM = "LangGraph"

class State(TypedDict):
    topic: str
    draft: str
    attempts: int
    feedback: Optional[str]

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.3)

def generate(state: State) -> dict:
    # On a retry, the previous feedback steers the next draft toward passing.
    instruction = f"Summarize '{state['topic']}' in under {WORD_BUDGET} words. " \
                  f"Mention '{REQUIRED_TERM}'."
    if state.get("feedback"):
        instruction += f"\nFix this problem from your last attempt: {state['feedback']}"
    text = model.invoke([HumanMessage(instruction)]).content
    return {"draft": text, "attempts": state["attempts"] + 1}

def evaluate(state: State) -> dict:
    """Deterministic checks → a feedback string (empty == passed)."""
    problems = []
    if len(state["draft"].split()) > WORD_BUDGET:
        problems.append(f"too long (> {WORD_BUDGET} words)")
    if REQUIRED_TERM.lower() not in state["draft"].lower():
        problems.append(f"missing required term '{REQUIRED_TERM}'")
    return {"feedback": "; ".join(problems)}  # "" means it passed

def gate(state: State) -> str:
    if not state["feedback"]:                 # passed all checks
        return "pass"
    if state["attempts"] < MAX_ATTEMPTS:      # BOUND: bounded improve-loop
        return "revise"
    return "give_up"                          # out of budget → ship best-so-far

builder = StateGraph(State)
builder.add_node("generate", generate)
builder.add_node("evaluate", evaluate)
builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges(
    "evaluate", gate,
    {"pass": END, "revise": "generate", "give_up": END},  # revise = the loop-back
)
graph = builder.compile()

out = graph.invoke({"topic": "stateful agent workflows", "draft": "",
                    "attempts": 0, "feedback": None})
print(out["draft"], "\n--- attempts:", out["attempts"])
```

> ✅ This loop costs **zero extra model calls** beyond the generations themselves — the gate is pure Python. Always express whatever you can as a programmatic check before reaching for a judge.

### 2. LLM-as-judge with a **structured** grade (subjective quality)

For "is this answer actually good?", use a second model as a grader and force a typed verdict with `with_structured_output` ([structured outputs](../01-langchain-core/05-structured-outputs.md)).

```python
from typing import Optional, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

MAX_ATTEMPTS = 3
PASS_THRESHOLD = 8        # on a 1–10 scale
EARLY_EXIT = 10           # stop early if it's clearly excellent

class Grade(BaseModel):
    """The judge's verdict — structured so the edge can branch on it."""
    score: int = Field(description="Overall quality, 1 (poor) to 10 (excellent).")
    passed: bool = Field(description="True if the answer is acceptable to ship.")
    feedback: str = Field(description="Specific, actionable critique to improve it.")

class State(TypedDict):
    question: str
    answer: str
    grade: Optional[Grade]
    attempts: int

writer = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.4)
# A SEPARATE grader. temperature=0 for stable, repeatable judgments.
judge = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).with_structured_output(Grade)

def generate(state: State) -> dict:
    prompt = f"Answer this question clearly and completely:\n{state['question']}"
    if state.get("grade") and not state["grade"].passed:
        # Carry the judge's feedback back into generation → real improvement.
        prompt += f"\n\nYour previous answer was rated {state['grade'].score}/10. " \
                  f"Improve it by addressing: {state['grade'].feedback}\n" \
                  f"Previous answer:\n{state['answer']}"
    return {"answer": writer.invoke([HumanMessage(prompt)]).content,
            "attempts": state["attempts"] + 1}

def evaluate(state: State) -> dict:
    rubric = SystemMessage(
        "You are a strict grader. Judge the ANSWER against the QUESTION on "
        "correctness, completeness, and clarity. Set passed=True only if you'd "
        "be comfortable shipping it to a customer. Give concrete feedback."
    )
    grade = judge.invoke([rubric, HumanMessage(
        f"QUESTION:\n{state['question']}\n\nANSWER:\n{state['answer']}"
    )])
    return {"grade": grade}

def gate(state: State) -> str:
    g = state["grade"]
    if g.passed and g.score >= EARLY_EXIT:    # excellent — don't over-polish
        return "pass"
    if g.passed and g.score >= PASS_THRESHOLD:
        return "pass"
    if state["attempts"] < MAX_ATTEMPTS:      # BOUND
        return "revise"
    return "give_up"

builder = StateGraph(State)
builder.add_node("generate", generate)
builder.add_node("evaluate", evaluate)
builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges("evaluate", gate,
                              {"pass": END, "revise": "generate", "give_up": END})
graph = builder.compile()

out = graph.invoke({"question": "Why does a checkpointer make HITL possible?",
                    "answer": "", "grade": None, "attempts": 0})
print(f"[{out['grade'].score}/10] {out['answer']}")
```

> 🐛 **The judge is itself an LLM — treat its score as a signal, not gospel.** Use `temperature=0`, give it a concrete rubric, and prefer a *threshold* (`>= 8`) over chasing a perfect 10. If two graders would disagree wildly on your task, programmatic checks or human review may be the better gate.

### 3. Combine the funnel: cheap programmatic gate → then the judge

The production pattern. A free check rejects obvious failures; the paid judge only sees survivors. `Command` lets the evaluator update state *and* route in one shot.

```python
from typing import Optional, TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

MAX_ATTEMPTS, WORD_BUDGET, PASS = 3, 120, 8

class Grade(BaseModel):
    score: int = Field(ge=1, le=10)
    feedback: str

class State(TypedDict):
    question: str
    answer: str
    feedback: Optional[str]
    attempts: int

writer = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.4)
judge = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).with_structured_output(Grade)

def generate(state: State) -> dict:
    p = f"Answer in under {WORD_BUDGET} words:\n{state['question']}"
    if state.get("feedback"):
        p += f"\nImprove on: {state['feedback']}"
    return {"answer": writer.invoke([HumanMessage(p)]).content,
            "attempts": state["attempts"] + 1}

def evaluate(state: State) -> Command[Literal["generate", "__end__"]]:
    # --- Cheap programmatic gate FIRST (free) ---
    if len(state["answer"].split()) > WORD_BUDGET:
        fb = f"exceeds {WORD_BUDGET}-word budget"
        nxt = "generate" if state["attempts"] < MAX_ATTEMPTS else "__end__"
        return Command(update={"feedback": fb}, goto=nxt)
    # --- Only survivors reach the (paid) judge ---
    g = judge.invoke([HumanMessage(f"Q: {state['question']}\nA: {state['answer']}\n"
                                   f"Score 1-10 and give feedback.")])
    if g.score >= PASS:
        return Command(update={"feedback": None}, goto="__end__")     # SHIP
    nxt = "generate" if state["attempts"] < MAX_ATTEMPTS else "__end__"  # BOUND
    return Command(update={"feedback": g.feedback}, goto=nxt)

builder = StateGraph(State)
builder.add_node("generate", generate)
builder.add_node("evaluate", evaluate)
builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
graph = builder.compile()

out = graph.invoke({"question": "Explain reducers in one paragraph.",
                    "answer": "", "feedback": None, "attempts": 0})
print(out["answer"], "| rounds:", out["attempts"])
```

### 4. Keep the best-so-far, not just the last

A subtle but important refinement: the *last* attempt isn't always the best. Track the best score and ship that on give-up.

```python
# Sketch — add to the State and evaluator of any example above:
#   best_answer: Optional[str]
#   best_score: int
#
# In evaluate(), after scoring:
#   updates = {"feedback": g.feedback}
#   if g.score > state.get("best_score", -1):
#       updates |= {"best_answer": state["answer"], "best_score": g.score}
#   ...route as before...
#
# On the "give_up" branch, return state["best_answer"] rather than the latest draft.
```

> ✅ **Monotonic improvement is a myth.** Models sometimes make a draft *worse* on revision. Tracking best-so-far means a bounded loop never ships output that's worse than something it already produced.

## 🌍 Real-World Connection

A SQL-analytics assistant turns natural language into queries. The graph's **gate** runs a cheap programmatic check first — does the generated SQL parse, and does it pass an `EXPLAIN` against the schema (no missing tables/columns)? Free, deterministic, and it catches the bulk of failures. Only queries that survive go to an **LLM-judge** node that asks "does this query actually answer the user's question, and is it scoped safely (no accidental full-table scan)?". Failures loop back to the generator *with the parser error or the judge's critique* — bounded to 3 attempts. If a query still won't pass, the assistant returns the best candidate **with a visible warning** instead of silently running something dangerous. The same `{score, feedback}` grades are logged to [LangSmith](../10-observability-and-evaluation/01-langsmith.md) and reused as an **offline eval set**: the in-graph gate protects *this* request in real time; the offline suite tracks whether a prompt change improved quality *across* requests. Same scoring logic, two time horizons.

## ✅ Best Practices
- **Separate generator and evaluator** into distinct nodes (and usually distinct prompts/models). Don't let the model grade itself in the same call.
- **Programmatic gates first, judge second.** Run free deterministic checks before spending a model call; they're faster, cheaper, and never wrong about what they measure.
- **Make the grade structured** (`with_structured_output`) so the conditional edge branches on typed fields, not parsed prose.
- **Feed feedback back into generation.** A loop that ignores the critique just produces random redraws. Carry `feedback` in state and inject it into the next prompt.
- **Bound the loop** with an attempt counter *and* keep a `recursion_limit` as a backstop.
- **Track best-so-far** and ship it on give-up; don't assume revisions monotonically improve.
- **Pick a threshold, not perfection.** "≥ 8/10" ships; chasing a 10 burns calls for marginal gains.
- **Judge at `temperature=0` with a concrete rubric**, and validate your judge against a few human labels before trusting it.
- **Log every grade** to your observability tool ([10 · Tracing](../10-observability-and-evaluation/03-tracing.md)) so the in-graph gate doubles as a quality signal over time.

## ❌ Anti-Patterns
- ❌ **Unbounded improve-loop** — no attempt counter, betting the score will eventually cross the bar. It often won't.
- ❌ **LLM-judging what a regex could check.** Wasting a model call (and adding noise) to verify "is this valid JSON?" or "is it under 100 words?".
- ❌ **Self-grading in one call** ("write an answer and also rate it") — weaker signal, no clean branch point, easy for the model to rationalize its own output.
- ❌ **Looping without feeding back the critique** — the generator can't improve on feedback it never sees.
- ❌ **Trusting a single judge score as ground truth** — calibrate it; for high-stakes gates, add programmatic floors or human review.
- ❌ **Over-polishing** — running to `MAX_ATTEMPTS` even after the output is clearly good. Add an early-exit on a high score.
- ❌ **Shipping the last attempt blindly** when an earlier one scored higher.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loop never terminates / `GraphRecursionError` | No bound, or gate never returns the give-up branch | Add `attempts < MAX` and a `give_up`→END branch; keep a `recursion_limit` backstop |
| Quality doesn't improve across iterations | Feedback isn't fed back into the generator | Store `feedback` in state and inject it into the next generation prompt |
| Edge logic is brittle / string-parsing the grade | Evaluator returns prose, not structure | Use `with_structured_output(Grade)` and branch on `grade.passed`/`grade.score` |
| Judge scores jump around for the same input | Non-zero temperature, vague rubric | Set `temperature=0`; give a concrete rubric and explicit pass criteria |
| Loop is slow/expensive | LLM-judging every candidate including obvious failures | Run programmatic gates first; only judge survivors |
| Final output is worse than an earlier draft | Shipping the latest, not the best | Track `best_answer`/`best_score`; return best-so-far on give-up |
| Gate passes garbage | Threshold too low, or judge mis-calibrated | Raise threshold; add programmatic floors; validate judge against human labels |
| Costs spike unexpectedly | Generations + judge calls per iteration × attempts | Cap `MAX_ATTEMPTS`; add early-exit; use a cheaper judge model |

## 🛠️ Exercise / Mini-Challenge

1. **Programmatic gate.** Build example 1 for a function-docstring generator: the gate must verify the output contains `Args:` and `Returns:` sections and is ≤ 80 words. Loop back (max 3) with specific feedback; ship the best-so-far on give-up.
2. **Add a judge.** Layer an LLM-judge on top (example 3's funnel): only docstrings that pass the programmatic check get judged for *clarity* (≥ 7/10). Confirm the judge is never called for outputs that fail the cheap check (log a line in each node to see the order).
3. **Best-so-far.** Apply the example-4 sketch to either graph. Force the judge to occasionally score a revision *lower* (e.g., temporarily inject noise), and prove the final output is the highest-scoring draft, not the last one.
4. **Make the bound explicit.** Set `recursion_limit=4` on `invoke` and remove the attempt counter. Observe the `GraphRecursionError`. Then restore the counter and explain why the counter is the *better* primary bound (hint: it lets you choose what happens on exhaustion).

<details>
<summary>💡 Solution sketch (4)</summary>

`recursion_limit` is a graph-wide *circuit breaker* — when tripped it **raises**, giving you no chance to return a best-so-far or escalate. The in-state attempt counter lets the **gate** decide the exhaustion behavior (ship best-so-far / flag / escalate) gracefully. Use the counter as the primary control and keep `recursion_limit` only as a safety net.
</details>

## 🎯 Key Takeaways
- An **evaluation loop** is generate → **evaluate** → branch: ship if it clears the bar, loop back to improve if not — with a hard cap so it can't churn forever.
- It's structurally a [retry loop](./05-retry-loops.md), but the router branches on a **quality score**, not an exception, and the back-edge carries **feedback**.
- **Two evaluators:** programmatic (fast/free/deterministic — use first) and LLM-as-judge (subjective quality — use on survivors). Combine them as a funnel.
- Emit a **structured grade** (`score`, `passed`, `feedback`) so the conditional edge is trivial and testable.
- **Bound it** with an attempt counter (primary) plus `recursion_limit` (backstop); add an early-exit on a high score and **track best-so-far**.
- In-graph gates and **offline evaluation** ([10 · Eval](../10-observability-and-evaluation/04-evaluation-frameworks.md)) share scoring logic — one protects a single request live, the other tracks quality across many.

## 🔗 Related Topics
- [Retry Loops](./05-retry-loops.md) — same bounded-loop skeleton, triggered by errors instead of low quality.
- [Reflection Loops](./07-reflection-loops.md) — when the "evaluator" is a critic that produces prose critiques rather than a numeric gate.
- [Self-Correction](../05-reasoning-patterns/04-self-correction.md) — the conceptual pattern this implements as a graph.
- [Structured Outputs](../01-langchain-core/05-structured-outputs.md) — how to get a typed `Grade` from the judge.
- [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) — the gate mechanism.
- [Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md) · [Guardrails](../10-observability-and-evaluation/05-guardrails.md) · [LangSmith](../10-observability-and-evaluation/01-langsmith.md) — offline eval, safety gates, and logging grades.
- 📒 [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: What is an in-graph evaluation loop?** *A quality gate: a generator node produces a candidate, an evaluator node scores it, and a conditional edge ships it if it passes a threshold or loops back to improve it (with feedback) if not — bounded by a max-attempts counter.*
- **Q: Programmatic checks vs. LLM-as-judge — when each?** *Programmatic for objective, checkable properties (format, schema, length, tests) — fast, free, deterministic. LLM-judge for subjective quality (helpfulness, faithfulness, tone). Run programmatic first as a funnel, then judge survivors.*
- **Q: Why force the evaluator to return structured output?** *So the conditional edge can branch on typed fields (`passed`, `score`) instead of fragile prose parsing — it also makes the gate unit-testable.*
- **Q: How do you keep the improve-loop from running forever?** *An attempt counter in state with a `MAX_ATTEMPTS` ceiling (primary), plus a `recursion_limit` backstop; on exhaustion, ship best-so-far or escalate.*
- **Q: How do you make each iteration actually better, not just different?** *Carry the evaluator's feedback in state and inject it into the next generation prompt; optionally track best-so-far so revisions can't regress what you ship.*
- **Q: How does this relate to offline evaluation?** *Same scoring logic, different time/place: the in-graph gate protects a single live request; an offline eval suite ([10 · Eval](../10-observability-and-evaluation/04-evaluation-frameworks.md)) runs the same checks over a dataset to track quality across prompt/model changes.*
- **Further reading:** LangGraph docs on [evaluation](https://docs.langchain.com/oss/python/langgraph/) and LangSmith [LLM-as-judge evaluators](https://docs.langchain.com/langsmith/).
