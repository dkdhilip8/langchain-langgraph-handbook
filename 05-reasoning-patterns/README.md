# 05 · Reasoning Patterns

> **A single LLM call is one shot at thinking.** Reasoning patterns are the architectures that give a model *more than one shot* — room to think, a plan to follow, a critic to answer to, a ground-truth signal to correct against, and a human to defer to. This section is where an LLM stops being a "text predictor you call once" and becomes the engine inside a **deliberate, looping, self-improving process**.

If [Section 03 — Tools & Agents](../03-tools-and-agents/) taught the model to *act* and [Section 04 — Memory & Context](../04-memory-and-context/) taught it to *remember*, this section teaches it to **reason well** — to break hard problems into steps, plan before acting, critique its own work, correct against real feedback, and know when to hand control to a person.

The single most important idea in this whole section:

> 🧠 **Better reasoning is rarely a better prompt — it's a better *loop*.** You don't get reliability by asking the model to "think harder." You get it by *structuring* how thinking, acting, checking, and revising flow around the model. These patterns are those structures.

---

## 🗺️ The Reasoning-Pattern Map (Read This First)

The five patterns are not a random list — they compose into a single cycle. A capable agent **plans** what to do, **acts** to do it (multi-step, interleaved with tools), **reflects** on whether the result is good, **corrects** against grounded feedback when it isn't, and at key moments **defers to a human**. Each file below is one stage of this loop.

```mermaid
flowchart TD
    Goal["🎯 Goal / Task"] --> Plan["📋 PLAN<br/>(02) decompose into steps"]
    Plan --> Act["🔧 ACT<br/>(01) multi-step reasoning<br/>+ tools (ReAct)"]
    Act --> Reflect["🔍 REFLECT<br/>(03) self-critique:<br/>is this good enough?"]
    Reflect -->|"good"| Validate{"✅ grounded<br/>check?"}
    Reflect -->|"flawed"| Revise["✍️ revise"]
    Revise --> Act
    Validate -->|"passes tests/schema/tool"| Done["✅ Final Answer"]
    Validate -->|"fails: real error signal"| Correct["🔧 SELF-CORRECT<br/>(04) repair from error"]
    Correct --> Act
    Plan -.->|"reality diverged"| Replan["♻️ RE-PLAN<br/>(02)"]
    Replan --> Act

    HITL["🧑 HUMAN-IN-THE-LOOP (05)<br/>approve · edit · disambiguate"]
    HITL -.->|"gate before risky acts"| Act
    HITL -.->|"review before finalizing"| Done

    classDef plan fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef act fill:#dcfce7,stroke:#15803d,color:#000
    classDef reflect fill:#fef3c7,stroke:#b45309,color:#000
    classDef correct fill:#fde2e4,stroke:#b91c1c,color:#000
    classDef human fill:#ede9fe,stroke:#6d28d9,color:#000
    class Plan,Replan plan
    class Act,Revise act
    class Reflect,Validate reflect
    class Correct correct
    class HITL human
```
*Notice the two kinds of feedback loop. **Reflection (03)** loops on the model's *own opinion* of its work — useful but can drift. **Self-correction (04)** loops on a *grounded external signal* (a failing test, a schema error, a DB exception) — far more reliable. The whole section is, in a sense, a study of **where the feedback comes from** and **who closes the loop** (the model, a critic, a tool, or a human).*

A second view organizes the patterns by **what closes the loop** — the dimension that predicts whether a pattern actually improves quality or just burns tokens:

```mermaid
flowchart LR
    subgraph NONE["No loop"]
        A["Single LLM call<br/>(one shot)"]
    end
    subgraph SELF["Loop closed by the MODEL"]
        B["Chain-of-Thought (01)<br/>think step by step"]
        C["Reflection (03)<br/>self-critique"]
    end
    subgraph TOOL["Loop closed by a TOOL / WORLD"]
        D["ReAct (01)<br/>observe tool results"]
        E["Self-correction (04)<br/>tests · schema · DB errors"]
    end
    subgraph HUMAN["Loop closed by a PERSON"]
        F["Human-in-the-loop (05)<br/>approve · edit · reject"]
    end

    A --> B --> C
    A --> D --> E
    E --> F

    classDef none fill:#f3f4f6,stroke:#6b7280,color:#000
    classDef self fill:#fef3c7,stroke:#b45309,color:#000
    classDef tool fill:#dcfce7,stroke:#15803d,color:#000
    classDef human fill:#ede9fe,stroke:#6d28d9,color:#000
    class A none
    class B,C self
    class D,E tool
    class F human
```
*Notice the reliability gradient, left to right: a single call has no error correction at all; model-closed loops (CoT, reflection) help but inherit the model's blind spots; **tool/world-closed loops are the workhorses of production** because the feedback is *grounded in reality*; and human-closed loops are the final safety net for high-stakes actions. When in doubt, prefer a loop whose feedback comes from outside the model.*

---

## 📚 Files in This Section

| # | File | What it covers | Level |
|---|------|----------------|-------|
| 01 | [Multi-Step Reasoning](./01-multi-step-reasoning.md) | Why one LLM call is often not enough; decomposing complex tasks; **Chain-of-Thought**, **ReAct** (reason+act), giving the model "room to think"; **least-to-most** prompting; the crucial distinction between **prompt-level** reasoning (inside one call) and **orchestration-level** reasoning (across many calls/nodes). | 🟡 |
| 02 | [Planning](./02-planning.md) | **Plan-and-execute** / plan-and-solve agents: separating a **planner** from an **executor**, generating a structured plan (a list of steps), executing it, and **re-planning** when reality diverges. ReAct (interleaved) vs plan-execute (upfront plan) — when to use each. | 🟡 |
| 03 | [Reflection](./03-reflection.md) | **Reflection / self-critique**: the **generate → critique → revise** loop; **Reflexion** (learning from feedback in-context); using a separate **critic** model/prompt; the honest question of *when reflection helps vs wastes tokens*. | 🟡 |
| 04 | [Self-Correction](./04-self-correction.md) | Self-correction with **grounded feedback**: validating outputs (tests, compilers, schema validation, tool results) and feeding *real errors* back for a retry. The decisive distinction between **self-correction with an external signal** (works) vs **pure self-correction without signal** (often doesn't). Fixing code, JSON, and SQL. | 🟡 |
| 05 | [Human-in-the-Loop](./05-human-in-the-loop.md) | Why and where to insert humans: **approval gates**, **edit/review**, **tool-call confirmation**, **disambiguation**, and **feedback** collection. The conceptual patterns, plus a pointer to the concrete LangGraph `interrupt`/approval implementation in [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md). | 🟡 |

---

## 🛤️ Recommended Reading Order

```mermaid
flowchart TD
    A["01 · Multi-Step Reasoning<br/>Why one call isn't enough; CoT & ReAct"] --> B["02 · Planning<br/>Plan → execute → re-plan"]
    A --> C["03 · Reflection<br/>Generate → critique → revise"]
    B --> D["04 · Self-Correction<br/>Repair from grounded feedback"]
    C --> D
    D --> E["05 · Human-in-the-Loop<br/>Approve · edit · disambiguate"]

    E --> NEXT["▶ 06 · LangGraph Fundamentals (build the loops)<br/>▶ 07 · LangGraph Advanced (retry/eval/reflection/planning loops)"]

    classDef intro fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef core fill:#fff3cd,stroke:#f57f17,color:#000
    classDef capstone fill:#f8d7da,stroke:#c62828,color:#000
    classDef next fill:#e3f2fd,stroke:#1565c0,color:#000
    class A intro
    class B,C core
    class D core
    class E capstone
    class NEXT next
```
*Read **01 first** — it establishes the prompt-level vs orchestration-level distinction that frames everything else. **02 and 03** are a natural pair (plan *before* acting vs critique *after* acting). **04 is the reliability keystone** — it's reflection done right, with a real signal. **05** is the safety layer you add on top of any of them. Then graduate to **06/07** to actually build these loops as graphs.*

**Suggested approach:**
1. Read **01** even if you "know what Chain-of-Thought is" — the framing that *reasoning is a loop, not a prompt trick* is used in every file after.
2. Read **02 → 03** as the "plan ahead" vs "look back" pair. Notice they are complementary, not competing.
3. **04** is the one to internalize deeply: it explains *why* some self-improvement loops work in production and others quietly don't. The answer is always **the source of the feedback**.
4. **05** is short on theory and long on judgment: *where* in a flow a human belongs. The concrete `interrupt()` code lives in [07](../07-langgraph-advanced/09-human-approval-flows.md).
5. Carry the two maps above into [Section 07](../07-langgraph-advanced/) — every "loop" file there ([retry](../07-langgraph-advanced/05-retry-loops.md), [eval](../07-langgraph-advanced/06-evaluation-loops.md), [reflection](../07-langgraph-advanced/07-reflection-loops.md), [planning](../07-langgraph-advanced/08-planning-loops.md)) is one of these patterns rendered as production LangGraph.

---

## 🧰 The Common Substrate: These Are All Cycles

Every pattern here shares one mechanical reality: it is a **cycle** — a loop that runs until some condition is met. A single LLM call is a straight line (`input → output`). Reasoning patterns bend that line into a loop:

> 🧠 **The shape is always the same:** *do something → check it → decide whether to loop again or stop.* What differs between the patterns is **what "check it" means** (the model's opinion? a test? a human?) and **what "do something" means** (think harder? execute a plan step? repair an error?).

This is exactly why these patterns get their **deep, runnable LangGraph treatment in [Section 07 · LangGraph Advanced](../07-langgraph-advanced/)**: LangGraph exists to express cycles safely — conditional edges that loop back, a `recursion_limit` circuit breaker, durable state across iterations, and `interrupt()` for the human gate. This section teaches you the *patterns and judgment*; [06](../06-langgraph-fundamentals/) gives you the graph primitives; [07](../07-langgraph-advanced/) is where they become production machinery:

- [07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md) — self-correction (04) as a durable graph.
- [07 · Evaluation Loops](../07-langgraph-advanced/06-evaluation-loops.md) — grounded checking (03/04) with an evaluator node.
- [07 · Reflection Loops](../07-langgraph-advanced/07-reflection-loops.md) — generator/critic (03) wired with checkpoints.
- [07 · Planning Loops](../07-langgraph-advanced/08-planning-loops.md) — plan-execute/replan (02) as a state machine.
- [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md) — HITL (05) via `interrupt()`.

---

## ✅ What You Should Be Able To Do After This Section

- Explain *why* a single LLM call underperforms on hard tasks, and decompose a complex task into steps.
- Distinguish **prompt-level** reasoning (CoT inside one call) from **orchestration-level** reasoning (a multi-node loop) — and pick the right altitude.
- Choose between **ReAct** (interleaved reason/act) and **plan-and-execute** (upfront plan + executor), and add **re-planning** when reality diverges.
- Build a **reflection** loop (generate → critique → revise) — and judge honestly when it helps vs wastes tokens.
- Build a **grounded self-correction** loop that feeds *real* errors (test failures, schema violations, DB errors) back for a retry, and understand why this beats ungrounded self-critique.
- Place **humans** at the right decision points — approval, edit/review, tool confirmation, disambiguation — without turning your agent into a form-filling chore.

---

## 🔗 Where This Leads

- **[Section 03 · Tools & Agents](../03-tools-and-agents/)** — [ReAct agents](../03-tools-and-agents/06-react-agents.md) is the interleaved reason/act loop that [01](./01-multi-step-reasoning.md) generalizes; the [agent loop](../03-tools-and-agents/04-agents.md) is the substrate all these patterns sit on.
- **[Section 06 · LangGraph Fundamentals](../06-langgraph-fundamentals/)** — [conditional edges](../06-langgraph-fundamentals/04-conditional-edges.md) and [state/reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) are the primitives that turn each pattern into a real loop.
- **[Section 07 · LangGraph Advanced](../07-langgraph-advanced/)** — the production home of every pattern here (retry, eval, reflection, planning, human-approval loops + [durable execution](../07-langgraph-advanced/10-durable-execution.md)).
- **[Section 08 · Multi-Agent Systems](../08-multi-agent-systems/)** — a [supervisor](../08-multi-agent-systems/02-supervisor-patterns.md) is a *planner*; specialist agents are *executors*; a critic agent is *reflection* at the team level.
- **[Section 10 · Observability & Eval](../10-observability-and-evaluation/)** — [evaluation frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md) and [guardrails](../10-observability-and-evaluation/05-guardrails.md) provide the grounded signals that self-correction (04) depends on.

> 🎯 **Section thesis:** Reliable reasoning is an *architecture*, not a prompt. You give the model room to think (01), a plan to follow (02), a critic to answer to (03), a ground-truth signal to correct against (04), and a human for the high-stakes calls (05). Each is a loop; the best loops are closed by something *outside* the model.
