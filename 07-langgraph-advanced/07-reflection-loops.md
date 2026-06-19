# Reflection Loops (Generator + Critic in a Graph)

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Evaluation Loops](./06-evaluation-loops.md), [Retry Loops](./05-retry-loops.md), [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md), [Reflection (concept)](../05-reasoning-patterns/03-reflection.md)
> **You'll be able to:** implement **reflection** as a LangGraph cycle — a **generator** node that drafts, a **reflector/critic** node that critiques, and a **revise** loop that improves the draft using stored critiques — stopping when the critic is satisfied *or* a max-iteration bound is hit.

## 📌 What You'll Learn
- What **reflection** is as a graph (generator ↔ critic ↔ revise), and how it differs from a numeric [evaluation gate](./06-evaluation-loops.md): the critic produces **actionable prose**, and the same conversation accumulates.
- How to store critiques (and drafts) in **state** so each revision builds on the last instead of starting over.
- The **stopping condition**: a `satisfied` signal from the critic *and* a hard `max_iterations` bound — and why you need both.
- The **two-actor framing** (separate generator and critic personas) and why splitting the roles produces better output than one model marking its own homework.
- How to use the **message list** to make the critique visible to the generator on the loop-back.
- When reflection is worth its cost — and when it's overkill.

## 🧠 Intuition First (Why This Exists)

A first draft is rarely a good final draft — for humans *or* models. The single most reliable way to improve LLM output, short of a better model, is to **let the model see its own work and respond to a critique of it.** That's reflection: *draft → critique → revise → critique → … → done.* The model that wrote the essay is often blind to its own gaps; a model wearing a *critic's hat* — "be a harsh reviewer; find what's wrong" — surfaces concrete, fixable problems that the next revision can address.

You met reflection as a *concept* in [05 · Reflection](../05-reasoning-patterns/03-reflection.md). This lesson makes it **concrete as a graph**: the generator and critic become **nodes**, the critique lives in **state**, and the revise step is a **back-edge** that loops until the critic says "ship it" or you hit a ceiling. LangGraph is the natural home for this because reflection is inherently *cyclic and stateful* — exactly what a chain can't express and a graph can.

> 🧠 **Analogy — writer and editor.** A writer produces a draft (generate). An editor reads it and writes margin notes: "the intro buries the lede," "this claim needs a source," "cut the third paragraph" (critique). The writer revises *in response to those specific notes* — not by rewriting blindly, but by addressing each one (revise). They go a few rounds. The editor eventually signs off ("this is ready") — or the deadline hits and they ship the best version they have (the bound). Reflection is that writer/editor loop with two instances of an LLM playing the two roles, and the graph is the room they pass the manuscript back and forth in.

**What life was like before.** People asked a model for an answer and accepted draft #1, or manually pasted "now critique that and improve it" back into a chat — unstructured, unbounded, and impossible to productionize. The graph formulation names the roles (generator/critic nodes), persists the critiques (state), and bounds the loop (counter) so it's a *reliable component*, not a chat trick.

> 🎯 **Reflection vs. evaluation gate (read this).** [Evaluation loops](./06-evaluation-loops.md) produce a **score** and a pass/fail gate — great when "good" is measurable. **Reflection** produces an **open-ended critique** ("here's *what* to fix and *why*") and feeds the *whole dialogue* forward — better when improvement is qualitative and iterative. In practice they blend: a critic can emit both a `satisfied` flag *and* prose feedback. Reflection is the prose-heavy, conversation-carrying cousin of the evaluation gate.

## 🏗️ Mental Model — Two Actors, One Loop

```mermaid
flowchart LR
    START([START]) --> G["🖊️ generate / revise<br/>draft using the task<br/>+ latest critique"]
    G --> C["🔎 reflect (critic)<br/>critique the draft:<br/>what's weak + is it good enough?"]
    C --> R{"satisfied?"}
    R -->|"yes — ship"| OUT([END · final draft])
    R -->|"no AND iter &lt; MAX"| G
    R -->|"no AND iter ≥ MAX"| STOP["stop: return best/last draft<br/>(don't loop forever)"]
    STOP --> ENDM([END])

    classDef gen fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef crit fill:#ede9fe,stroke:#6d28d9,color:#000
    classDef gate fill:#fff3cd,stroke:#f57f17,color:#000
    classDef stop fill:#f8d7da,stroke:#c62828,color:#000
    class G gen
    class C crit
    class R gate
    class STOP,ENDM stop
```
*Notice the **same node** handles both the first draft and every revision — the difference is just whether a critique is present in state. The critic owns the **stopping decision** (`satisfied`), and the **iteration bound** is the safety net for when the critic is never satisfied. Three branches again: satisfied, bounded-revise, and out-of-budget — the recurring shape of every loop in this section.*

Two anchors to hold:
1. **Two distinct personas.** The generator is "a helpful writer"; the critic is "a harsh, specific reviewer." Same model is fine; *different prompts* are essential. A model is a much better critic of text in front of it than a predictor of its own future quality.
2. **Critiques accumulate in state.** Each revision sees the prior critique(s). The loop *converges* because each pass is informed by the last — not a fresh random redraw.

## ⚙️ How It Works

### The reflection cycle as a state machine

```mermaid
stateDiagram-v2
    [*] --> generate
    generate --> reflect: draft written to state
    reflect --> decide: critique + satisfied flag written to state
    decide --> [*]: satisfied == True  (SHIP)
    decide --> generate: not satisfied AND iterations < MAX  (revise)
    decide --> stop: iterations >= MAX  (give up gracefully)
    stop --> [*]

    note right of generate
        First pass: draft from the task.
        Later passes: revise using the
        stored critique(s).
    end note
    note right of reflect
        Critic persona. Emits:
        - satisfied: bool  (the OFF switch)
        - critique: str    (what to fix)
    end note
```
*Notice the critic's `satisfied` boolean is the loop's natural off-switch, and `iterations >= MAX` is the forced off-switch. A reflection loop with only the first and not the second is the classic infinite-loop trap — a perfectionist critic will keep finding "one more thing."*

### Where to keep the conversation: messages vs. fields

You have two equally valid ways to carry critiques forward:

| Approach | How | Best when |
|---|---|---|
| **Message list** (`add_messages`) | Generator and critic append to one shared `messages` channel; the critique *is* a message the generator sees next turn | You want the full back-and-forth visible (most reflection demos use this) |
| **Explicit fields** | Keep `draft`, `critique`, `iterations` as separate typed keys | You want a clean, queryable state and don't need the raw dialogue |

Both work; the message-list version mirrors how the famous LangGraph "Reflection" example is built, and the explicit-fields version is easier to test. We'll show both.

### Generator and critic as a sequence

```mermaid
sequenceDiagram
    participant U as Task
    participant Gen as Generator (writer)
    participant Crit as Critic (reviewer)
    participant S as State

    U->>Gen: task
    Gen->>S: draft v1
    S->>Crit: draft v1
    Crit->>S: critique #1 + satisfied=false
    S->>Gen: draft v1 + critique #1
    Gen->>S: draft v2 (addresses critique)
    S->>Crit: draft v2
    Crit->>S: critique #2 + satisfied=true
    Note over Crit,S: satisfied → loop exits, ship draft v2
```
*Notice each generator turn is conditioned on the **previous critique**, and the critic's `satisfied` flag ends the exchange. The state is the shared notebook both actors read and write.*

## 💻 Code Examples

> 💡 Requires `langgraph`, a provider package, and `pydantic` — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. Reflection with explicit fields (clearest mental model)

A generator drafts, a critic returns a **structured** verdict (`satisfied` + `critique`), and the loop revises until satisfied or `MAX_ITERATIONS`.

```python
from typing import Optional, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

MAX_ITERATIONS = 3

class Critique(BaseModel):
    """The critic's verdict — structured so the edge can branch and the
    generator gets concrete guidance."""
    satisfied: bool = Field(description="True if the draft is good enough to ship.")
    critique: str = Field(description="Specific, actionable problems to fix. Empty if satisfied.")

class State(TypedDict):
    task: str
    draft: str
    critique: Optional[str]
    iterations: int

# Same model, DIFFERENT personas (this is the key to good reflection).
writer = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.6)
critic = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).with_structured_output(Critique)

def generate(state: State) -> dict:
    sys = SystemMessage("You are a skilled writer. Produce clear, well-structured prose.")
    if state.get("critique"):
        # REVISION: condition the next draft on the prior critique → convergence.
        user = (f"Task: {state['task']}\n\nYour previous draft:\n{state['draft']}\n\n"
                f"Revise it to address this critique:\n{state['critique']}")
    else:
        user = f"Task: {state['task']}"
    draft = writer.invoke([sys, HumanMessage(user)]).content
    return {"draft": draft, "iterations": state["iterations"] + 1}

def reflect(state: State) -> dict:
    sys = SystemMessage(
        "You are a HARSH, specific editor. Find concrete weaknesses: unclear claims, "
        "missing structure, unsupported statements, verbosity. Only set satisfied=True "
        "if you would publish this as-is."
    )
    verdict: Critique = critic.invoke([sys, HumanMessage(
        f"Task: {state['task']}\n\nDraft to critique:\n{state['draft']}"
    )])
    return {"critique": "" if verdict.satisfied else verdict.critique,
            # stash satisfied via the empty-critique convention; or add a bool field
            }

def decide(state: State) -> str:
    if not state["critique"]:                      # critic was satisfied
        return "done"
    if state["iterations"] < MAX_ITERATIONS:       # BOUND: bounded revise-loop
        return "revise"
    return "stop"                                  # out of budget → ship last draft

builder = StateGraph(State)
builder.add_node("generate", generate)
builder.add_node("reflect", reflect)
builder.add_edge(START, "generate")
builder.add_edge("generate", "reflect")
builder.add_conditional_edges("reflect", decide,
                              {"revise": "generate", "done": END, "stop": END})
graph = builder.compile()

out = graph.invoke({"task": "Explain why LangGraph suits cyclic agent workflows.",
                    "draft": "", "critique": None, "iterations": 0})
print(out["draft"], "\n--- iterations:", out["iterations"])
```

> ✅ The two **personas** do the heavy lifting. A generic "improve this" critic produces vague notes; a "harsh, specific editor" persona produces fixable ones. Invest your prompt-engineering here.

### 2. Reflection over the message list (the classic LangGraph shape)

Here generator and critic share one `messages` channel — the critique literally becomes the next message the generator reads. This mirrors the well-known LangGraph reflection tutorial.

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

MAX_REFLECTIONS = 3  # number of critic passes → bounds the loop

class State(TypedDict):
    messages: Annotated[list, add_messages]

writer_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.7)
critic_model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

def generate(state: State) -> dict:
    sys = SystemMessage("You are an essayist. Write or revise the essay. If the last "
                        "message is a critique, produce an improved version.")
    reply = writer_model.invoke([sys] + state["messages"])
    return {"messages": [reply]}   # appended via add_messages

def reflect(state: State) -> dict:
    sys = SystemMessage("You are a demanding critic. Critique the essay above with "
                        "specific, actionable suggestions. Start with 'GOOD ENOUGH' "
                        "on its own line if it's ready to publish.")
    # Present the latest essay back to the critic as the thing to review.
    critique = critic_model.invoke([sys] + state["messages"])
    # Re-wrap as a HumanMessage so the generator treats it as instructions next turn.
    return {"messages": [HumanMessage(critique.content)]}

def should_continue(state: State) -> str:
    # Stop if the critic signalled completion...
    if "GOOD ENOUGH" in state["messages"][-1].content:
        return "done"
    # ...or if we've hit the reflection budget. Count critic (Human) turns after the
    # first user message. Two messages per round (essay + critique).
    rounds = (len(state["messages"]) - 1) // 2
    return "reflect" if rounds < MAX_REFLECTIONS else "done"   # BOUND

builder = StateGraph(State)
builder.add_node("generate", generate)
builder.add_node("reflect", reflect)
builder.add_edge(START, "generate")
builder.add_conditional_edges("generate", should_continue,
                              {"reflect": "reflect", "done": END})
builder.add_edge("reflect", "generate")    # the revise loop-back
graph = builder.compile()

result = graph.invoke({"messages": [HumanMessage(
    "Write a 150-word argument that bounded loops are essential in agentic graphs."
)]})
print(result["messages"][-1].content)
```

*Notice the trick: the critic's output is re-wrapped as a `HumanMessage` so that, on the loop-back, the generator reads it as a fresh instruction ("here's what to fix") and naturally produces a revision. The `add_messages` reducer accumulates the whole writer/critic dialogue — that growing context is what makes the loop converge.*

> 🐛 **Context grows every round.** Because the full dialogue accumulates, a reflection loop's prompt gets longer (and pricier) each pass. Keep `MAX_REFLECTIONS` small (2–4), and for long documents consider summarizing or pruning old turns — see [Context Engineering](../04-memory-and-context/06-context-engineering.md).

### 3. Add best-so-far + a satisfied flag (production refinement)

Combine the structured-verdict clarity of example 1 with best-so-far tracking from [evaluation loops](./06-evaluation-loops.md), so a stubborn critic never costs you a good earlier draft.

```python
# Sketch — extend example 1's State and reflect():
#   class State(TypedDict):
#       task: str; draft: str; critique: Optional[str]; iterations: int
#       satisfied: bool                      # explicit, instead of the empty-string trick
#       best_draft: Optional[str]            # track the best we've seen
#
#   def reflect(state):
#       verdict = critic.invoke(...)         # Critique{satisfied, critique, score?}
#       updates = {"critique": verdict.critique, "satisfied": verdict.satisfied}
#       # Heuristic: prefer a satisfied draft; else keep the longest non-empty, etc.
#       if verdict.satisfied or state.get("best_draft") is None:
#           updates["best_draft"] = state["draft"]
#       return updates
#
#   def decide(state):
#       if state["satisfied"]:               return "done"
#       if state["iterations"] < MAX:        return "revise"
#       return "stop"                        # on "stop", caller reads best_draft
```

> ✅ Giving the critic an explicit `satisfied: bool` (rather than sniffing for a magic string) makes the stop condition robust and unit-testable.

## 🌍 Real-World Connection

A research-report generator drafts an executive summary from gathered notes, then a **critic node** ("a skeptical principal analyst") checks it for unsupported claims, missing caveats, and burying the conclusion. The first critique is usually substantive — "the headline number isn't sourced; the risks section is hand-wavy" — and the generator's revision closes those gaps. The loop is bounded to 3 reflections because a perfectionist critic would otherwise nitpick forever, and the system tracks best-so-far so it never ships a regression. This is exactly the pattern in the [research agent project](../12-projects/04-research-agent.md), and it composes with everything else in this section: a [retry loop](./05-retry-loops.md) guards the model calls inside each node, an [evaluation gate](./06-evaluation-loops.md) can sit *after* reflection as a final programmatic floor, and a [human-approval step](./09-human-approval-flows.md) can pause before the report is sent. Reflection is the quality engine; the bound is what makes it shippable.

## ✅ Best Practices
- **Split the personas.** Generator = helpful writer; critic = harsh, specific reviewer. Different *prompts*, even if the same model. This is the single biggest quality lever.
- **Make the critic emit `satisfied: bool`** (structured) as the off-switch — don't rely on parsing magic strings.
- **Always bound the loop** with a small `max_iterations` (2–4). A critic can always find "one more thing"; the bound is what guarantees termination.
- **Feed critiques forward** — each revision must be conditioned on the prior critique, or the loop is just random redrawing.
- **Track best-so-far** so a stubborn critic or a regressive revision never costs you a good draft.
- **Watch context growth.** The dialogue accumulates each round; keep iterations low and prune/summarize for long documents ([context engineering](../04-memory-and-context/06-context-engineering.md)).
- **Use it where it pays.** Reflection shines on open-ended generation (essays, plans, code, reports). For short factual answers it's usually overkill.
- **Reserve `temperature`** sensibly: a little creativity for the writer, `0` for the critic (stable judgments).

## ❌ Anti-Patterns
- ❌ **No iteration bound** — trusting the critic to stop. Perfectionist critics loop forever; this is the top failure mode.
- ❌ **One persona for both roles** — "write an essay and then critique it" in a single call dilutes both jobs and produces soft self-criticism.
- ❌ **Discarding critiques between rounds** — revising without showing the model the prior critique defeats the entire purpose.
- ❌ **Reflecting on everything** — adding a 3× cost/latency loop to tasks that don't need it. Gate reflection to high-value outputs.
- ❌ **Letting context balloon** — never pruning the dialogue on long documents, until you hit context limits and costs.
- ❌ **Sniffing for a magic string** ("GOOD ENOUGH") as the only stop signal without a bound — brittle if the critic phrases it differently.
- ❌ **Shipping the last draft** when an earlier one was better (no best-so-far).

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loop never ends / `GraphRecursionError` | No `max_iterations`, or critic never sets `satisfied` | Add an iteration counter + bound; give the critic an explicit `satisfied` flag and clear pass criteria |
| Revisions don't improve / drift | Prior critique not fed into the generator | Inject the latest critique into the revision prompt (or share the `messages` channel) |
| Critic is too soft, ships weak drafts | Vague critic persona, lenient criteria | Strengthen the persona ("harsh, specific reviewer"), demand concrete issues, raise the bar |
| Critic is too harsh, never satisfied | Unbounded perfectionism | Lower the bar to "publishable, not perfect"; the iteration bound forces a stop regardless |
| Costs/latency balloon over rounds | Accumulating dialogue + many iterations | Cap iterations (2–4); prune/summarize old turns for long docs |
| Final output worse than an earlier draft | Shipping last, not best | Track `best_draft` and return it on the stop branch |
| Stop condition flaky | Relying on a magic substring | Use a structured `satisfied: bool` instead |
| Generator ignores the critique | Critique not framed as an instruction | Re-wrap the critique as a `HumanMessage`/explicit "fix this" directive |

## 🛠️ Exercise / Mini-Challenge

1. **Build the explicit-fields loop.** Recreate example 1 to refine a product description. Print the draft after each iteration (use `stream_mode="values"`) and watch it improve. Confirm it stops when `satisfied` flips true.
2. **Force the bound.** Make the critic *never* satisfied (hardcode `satisfied=False`). Confirm the loop stops at `MAX_ITERATIONS` instead of running forever, and ships the last draft. Then add best-so-far and ship that instead.
3. **Message-list version.** Implement example 2 and inspect `result["messages"]` — identify each writer draft and each critic turn. Explain why re-wrapping the critique as a `HumanMessage` makes the generator revise.
4. **Compare to a gate.** Take your example-1 graph and replace the prose critic with a numeric [evaluation gate](./06-evaluation-loops.md) (`score ≥ 8`). In two sentences, say when you'd prefer the prose critic vs. the numeric gate.

<details>
<summary>💡 Solution sketch (4)</summary>

Prefer the **prose critic** when improvement is qualitative and the model benefits from *specific guidance* ("the intro buries the lede") — essays, plans, code. Prefer the **numeric gate** when "good" is measurable and you mainly need a pass/fail decision with a threshold (format compliance, factual completeness scored by a rubric). They blend: a critic that returns both `satisfied` and a `score` gives you the guidance *and* a clean branch.
</details>

## 🎯 Key Takeaways
- **Reflection as a graph** = generator node + critic node + a bounded revise loop; the critic's `satisfied` flag is the off-switch and `max_iterations` is the safety net.
- It's the **prose-carrying cousin of the [evaluation gate](./06-evaluation-loops.md)**: open-ended critique + accumulating dialogue, rather than a numeric pass/fail.
- **Two distinct personas** (writer vs. harsh reviewer) drive quality far more than using two different models.
- **Critiques must accumulate in state** and condition each revision — that's why the loop *converges* instead of producing random redraws.
- **Always bound it** (2–4 iterations), **track best-so-far**, and **watch context growth** as the dialogue accumulates.
- Use reflection for high-value, open-ended generation; it's overkill for short factual answers.

## 🔗 Related Topics
- [Reflection (concept)](../05-reasoning-patterns/03-reflection.md) — the conceptual treatment this lesson operationalizes.
- [Evaluation Loops](./06-evaluation-loops.md) — the numeric-gate sibling; blend the two for guidance + a clean branch.
- [Retry Loops](./05-retry-loops.md) — the same bounded-loop skeleton triggered by errors.
- [Self-Correction](../05-reasoning-patterns/04-self-correction.md) — closely related: catching and fixing one's own mistakes.
- [Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) · [State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — the primitives.
- [Context Engineering](../04-memory-and-context/06-context-engineering.md) — managing the growing reflection dialogue.
- [Research Agent project](../12-projects/04-research-agent.md) — reflection in a full build.
- 📒 [LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: What is reflection as a LangGraph pattern?** *A cycle of a generator node and a critic node: the generator drafts, the critic critiques, and a back-edge revises the draft using the critique — looping until the critic is satisfied or a max-iteration bound is reached.*
- **Q: How is it different from an evaluation loop?** *An evaluation loop branches on a numeric score (pass/fail gate); reflection branches on an open-ended critique and carries the whole dialogue forward. Reflection gives the generator specific guidance; the gate gives a clean threshold decision. They blend.*
- **Q: Why use two personas instead of one model self-grading?** *A model critiquing text in front of it (as a reviewer) is more reliable than the same call predicting its own quality. Distinct prompts ("helpful writer" vs. "harsh reviewer") yield concrete, actionable critiques and better revisions.*
- **Q: How do you stop a reflection loop?** *Two conditions: the critic's `satisfied` flag (natural stop) AND a hard `max_iterations` counter (forced stop) — because a perfectionist critic may never be satisfied.*
- **Q: Why must critiques be stored in state?** *So each revision is conditioned on the prior critique; otherwise the loop produces random redraws instead of converging. The message-list (`add_messages`) or explicit fields both work.*
- **Q: What's the main cost concern?** *The dialogue accumulates each round, so prompts grow longer and pricier; keep iterations low (2–4) and prune/summarize for long documents.*
- **Further reading:** LangGraph [Reflection tutorial](https://langchain-ai.github.io/langgraph/tutorials/reflection/reflection/) and the Reflexion line of work; conceptual treatment in [05 · Reflection](../05-reasoning-patterns/03-reflection.md).
