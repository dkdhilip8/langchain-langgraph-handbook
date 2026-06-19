# Reflection

> **Level:** 🟡 Intermediate
> **Section:** 05-reasoning-patterns · **Prerequisites:** [05 · Multi-Step Reasoning](./01-multi-step-reasoning.md), [05 · Planning](./02-planning.md), [01 · Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** build a generate → critique → revise loop, use a separate critic prompt/model, apply Reflexion-style in-context learning, and judge honestly when reflection helps vs wastes tokens.

## 📌 What You'll Learn
- The **reflection / self-critique** pattern: the **generate → critique → revise** loop.
- Why a **separate critic** (different prompt, sometimes different model) beats asking one prompt to "do it well."
- **Reflexion**: turning critiques into *in-context lessons* the agent carries into the next attempt.
- The honest engineering question: **when reflection genuinely improves output vs when it just burns tokens** — and the answer hinges on the *source of the feedback*.
- How this becomes a LangGraph loop (forward pointer to [07 · Reflection Loops](../07-langgraph-advanced/07-reflection-loops.md)).

## 🧠 Intuition First (Why This Exists)

A first draft is rarely a final draft. Writers revise, coders refactor, designers iterate. The reason is universal: **it's easier to recognize a flaw than to avoid it in the first place.** Producing a perfect answer in one pass is hard; *looking at an answer and spotting what's weak* is comparatively easy. Reflection exploits exactly this asymmetry in LLMs.

The pattern: the model **generates** a candidate, then **critiques** it ("what's wrong, missing, or weak here?"), then **revises** based on the critique. Repeat until the critique says "good enough" or you hit a budget.

> 🧠 **The analogy.** Reflection is the **author and editor in one head.** The author writes a draft; the editor reads it cold and says "the intro buries the lede, paragraph 3 is unsupported, the tone drifts." The author rewrites with those notes. You get a better essay not because the author got smarter, but because *the editing pass caught things the drafting pass couldn't.* Crucially — a good editor reads with **fresh, critical eyes**, which is why we give the critic a *different prompt* (and sometimes a different model) from the generator.

But there's a catch that this whole file builds toward, and it's the thing that separates engineers who use reflection well from those who cargo-cult it:

> 🧠 **Reflection without an external signal is the model grading its own homework.** If the critic is the *same model with the same blind spots*, it can be blind to the very errors it made — or worse, "fix" things that were fine, drifting away from a correct answer. Reflection helps most when the critique is **grounded** (a rubric, a checklist, a real error, a test result). Pure "are you sure? try again" self-reflection is unreliable. (When the signal is a *test/compiler/schema*, that's [self-correction](./04-self-correction.md) — the reliable cousin of reflection.)

## 🏗️ Mental Model — The Reflection Loop

```mermaid
flowchart TD
    Task["🎯 Task"] --> Gen["✍️ GENERATE<br/>produce a draft"]
    Gen --> Crit["🔍 CRITIQUE<br/>(separate critic)<br/>find flaws vs criteria"]
    Crit --> Judge{"Good<br/>enough?"}
    Judge -->|"yes / budget hit"| Done["✅ Final answer"]
    Judge -->|"no — here's what's wrong"| Revise["♻️ REVISE<br/>regenerate using the critique"]
    Revise --> Crit

    classDef gen fill:#dcfce7,stroke:#15803d,color:#000
    classDef crit fill:#fef3c7,stroke:#b45309,color:#000
    classDef done fill:#dbeafe,stroke:#1d4ed8,color:#000
    class Gen,Revise gen
    class Crit crit
    class Done done
```
*Notice the loop is `generate → critique → revise → critique …`, and the **exit is the critic's verdict** ("good enough") or a budget cap. The critique is not thrown away — it's the input to the revision. The quality of the whole loop is capped by the **quality of the critic**: a vague critic ("make it better") yields vague revisions; a specific, criteria-driven critic yields targeted fixes.*

The generator and critic are two **roles**, not necessarily two models:

```mermaid
flowchart LR
    subgraph Roles["Two roles (often one model, two prompts)"]
        G["🎨 GENERATOR<br/>'produce the best answer'"]
        C["🧐 CRITIC<br/>'find every flaw vs this rubric'"]
    end
    G -->|"draft"| C
    C -->|"critique"| G

    classDef g fill:#dcfce7,stroke:#15803d,color:#000
    classDef c fill:#fef3c7,stroke:#b45309,color:#000
    class G g
    class C c
```
*Notice the **adversarial framing**: the generator optimizes for "good", the critic optimizes for "find what's wrong". Giving them opposing goals (even via different prompts on the same model) surfaces flaws that a single "do it well" prompt glosses over. The critic should be *harsh and specific*.*

## ⚙️ How It Works

### The generator and the critic

The generator is what you'd write anyway. The critic is the new piece — and it must be **specific and criteria-driven** to be useful. "Critique this" gives mush; "check it against these 4 criteria and list concrete, actionable fixes" gives leverage.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

generator = ChatPromptTemplate.from_messages([
    ("system", "You write concise, well-structured technical explanations."),
    ("human", "{task}\n\nFeedback to address (if any):\n{critique}"),
]) | model | StrOutputParser()

# The critic: a DIFFERENT prompt with an opposing goal + explicit criteria.
critic = ChatPromptTemplate.from_messages([
    ("system",
     "You are a demanding technical editor. Critique the draft against these criteria:\n"
     "1) Accuracy  2) Completeness (no key idea missing)  3) Clarity  4) Concision.\n"
     "List specific, actionable problems. If the draft fully meets all criteria, "
     "respond with EXACTLY 'APPROVED' and nothing else."),
    ("human", "Task: {task}\n\nDraft:\n{draft}"),
]) | model | StrOutputParser()

task = "Explain why vector databases use approximate nearest-neighbor search."
draft = generator.invoke({"task": task, "critique": "(none — first draft)"})
notes = critic.invoke({"task": task, "draft": draft})
print("CRITIQUE:\n", notes)
# e.g. "1) Accuracy: conflates HNSW with IVF. 2) Completeness: doesn't mention the
#       recall/latency trade-off. 3) Clarity: jargon 'ANN' used before defined. ..."
```

> ✅ **The critic needs a rubric.** The single biggest lever on reflection quality is *what you tell the critic to check*. Bake your real quality bar into the criteria (accuracy, completeness, tone, format, safety). A critic with a checklist is grounded *enough* to be useful even without external tools.

### The full generate → critique → revise loop

```python
def reflect_and_improve(task: str, max_rounds: int = 3) -> str:
    draft = generator.invoke({"task": task, "critique": "(none — first draft)"})
    for round_num in range(max_rounds):
        notes = critic.invoke({"task": task, "draft": draft})
        if notes.strip() == "APPROVED":          # critic's verdict = the exit
            break
        # Revise: feed the critique back into the generator.
        draft = generator.invoke({"task": task, "critique": notes})
    return draft

final = reflect_and_improve("Explain ANN search in vector DBs in ~120 words.")
print(final)
```

> 🐛 **Always cap the rounds.** Two failure modes lurk: a perfectionist critic that *never* says APPROVED (infinite loop), and a critic that nitpicks the draft into something *worse*. `max_rounds` (typically 1–3) bounds both. Most of the quality gain comes in the **first** reflection pass; returns diminish fast.

### Reflexion — turning critiques into durable lessons

[Reflexion](https://arxiv.org/abs/2303.11366) (Shinn et al., 2023) adds memory to reflection: instead of only revising the current draft, the agent writes a **reflection** — a self-note about *what went wrong and what to do differently* — and carries it into future attempts as in-context guidance. It's reflection that **learns across attempts**, not just within one.

```mermaid
flowchart TD
    A["Attempt"] --> Eval["Evaluate<br/>(reward / outcome)"]
    Eval -->|"failed"| Refl["📝 Write a REFLECTION<br/>'I failed because X;<br/>next time do Y'"]
    Refl --> Mem["🧠 Reflection memory<br/>(in-context, grows)"]
    Mem --> A
    Eval -->|"succeeded"| Done["✅ Done"]

    classDef refl fill:#fef3c7,stroke:#b45309,color:#000
    classDef mem fill:#ede9fe,stroke:#6d28d9,color:#000
    class Refl refl
    class Mem mem
```
*Notice the **reflection memory** accumulates across attempts — each failure becomes a lesson prepended to the next try. This is in-context learning, not weight updates: the model "learns" by reading its own past reflections. It works best when there's a real signal (a reward, a pass/fail) telling it the attempt failed — see the connection to [self-correction](./04-self-correction.md). These reflections are exactly the kind of episodic memory [04 · Retrieval Memory](../04-memory-and-context/05-retrieval-memory.md) can persist across sessions.*

```python
# Reflexion-style: keep a growing list of lessons and prepend them to each attempt.
def reflexion(task: str, evaluate, max_attempts: int = 3) -> str:
    """`evaluate(answer) -> (ok: bool, signal: str)` is the GROUNDED check (test, rubric…)."""
    lessons: list[str] = []
    answer = ""
    for _ in range(max_attempts):
        guidance = "Lessons from past attempts:\n" + "\n".join(f"- {l}" for l in lessons) \
                   if lessons else "(first attempt)"
        answer = generator.invoke({"task": f"{task}\n\n{guidance}", "critique": ""})
        ok, signal = evaluate(answer)            # ← grounded signal closes the loop
        if ok:
            break
        # Write a reflection ABOUT the failure to carry forward.
        lesson = critic.invoke({"task": task,
                                "draft": f"{answer}\n\nIt failed because: {signal}"})
        lessons.append(lesson)
    return answer
```

> 🧠 **Reflexion ≈ reflection + episodic memory + a real outcome signal.** It shines in iterative settings (coding, games, multi-attempt tasks) where you get a genuine pass/fail. Without an outcome signal, the "lessons" are just guesses — the same caveat as plain reflection.

## 🔁 Generator/Critic as a Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant G as Generator (LLM)
    participant Cr as Critic (LLM, harsh + rubric)
    U->>G: task
    G-->>Cr: draft v1
    Cr-->>G: critique (specific, actionable)
    Note over G,Cr: revise using the critique
    G-->>Cr: draft v2
    Cr-->>G: "APPROVED"
    G-->>U: final answer
    Note over U,Cr: capped at max_rounds; most gain is in round 1
```
*Notice the back-and-forth: each draft is reviewed before the next is produced, and the loop ends when the critic approves (or the budget runs out). The user only sees the final, revised answer — the critique cycle is internal.*

## 💻 Code Example — reflection as a LangGraph loop

The loop above as a graph — which is what you'll actually ship, because it gives you streaming, checkpoints, and a clean place to swap a *grounded* critic in later. (The production version with persistence is [07 · Reflection Loops](../07-langgraph-advanced/07-reflection-loops.md).)

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph import StateGraph, START, END

class ReflectState(TypedDict):
    task: str
    draft: str
    critique: str
    revisions: Annotated[int, operator.add]   # count rounds (reducer adds)

MAX_REVISIONS = 3

def generate(state: ReflectState) -> dict:
    draft = generator.invoke({
        "task": state["task"],
        "critique": state.get("critique") or "(none — first draft)",
    })
    # On a revision, bump the counter; first draft doesn't count as a revision.
    return {"draft": draft, "revisions": 1 if state.get("critique") else 0}

def reflect(state: ReflectState) -> dict:
    notes = critic.invoke({"task": state["task"], "draft": state["draft"]})
    return {"critique": notes}

def should_revise(state: ReflectState) -> str:
    if state["critique"].strip() == "APPROVED":
        return END
    if state["revisions"] >= MAX_REVISIONS:    # budget circuit breaker
        return END
    return "generate"

builder = StateGraph(ReflectState)
builder.add_node("generate", generate)
builder.add_node("reflect", reflect)
builder.add_edge(START, "generate")
builder.add_edge("generate", "reflect")
builder.add_conditional_edges("reflect", should_revise, {"generate": "generate", END: END})
graph = builder.compile()

out = graph.invoke({"task": "Explain ANN search in vector DBs in ~120 words.",
                    "draft": "", "critique": "", "revisions": 0})
print(out["draft"])
```

```mermaid
stateDiagram-v2
    [*] --> generate
    generate --> reflect
    reflect --> generate: critique != APPROVED and revisions < MAX
    reflect --> [*]: APPROVED or budget hit

    note right of reflect
      Two exits guarantee termination:
      • critic says APPROVED
      • revision budget reached
    end note
```
*Notice the **two independent exit conditions** — approval OR budget. Either one ends the loop, so a stubborn critic can never spin forever. This is the same loop skeleton as [multi-step reasoning](./01-multi-step-reasoning.md), with `reflect` as the "check" node.*

## ⚖️ When Reflection Helps vs Wastes Tokens

This is the section's most important judgment call. Reflection roughly **2–4×'s your token cost and latency** (multiple generate+critique passes). It's worth it only sometimes:

```mermaid
flowchart TD
    Q{"Is the critique<br/>GROUNDED?"} -->|"Yes: rubric, real error,<br/>test result, retrieved facts"| Help["✅ Reflection helps<br/>(targeted, real fixes)"]
    Q -->|"No: 'are you sure?'<br/>same model, no criteria"| Risk["⚠️ Often wastes tokens<br/>(can even degrade)"]
    Help --> Q2{"High-value or<br/>iterated output?"}
    Q2 -->|"yes (report, code, plan)"| Do["Use reflection<br/>(1-3 rounds)"]
    Q2 -->|"no (cheap, one-off)"| Skip["Skip — not worth cost"]

    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    classDef bad fill:#fde2e4,stroke:#b91c1c,color:#000
    class Help,Do good
    class Risk,Skip bad
```
*Notice the gate is **groundedness of the critique first, value of the output second.** A grounded critic on a high-value artifact (a report, generated code, a plan) is reflection's sweet spot. An ungrounded "try again" critic on a cheap output is the waste case — and can even make the answer worse by second-guessing a correct one.*

| Reflection **helps** when… | Reflection **wastes tokens** when… |
|---|---|
| The critic has a **rubric / criteria** | The critic just says "are you sure? improve it" |
| Output is **high-value** (reports, code, plans, customer-facing) | Output is cheap, one-off, low-stakes |
| The task is **complex / multi-faceted** (easy to miss things) | The task is simple and the first answer is reliably right |
| There's an **external signal** (then prefer [self-correction](./04-self-correction.md)) | The model is grading its own work with the same blind spots |
| You **bound it** to 1–3 rounds | It loops unbounded chasing perfection |
| Recognizing flaws is easier than avoiding them (most writing/design) | The model literally can't tell good from bad here |

> 🧠 **The honest take.** Research on *pure* self-correction (no external feedback) is mixed-to-negative for reasoning tasks: models often *can't reliably find their own logical errors*, and self-critique can degrade correct answers. Reflection's reliable wins come from (a) a **specific rubric** that encodes what "good" means, or (b) a **real external signal** — at which point it's really [self-correction](./04-self-correction.md). Treat "just reflect again" as a hypothesis to *measure* ([evals](../10-observability-and-evaluation/04-evaluation-frameworks.md)), not a guaranteed upgrade.

## 🌍 Real-World Connection

Reflection is everywhere quality matters and a rubric exists. **Writing/report agents** draft a section, critique it against a style+accuracy rubric, and revise — the [research agent](../08-multi-agent-systems/06-research-agents.md) pattern. **Coding agents** use a *grounded* form: generate code, run it, read the failure, fix — that's reflection where the "critic" is a test suite ([self-correction](./04-self-correction.md)). **Constitutional / safety** systems generate a response, critique it against principles ("is this harmful, biased, off-policy?"), and revise — reflection against a constitution rubric (related to [guardrails](../10-observability-and-evaluation/05-guardrails.md)). The pattern that consistently works in production pairs a generator with a critic that has either a **concrete rubric** or a **real-world check** — never a bare "do better."

## ✅ Best Practices
- **Give the critic a rubric.** Specific criteria → specific, actionable critiques. This is the #1 lever.
- **Use opposing roles.** Generator optimizes for "good"; critic optimizes for "find flaws". Different prompts (and sometimes a different/cheaper model as the critic).
- **Make the critique actionable and feed it back.** The revision prompt must *receive* the critique, not just be told "improve."
- **Bound the rounds** (1–3). Most gain is in round one; cap to prevent infinite loops and over-editing.
- **Use a clear stop signal** ("respond EXACTLY 'APPROVED'") the loop can detect.
- **Prefer grounded feedback when available.** If you can run a test/validator, do — that's [self-correction](./04-self-correction.md) and it's more reliable than opinion.
- **Measure it.** A/B reflection vs no-reflection on real evals; keep it only where it actually wins.

## ❌ Anti-Patterns
- ❌ **"Are you sure? Try again" with no criteria.** Ungrounded self-critique is unreliable and can degrade good answers.
- ❌ **Same prompt as generator and critic.** No fresh perspective — the critic shares the generator's blind spots.
- ❌ **Unbounded loops.** A perfectionist critic never approves; you burn tokens forever or edit the answer worse.
- ❌ **Reflecting on trivial/cheap outputs.** The 2–4× cost isn't justified when the first answer is reliably fine.
- ❌ **Discarding the critique.** Generating a critique and then not threading it into the revision wastes the whole point.
- ❌ **Assuming reflection always helps.** It's a hypothesis to validate with evals, not a free win.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Revisions don't improve (or get worse) | Ungrounded critic / no rubric | Give the critic explicit criteria; or add a real check (→ [self-correction](./04-self-correction.md)) |
| Loop never ends | Critic never says "APPROVED" | Cap `max_rounds`; use an exact stop token; relax the rubric |
| Critique is vague ("make it better") | Critic prompt too open | Demand specific, numbered, actionable problems against criteria |
| Output drifts off-task across rounds | Task/constraints lost between revisions | Re-include the task + constraints in every revision prompt |
| Critic approves bad drafts | Rubric too lax / critic too lenient | Sharpen criteria; instruct the critic to be demanding; raise the bar |
| Costs ballooned | Too many rounds / reflecting everything | Limit to 1–2 rounds; only reflect on high-value outputs |
| Correct answer got "fixed" into a wrong one | Critic second-guessing without grounding | Only loop while the critic finds *concrete* faults; prefer grounded checks |

## 🛠️ Exercise / Mini-Challenge

1. **Build the loop.** Implement `generate → critique → revise` for "Write a 150-word explanation of HNSW indexing." Use a critic with a 4-point rubric (accuracy, completeness, clarity, concision) that emits `APPROVED` when satisfied. Print each round's critique.
2. **Generator vs critic separation.** Run the loop twice: once where the critic uses the *same* "do it well" prompt as the generator, once with a *harsh, rubric-driven* critic. Compare how many real flaws each surfaces.
3. **Bound it.** Set `max_rounds=2`. Verify the loop stops on approval *or* budget. Then sabotage the critic to never approve and confirm the budget still terminates it.
4. **Reflexion.** Implement the `reflexion` function with a toy `evaluate` (e.g., "answer must contain the words 'recall' and 'latency'"). Watch the lessons accumulate and the answer converge. Note this only works because `evaluate` is a *grounded* signal.
5. **Measure.** On 10 prompts, compare reflection-on vs reflection-off using a simple rubric scorer. Where did reflection help? Where did it waste tokens or hurt?

<details>
<summary>💡 Solution sketch (exercise 1)</summary>

```python
gen = ChatPromptTemplate.from_messages([
    ("system", "Write precise technical explanations."),
    ("human", "{task}\nAddress this feedback:\n{critique}"),
]) | model | StrOutputParser()

crit = ChatPromptTemplate.from_messages([
    ("system", "Demanding editor. Check accuracy, completeness, clarity, concision. "
               "List concrete fixes, or reply EXACTLY 'APPROVED'."),
    ("human", "Task: {task}\nDraft:\n{draft}"),
]) | model | StrOutputParser()

task = "Write a 150-word explanation of HNSW indexing."
draft = gen.invoke({"task": task, "critique": "(none)"})
for r in range(3):
    notes = crit.invoke({"task": task, "draft": draft})
    print(f"--- round {r} ---\n{notes}\n")
    if notes.strip() == "APPROVED":
        break
    draft = gen.invoke({"task": task, "critique": notes})
print("FINAL:\n", draft)
```
The point of exercise 2: the rubric-driven critic finds real, fixable problems; the "do it well" critic mostly restates the task. *The critic is where reflection lives or dies.*
</details>

## 🎯 Key Takeaways
- **Reflection = generate → critique → revise**, exploiting that *recognizing* flaws is easier than *avoiding* them.
- The **critic is the lever**: give it a **rubric** and an **opposing goal** (find flaws), ideally a different prompt/model from the generator. A vague critic yields vague revisions.
- **Reflexion** adds memory: write a lesson from each failure and carry it into the next attempt — in-context learning, best with a real outcome signal.
- **Always bound the loop** (1–3 rounds) with an explicit stop token; most gain is in round one, and over-reflection can *degrade* good answers.
- **The decisive question is the source of feedback.** Grounded critique (rubric/test/real error) helps; ungrounded "try again" self-critique is unreliable. When you have a hard signal, you're really doing [self-correction](./04-self-correction.md). **Measure** reflection's value with evals.

## 🔗 Related Topics
- ← [01 · Multi-Step Reasoning](./01-multi-step-reasoning.md) — `reflect` is a "check" node in the generic loop.
- ← [02 · Planning](./02-planning.md) — critique a *plan* before executing it.
- → [04 · Self-Correction](./04-self-correction.md) — **reflection with a grounded signal** — the reliable version.
- → [07 · Reflection Loops](../07-langgraph-advanced/07-reflection-loops.md) — **the deep, durable LangGraph treatment.**
- → [04 · Retrieval Memory](../04-memory-and-context/05-retrieval-memory.md) — persist Reflexion lessons across sessions.
- → [10 · Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md) — measure whether reflection actually helps; LLM-as-judge is a critic.
- 📒 [Prompting cheatsheet](../cheatsheets/prompting-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: What is the reflection pattern?** *Generate a draft, critique it (ideally with a separate, rubric-driven critic), and revise based on the critique — looping until the critic approves or a round budget is hit. It exploits that recognizing flaws is easier than avoiding them.*
- **Q: Why use a separate critic prompt/model?** *To get a fresh, adversarial perspective and avoid sharing the generator's blind spots. The critic optimizes for "find flaws" with explicit criteria, which surfaces issues a single "do it well" prompt misses.*
- **Q: What is Reflexion?** *Reflection plus episodic memory: after a failed attempt the agent writes a self-reflection (what went wrong, what to change) and carries it into the next attempt as in-context guidance — learning across attempts without weight updates. Works best with a real outcome signal.*
- **Q: When does reflection NOT help?** *When the critique is ungrounded — the same model second-guessing itself with no criteria or external signal. It can waste tokens and even turn a correct answer wrong. Pure self-correction on reasoning tasks is unreliable; you need a rubric or an external check.*
- **Q: How do you keep a reflection loop from running forever?** *Two exits: an explicit approval signal the loop detects, and a hard round/budget cap as a circuit breaker.*
- Sources: *Reflexion* (Shinn et al., 2023); *Self-Refine* (Madaan et al., 2023); and the cautionary *Large Language Models Cannot Self-Correct Reasoning Yet* (Huang et al., 2023). Docs: [LangGraph reflection](https://langchain-ai.github.io/langgraph/).
