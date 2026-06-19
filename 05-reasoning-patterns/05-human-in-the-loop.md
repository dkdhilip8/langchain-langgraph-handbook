# Human-in-the-Loop

> **Level:** 🟡 Intermediate
> **Section:** 05-reasoning-patterns · **Prerequisites:** [05 · Self-Correction](./04-self-correction.md), [05 · Planning](./02-planning.md), [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md)
> **You'll be able to:** identify where a human belongs in an agent flow, choose between approval / edit / disambiguation / feedback patterns, and know exactly which LangGraph mechanism implements them.

## 📌 What You'll Learn
- **Why** humans belong in agent loops — autonomy is a spectrum, not a goal in itself.
- The five core HITL patterns: **approval gates**, **edit/review**, **tool-call confirmation**, **disambiguation**, and **feedback** collection.
- **Where** to place a human checkpoint in a flow (and where *not* to — over-gating kills usefulness).
- The mental model behind LangGraph's mechanism — **pause the graph, persist state, wait, resume** — and a pointer to the concrete `interrupt()`/approval implementation.
- The approve / edit / reject state machine you'll wire in [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md).

## 🧠 Intuition First (Why This Exists)

The previous four files made the agent *more autonomous* — it reasons, plans, reflects, and self-corrects with less and less hand-holding. This file makes the opposite, equally important move: **deciding where the agent should stop and ask a human.** Full autonomy is not the goal; *appropriate* autonomy is.

Why insert a human at all? Because some actions are **irreversible, high-stakes, ambiguous, or beyond the agent's competence** — and for those, "the model was 90% confident" is not good enough.

- **Irreversible / costly:** sending an email, deleting records, executing a trade, deploying code, charging a card. Wrong once = real damage.
- **Ambiguous:** the request genuinely has multiple readings ("cancel my subscription" — which one?). Guessing is worse than asking.
- **Beyond competence / low confidence:** the agent is unsure, the [self-correction loop](./04-self-correction.md) exhausted its retries, or the situation is outside its training. Escalate rather than fabricate.
- **Compliance / accountability:** regulated domains (finance, healthcare, legal) require a human to sign off — a person is *accountable* for the decision.

> 🧠 **The analogy.** A HITL agent is a **capable junior employee who knows when to ask the boss.** They handle the routine work autonomously, but before they wire $50,000, email the CEO, or interpret an ambiguous instruction, they check first. An agent with *no* human gates is the junior who never asks — fast until the day they confidently do something catastrophic. The skill isn't "ask about everything" (annoying, useless) or "ask about nothing" (dangerous) — it's **knowing exactly which decisions warrant a human.**

```mermaid
flowchart LR
    A["🤖 Fully autonomous<br/>(no human)"] --- B["🔔 Notify<br/>(act, then inform)"]
    B --- C["✋ Approve<br/>(pause, human OKs, then act)"]
    C --- D["✍️ Edit<br/>(human modifies, then act)"]
    D --- E["🧑 Human decides<br/>(agent advises only)"]

    classDef auto fill:#dcfce7,stroke:#15803d,color:#000
    classDef gate fill:#fef3c7,stroke:#b45309,color:#000
    classDef human fill:#ede9fe,stroke:#6d28d9,color:#000
    class A auto
    class B,C,D gate
    class E human
```
*Notice autonomy is a **dial**, not a switch. The right setting depends on the action's risk and reversibility: low-stakes reads sit at the left (no human), destructive writes sit at the right (human approves or decides). A mature product sets this dial **per action type**, not globally.*

## 🏗️ Mental Model — Where Humans Plug Into an Agent Flow

```mermaid
flowchart TD
    Start([User request]) --> Clarify{"Ambiguous?"}
    Clarify -->|"yes"| D["🧑 DISAMBIGUATION<br/>ask before proceeding"]
    Clarify -->|"no"| Plan["📋 Agent plans"]
    D --> Plan
    Plan --> Approve{"Plan risky?"}
    Approve -->|"yes"| PA["🧑 PLAN APPROVAL<br/>review/edit the plan"]
    Approve -->|"no"| Act["🔧 Agent acts (tools)"]
    PA --> Act
    Act --> Risky{"About to do something<br/>irreversible?"}
    Risky -->|"yes"| TC["🧑 TOOL-CALL CONFIRMATION<br/>approve / edit / reject the action"]
    Risky -->|"no"| Result["Result"]
    TC --> Result
    Result --> Review{"Needs sign-off?"}
    Review -->|"yes"| ER["🧑 EDIT / REVIEW<br/>human edits final output"]
    Review -->|"no"| Done([Deliver])
    ER --> Done
    Done --> FB["🧑 FEEDBACK<br/>thumbs up/down, corrections → learning"]

    classDef human fill:#ede9fe,stroke:#6d28d9,color:#000
    class D,PA,TC,ER,FB human
```
*Notice the **five distinct insertion points**, each a different pattern: disambiguation (before work), plan approval (before acting on a plan), tool-call confirmation (before a risky action), edit/review (before delivering output), and feedback (after). A real product rarely uses all five — it picks the ones its risk profile demands. Each is a place where the agent **pauses and yields control**.*

The unifying mechanism — and the reason this pattern *needs* [LangGraph](../06-langgraph-fundamentals/) — is simple to state:

> 🧠 **HITL = pause the graph, persist its state, wait for a human (seconds or days), then resume exactly where it left off.** This is impossible with a plain chain (a chain runs to completion in one call). It requires **durable, resumable execution**: a [checkpointer](../07-langgraph-advanced/01-checkpointing.md) saves the agent's state at the pause point, the human responds whenever they get to it, and the graph continues from that checkpoint. That durability is exactly what [LangGraph's `interrupt()` + checkpointing](../07-langgraph-advanced/09-human-approval-flows.md) provides.

## ⚙️ How It Works — the five patterns

### 1. Approval gate (the most common)

Before a consequential action, **pause and ask for a yes/no**. On yes, proceed; on no, abort or route elsewhere. This is the workhorse — used for sends, deletes, deploys, payments.

```mermaid
sequenceDiagram
    participant A as Agent
    participant H as Human
    participant W as World (email/DB/API)
    A->>A: decide action (e.g. "send refund $500")
    A->>H: ⏸️ PAUSE — "Approve sending $500 refund to X?"
    Note over A: graph state checkpointed; nothing sent yet
    H-->>A: ✅ approve (resume)
    A->>W: execute the action
    W-->>A: result
    A->>H: done
    Note over A,H: on ❌ reject, the action is skipped — no side effect
```
*Notice the action happens **only after** approval — the pause is *before* the side effect, so a rejection costs nothing. The graph state is checkpointed at the pause, so the human can take their time.*

### 2. Edit / review (human-in-the-loop, literally)

Instead of a binary yes/no, the human **modifies** the agent's proposed output or action before it proceeds — fix a clause in a contract draft, correct a parameter, tweak generated copy. The human's edit is written back into state and the agent continues with the *human-corrected* value.

### 3. Tool-call confirmation

A focused approval gate specifically on **tool calls** an agent wants to make. The agent proposes `delete_records(table="users", where="...")`; the human sees the exact tool + arguments and approves, edits the arguments, or rejects. This is the safety layer for [tool-using agents](../03-tools-and-agents/04-agents.md) — especially when tools have side effects.

```mermaid
flowchart LR
    LLM["🤖 proposes tool call<br/>delete_records(table='users', ...)"] --> Gate{"side-effecting<br/>tool?"}
    Gate -->|"read-only<br/>(search, get)"| Run["✅ run automatically"]
    Gate -->|"write/destructive<br/>(delete, send, pay)"| Human["🧑 confirm / edit args / reject"]
    Human -->|"approved"| Run
    Human -->|"rejected"| Skip["⏭️ skip + tell the agent"]

    classDef human fill:#ede9fe,stroke:#6d28d9,color:#000
    class Human human
```
*Notice the **gate is keyed on the tool's nature**: read-only tools run freely (gating them would cripple the agent), while write/destructive tools require confirmation. Classify your tools by side-effect risk and gate accordingly — this is the practical heart of safe agents.*

### 4. Disambiguation (clarifying questions)

When the request is genuinely ambiguous, the agent should **ask rather than guess**. "You have two subscriptions — the Pro plan or the Storage add-on?" A guess has a 50% chance of being wrong *and* doing something irreversible; a question is cheap and builds trust. The agent pauses, asks, and resumes with the answer in state.

### 5. Feedback collection (closing the learning loop)

After delivering output, capture **thumbs up/down, ratings, or corrections.** This isn't a gate in the flow — it's the *signal* that improves the system over time: feedback becomes [eval](../10-observability-and-evaluation/04-evaluation-frameworks.md) data, few-shot examples, or [long-term memory](../04-memory-and-context/03-long-term-memory.md) ("the user prefers terse answers"). It's how HITL feeds back into [reflection/Reflexion](./03-reflection.md) at the *product* level.

## 🔄 The Approve / Edit / Reject State Machine

The core interaction in patterns 1–3 is a tiny state machine. Internalize it — it's exactly what you'll implement in [07](../07-langgraph-advanced/09-human-approval-flows.md):

```mermaid
stateDiagram-v2
    [*] --> Proposed: agent proposes action/output
    Proposed --> AwaitingHuman: ⏸️ interrupt (pause + checkpoint)
    AwaitingHuman --> Approved: human says yes
    AwaitingHuman --> Edited: human modifies it
    AwaitingHuman --> Rejected: human says no
    Approved --> Execute: run as-is
    Edited --> Execute: run the EDITED version
    Rejected --> Handle: skip / abort / ask agent to redo
    Execute --> [*]
    Handle --> [*]

    note right of AwaitingHuman
      State is durably checkpointed.
      The wait can be seconds or days.
      Resume picks up exactly here.
    end note
```
*Notice the **three human responses** — approve (run as-is), edit (run the modified version), reject (don't run; handle the no) — and that the `AwaitingHuman` state is **durable**: the agent isn't burning compute while waiting; its state is persisted, and a human reply (via a UI, an API call, a Slack button) resumes it. This three-way choice is richer than a yes/no and is what production approval UIs implement.*

## 💻 Code Example — the conceptual shape (concrete impl is in 07)

The mechanism is LangGraph's `interrupt()`: a node calls it to **pause** the graph and surface a payload to the outside world; the human's response is supplied when the graph is **resumed** with a `Command`. The agent's state is held by a [checkpointer](../07-langgraph-advanced/01-checkpointing.md) across the pause. Here is the *shape* — the full, runnable approval flow (with `Command(resume=...)`, edit, and reject handling) is [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md).

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command   # interrupt = pause; Command = resume payload

class State(TypedDict):
    draft_email: str
    decision: str
    sent: bool

def draft(state: State) -> dict:
    # An LLM would generate this; hard-coded here to keep the focus on the HITL mechanism.
    return {"draft_email": "Subject: Refund\n\nWe've issued your $500 refund."}

def human_approval(state: State) -> dict:
    # ⏸️ PAUSE here. interrupt() surfaces this payload to the caller and SUSPENDS the graph.
    # Nothing below runs until the graph is resumed with a human decision.
    decision = interrupt({
        "action": "send_email",
        "preview": state["draft_email"],
        "question": "Approve, edit, or reject?",
    })
    return {"decision": decision}                 # the resumed value lands here

def route(state: State) -> str:
    return "send" if state["decision"] == "approve" else "abort"

def send(state: State) -> dict:
    # The side effect happens ONLY past the approval gate.
    return {"sent": True}

def abort(state: State) -> dict:
    return {"sent": False}

b = StateGraph(State)
b.add_node("draft", draft)
b.add_node("human_approval", human_approval)
b.add_node("send", send)
b.add_node("abort", abort)
b.add_edge(START, "draft")
b.add_edge("draft", "human_approval")
b.add_conditional_edges("human_approval", route, {"send": "send", "abort": "abort"})
b.add_edge("send", END)
b.add_edge("abort", END)

# A checkpointer is REQUIRED — it persists state across the pause so the graph can resume.
graph = b.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "email-1"}}

# Run until the interrupt: the graph pauses inside human_approval and yields the payload.
result = graph.invoke({"draft_email": "", "decision": "", "sent": False}, config)
print(result["__interrupt__"])     # the payload shown to the human (preview + question)

# ...later, after a human reviews it (could be days later — state is durable)...
final = graph.invoke(Command(resume="approve"), config)   # resume with the decision
print("sent:", final["sent"])      # True — the email is sent only now
```

> 🧩 **The three things that make this work:** (1) `interrupt()` *pauses* the node and returns a payload to your app; (2) a **checkpointer** persists the paused state (keyed by `thread_id`) so the wait can be arbitrarily long; (3) `Command(resume=...)` *resumes* from the checkpoint with the human's input. This is durable, resumable execution — see [checkpointing](../07-langgraph-advanced/01-checkpointing.md), [persistence](../07-langgraph-advanced/02-persistence.md), and the full treatment in [09 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md).

> 🧠 **Why a chain can't do this.** An LCEL chain (`prompt | model | parser`) runs start-to-finish in one call — there's nowhere to *pause and wait for a human* and nothing to *persist* the half-finished state. HITL is one of the clearest reasons a workflow graduates from a [chain to a graph](../00-foundations/03-why-langgraph-exists.md).

## 🌍 Real-World Connection

HITL is what makes agents *deployable* in serious settings. A **customer-support agent** drafts a refund or account change and routes it to a human agent for one-click approval before anything executes — autonomy on the drafting, a gate on the action. A **coding agent / copilot** proposes a diff; the developer reviews, edits, and approves before it's committed (edit + approval). A **financial or healthcare assistant** *must* have a licensed human sign off — compliance makes the gate non-negotiable, and the human is the accountable party. **Data agents** that can run `DELETE`/`UPDATE` surface the exact query for confirmation (tool-call confirmation, pairing with [self-correction's](./04-self-correction.md) read-only retry guidance). And every mature product has a **feedback** mechanism (👍/👎, "regenerate", inline corrections) feeding evals and memory. The pattern across all of them: **let the agent do the work; let the human own the consequential decision.**

## ✅ Best Practices
- **Gate by risk and reversibility**, per action type. Read-only/low-stakes → no gate. Irreversible/costly → approval or edit. Don't gate globally.
- **Show the human exactly what will happen** — the precise tool + arguments, or a full preview of the output. No vague "the agent wants to do something."
- **Offer approve / edit / reject**, not just yes/no. Editing the proposal is often more useful than rejecting and re-prompting.
- **Pause *before* the side effect**, never after. The whole value is that a rejection costs nothing.
- **Use durable persistence** (a checkpointer) so the wait can be long and survives restarts — humans respond on human time.
- **Ask to disambiguate** instead of guessing on genuinely ambiguous requests; a cheap question beats a wrong irreversible action.
- **Capture feedback** and route it into evals / memory — close the learning loop.
- **Make the gate ergonomic.** A one-click approve in the user's existing tool (Slack, the app UI) beats a clunky console; friction makes people rubber-stamp.

## ❌ Anti-Patterns
- ❌ **Gating everything.** Approval prompts on read-only or trivial actions train users to click "approve" blindly — the gate becomes theater and stops catching real risk.
- ❌ **Gating nothing.** A fully autonomous agent with destructive tools and no human checkpoint is a production incident waiting to happen.
- ❌ **Acting first, asking later** on irreversible actions. "I sent the email — was that OK?" defeats the point.
- ❌ **Vague approval requests.** "Approve this action?" without showing the exact tool/args/preview — the human can't make an informed call.
- ❌ **Yes/no only.** Forcing reject-and-retry when a small human edit would fix it wastes everyone's time.
- ❌ **Blocking compute while waiting.** Holding a thread/process open for a human reply instead of checkpointing and releasing it (use durable persistence, not a `sleep`).
- ❌ **Collecting feedback you never use.** 👍/👎 that goes nowhere is wasted signal.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Users rubber-stamp approvals | Over-gating / friction | Gate only consequential actions; make approval one-click; show clear previews |
| Agent did something irreversible without asking | No gate on a destructive tool | Classify tools by side-effect; add a confirmation gate on writes |
| Can't resume after the human replies | No checkpointer / wrong `thread_id` | Compile with a checkpointer; resume on the **same** `thread_id` ([07/01](../07-langgraph-advanced/01-checkpointing.md)) |
| State lost on restart while awaiting human | In-memory checkpointer in prod | Use a durable checkpointer (SQLite/Postgres) for long waits ([07/02](../07-langgraph-advanced/02-persistence.md)) |
| Human approves but can't edit | Only a yes/no gate implemented | Implement approve/edit/reject; write the edited value back to state |
| Agent guesses on ambiguous input | No disambiguation step | Add a clarify gate that interrupts and asks when confidence is low/ambiguous |
| Approval prompt lacks detail | Payload too thin | Surface the exact tool name, arguments, and a full preview in the `interrupt` payload |
| Process hangs / holds resources during wait | Blocking instead of suspending | Use `interrupt()` + checkpointing so the run suspends and the process is freed |

## 🛠️ Exercise / Mini-Challenge

1. **Map the gates.** Take an agent that can `search`, `read_file`, `send_email`, and `delete_record`. Classify each tool by side-effect risk and decide which need a human gate. Justify each choice (reversibility, blast radius).
2. **Approval gate.** Using the chapter's `interrupt()` skeleton, build a graph that drafts an email, pauses for approval, and sends only on `"approve"`. Verify nothing is "sent" before resuming, and that resuming on the same `thread_id` works.
3. **Approve / edit / reject.** Extend it so the human can return `{"action": "edit", "text": "..."}`; on edit, send the *edited* email. Add a `reject` path that aborts and records why.
4. **Disambiguation.** Add a node that detects an ambiguous request (e.g., the user has 2 matching records) and `interrupt`s to ask which one, then proceeds with the answer.
5. **Graduate to the real thing.** Re-read [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md) and port your gate to a durable checkpointer (SQLite/Postgres), confirming the pause survives a process restart.

<details>
<summary>💡 Solution sketch (exercise 3 — approve/edit/reject)</summary>

```python
def human_approval(state):
    decision = interrupt({"preview": state["draft_email"],
                          "question": "approve / edit / reject?"})
    # decision can be a string ("approve"/"reject") or a dict for edits.
    if isinstance(decision, dict) and decision.get("action") == "edit":
        return {"decision": "approve", "draft_email": decision["text"]}  # send the edit
    return {"decision": decision}

def route(state):
    return "send" if state["decision"] == "approve" else "abort"
# Resume with: graph.invoke(Command(resume={"action": "edit", "text": "..."}), config)
```
The lesson: edit folds into the approval path by *writing the human's version back into state*, then sending that. Reject routes to an abort node that records the reason.
</details>

## 🎯 Key Takeaways
- **Autonomy is a dial, not a goal.** Insert humans where actions are **irreversible, high-stakes, ambiguous, or beyond the agent's competence** — and nowhere else.
- Five patterns: **approval gates**, **edit/review**, **tool-call confirmation** (gate write tools, not read tools), **disambiguation** (ask, don't guess), and **feedback** (close the learning loop).
- The core interaction is **approve / edit / reject** — richer than yes/no; editing a proposal often beats rejecting it.
- Mechanically, HITL = **pause the graph, persist state, wait, resume** — implemented by LangGraph's **`interrupt()` + a checkpointer**. A plain chain can't do this; it's a prime reason to use a graph.
- **Gate by risk per action**, show exactly what will happen, pause *before* side effects, and use durable persistence so the wait can be long. The concrete, runnable implementation lives in [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md).

## 🔗 Related Topics
- ← [02 · Planning](./02-planning.md) — approve/edit the *plan* before execution.
- ← [04 · Self-Correction](./04-self-correction.md) — **escalate to a human** when grounded repairs are exhausted or actions are risky.
- ← [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md) — pause the agent loop for tool-call confirmation.
- → [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md) — **the concrete, runnable `interrupt()`/approval implementation.**
- → [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [07 · Persistence](../07-langgraph-advanced/02-persistence.md) — the durability that makes pause/resume work.
- → [10 · Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md) · [04 · Long-Term Memory](../04-memory-and-context/03-long-term-memory.md) — where collected feedback goes.
- → [11 · Security Best Practices](../11-production/05-security-best-practices.md) — HITL as a control on dangerous tool use.
- 📒 [LangGraph cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

## 📚 Interview Notes / Further Reading
- **Q: Why and where do you put a human in an agent loop?** *Where actions are irreversible, high-stakes, ambiguous, or beyond the agent's competence, or where compliance requires sign-off. Autonomy is a spectrum; you gate by an action's risk and reversibility, per action type — not globally.*
- **Q: Name the main HITL patterns.** *Approval gate (yes/no before a consequential action), edit/review (human modifies the proposal), tool-call confirmation (gate side-effecting tool calls), disambiguation (ask instead of guessing), and feedback collection (👍/👎 → evals/memory).*
- **Q: How does LangGraph implement a human pause?** *`interrupt()` suspends the graph at a node and surfaces a payload to the caller; a checkpointer persists the paused state (keyed by `thread_id`); resuming with `Command(resume=value)` continues from the checkpoint with the human's input. The wait can be arbitrarily long and survives restarts with a durable checkpointer.*
- **Q: Why can't a plain LCEL chain do HITL?** *A chain runs start-to-finish in one call with no way to pause, persist the half-finished state, and resume later. HITL needs durable, resumable execution — a graph + checkpointer.*
- **Q: Approve/edit/reject vs yes/no — why three?** *Editing lets a human fix a small problem in the proposal (a wrong parameter, a clause) and proceed, which is often more useful than rejecting and forcing a full retry.*
- **Q: How do you avoid approval fatigue?** *Gate only consequential actions, show clear previews, and make approval one-click in the user's existing tool. Over-gating trains people to rubber-stamp, which defeats the safety purpose.*
- Docs: [LangGraph human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/), [`interrupt`](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/), [persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/).
