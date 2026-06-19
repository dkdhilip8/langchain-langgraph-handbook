# Swarm Architectures

> **Level:** 🟡 Intermediate
> **Section:** 08-multi-agent-systems · **Prerequisites:** [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md), [02 · Supervisor Patterns](./02-supervisor-patterns.md), [07 · Workflow Orchestration](../07-langgraph-advanced/04-workflow-orchestration.md), [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md)
> **You'll be able to:** build a decentralized swarm where agents hand control directly to one another, track the active agent in state so the user stays with the right specialist, use the `langgraph-swarm` prebuilt, and contrast it cleanly with a supervisor.

## 📌 What You'll Learn
- The **swarm / decentralized hand-off** style: peers transfer control directly, no central router.
- Why a swarm must **track the active agent in state** — and how that changes the user experience.
- Building **handoff tools** with `Command(goto=..., update=..., graph=Command.PARENT)`.
- The **`langgraph-swarm`** prebuilt.
- A sharp **contrast with the supervisor** — when each one wins.

---

## 🧠 Intuition First (Why This Exists)

Picture calling a company's support line. You reach **Sales**. Mid-conversation you mention a billing problem, and the sales rep says *"let me transfer you to Billing"* — and now you're talking to Billing **directly**. Billing doesn't report back to Sales after every sentence; *you* are simply with Billing now, and you keep talking to them until *they* decide to transfer you somewhere else. There's no manager on the line orchestrating every handoff. The reps transfer the *call itself* — and you stay wherever you were last transferred.

That's a **swarm**. It's the [supervisor pattern's](./02-supervisor-patterns.md) mirror image. In a supervisor, control is a *boomerang*: it always comes back to the center. In a swarm, control is a *baton*: an agent hands it sideways to a peer, and the peer **keeps** it. The system has to *remember who's holding the baton* — that's the **active agent**, stored in state — so that the *next* user message goes straight to the right specialist instead of starting over.

> 🧠 **The crisp distinction.** Supervisor: workers do a task and *return* results to a coordinator (the user always effectively talks to the coordinator). Swarm: agents *transfer the conversation* to each other, and the user talks to whichever agent currently holds it. Supervisor = task delegation; swarm = conversation handoff.

Why would you want decentralization, given that the supervisor is more observable? Because some flows are **inherently conversational and peer-owned**. A travel assistant where the Flights agent, Hotels agent, and Billing agent each genuinely *converse* with the user about their domain doesn't want a manager re-deciding after every turn — that's an extra LLM call and an awkward seam. The agent that's best positioned simply *takes the wheel* and drives until it decides someone else should.

---

## 🏗️ Mental Model — Passing the Baton

```mermaid
flowchart LR
    U["👤 User"] <-->|"talks to whoever<br/>holds the baton"| ACT(["🎫 active_agent<br/>(in state)"])

    subgraph Swarm["The swarm (peers)"]
        direction LR
        F["✈️ Flights"] -->|"transfer_to_hotels"| H["🏨 Hotels"]
        H -->|"transfer_to_billing"| B["💳 Billing"]
        B -->|"transfer_to_flights"| F
        H -->|"transfer_to_flights"| F
    end

    ACT -.points at.-> F

    classDef ag fill:#dcfce7,stroke:#15803d,color:#000
    classDef state fill:#e0e7ff,stroke:#4338ca,color:#000
    class F,H,B ag
    class ACT state
```
*Notice there is **no hub**. Agents point at each other directly via handoff tools (`transfer_to_*`). The only "center" is a humble piece of state — `active_agent` — that records who currently holds the conversation. When the user sends the next message, the graph routes it to that agent, not to a router.*

The defining data structure is one field:

```python
class SwarmState(TypedDict):
    messages: Annotated[list, add_messages]
    active_agent: str            # ← the baton. Who is the user talking to RIGHT NOW?
```

> 🧠 **`active_agent` is the whole trick.** Without it, every user turn would have to be re-routed from scratch (that's a [router](./04-routing-agents.md) or a supervisor). *With* it, the conversation has *continuity* — you stay with the specialist across turns, exactly like a transferred phone call. Persisting it requires a [checkpointer](../07-langgraph-advanced/01-checkpointing.md), because the active agent must survive between `.invoke` calls.

---

## ⚙️ How It Works — Handoff Tools

In a swarm, an agent transfers control by *calling a tool* whose only job is to issue a [`Command`](../07-langgraph-advanced/04-workflow-orchestration.md) that (a) routes to the target agent and (b) updates `active_agent`. These are **handoff tools** — a term coined by OpenAI's Agents SDK and adopted across the ecosystem.

```mermaid
sequenceDiagram
    actor User
    participant F as ✈️ Flights (active)
    participant State as 🎫 State
    participant H as 🏨 Hotels

    User->>F: "Booked my flight. Now I need a hotel."
    Note over F: recognizes this is Hotels' domain
    F->>F: calls tool transfer_to_hotels()
    F->>State: Command(goto=Hotels, active_agent="Hotels")
    Note over State: baton moves: active_agent = Hotels
    State->>H: control transferred
    H-->>User: "Sure! Which city and dates?"
    User->>H: (next turn goes STRAIGHT to Hotels)
```
*Notice the handoff is **one tool call**: the Flights agent doesn't "ask permission" from a supervisor — it directly emits a `Command` that moves the baton. And the crucial payoff is the last line: the user's *next* message routes directly to Hotels because `active_agent` now says so.*

A handoff tool, written out (this is the current, documented Python pattern):

```python
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool, ToolRuntime
from langgraph.types import Command

@tool
def transfer_to_hotels(runtime: ToolRuntime) -> Command:
    """Transfer the conversation to the hotels agent."""
    # Acknowledge the transfer in the transcript so it's auditable.
    transfer_msg = ToolMessage(
        content="Transferred to the hotels agent.",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="hotels_agent",                 # route to the peer
        update={
            "active_agent": "hotels_agent",   # move the baton
            "messages": [transfer_msg],       # record the handoff
        },
        graph=Command.PARENT,                 # navigate the PARENT graph (agents are nodes there)
    )
```

> 🧠 **Why `graph=Command.PARENT`?** Each agent is typically a [subgraph](../07-langgraph-advanced/04-workflow-orchestration.md) (a `create_react_agent` is its own little graph). The handoff tool fires *inside* that subgraph, but the *target* agent is a sibling node in the **parent** graph. `Command.PARENT` tells LangGraph "navigate the level up," so `goto="hotels_agent"` resolves to the sibling, not something inside the current agent.
>
> 🐛 **Context engineering at the seam.** Handoffs require deciding *what messages the next agent sees*. The official docs flag this explicitly: pass too much and you bloat the next agent's context; pass too little (or a dangling tool call) and you hand it malformed history. A common, safe move is to carry forward the last `AIMessage` plus a `ToolMessage` acknowledging the transfer — see [05 · Coordination](./05-multi-agent-coordination.md).

---

## 💻 Code Example — A Sales ↔ Support Swarm

The canonical swarm: two agents that each talk to the user and transfer to each other when the topic shifts. Each agent is a `create_react_agent` equipped with a handoff tool pointing at the *other* agent.

```python
from typing import Literal
from typing_extensions import TypedDict, Annotated, NotRequired
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool, ToolRuntime
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# --- 1. State with the active-agent tracker (the baton) ---
class SwarmState(TypedDict):
    messages: Annotated[list, add_messages]
    active_agent: NotRequired[str]

# --- 2. Handoff tools (each points at the OTHER agent) ---
@tool
def transfer_to_support(runtime: ToolRuntime) -> Command:
    """Transfer to the support agent for technical issues."""
    return Command(
        goto="support",
        update={"active_agent": "support",
                "messages": [ToolMessage("Transferred to support.", tool_call_id=runtime.tool_call_id)]},
        graph=Command.PARENT,
    )

@tool
def transfer_to_sales(runtime: ToolRuntime) -> Command:
    """Transfer to the sales agent for pricing and purchasing."""
    return Command(
        goto="sales",
        update={"active_agent": "sales",
                "messages": [ToolMessage("Transferred to sales.", tool_call_id=runtime.tool_call_id)]},
        graph=Command.PARENT,
    )

# --- 3. The two specialist agents ---
sales_agent = create_react_agent(
    model, [transfer_to_support],
    prompt=("You are a sales agent. Help with pricing and purchasing. "
            "If the user has a technical/support issue, call transfer_to_support."),
)
support_agent = create_react_agent(
    model, [transfer_to_sales],
    prompt=("You are a support agent. Help with technical issues. "
            "If the user asks about pricing or buying, call transfer_to_sales."),
)

# --- 4. Wrap each agent as a node; after it answers, end the turn ---
def call_sales(state: SwarmState):
    return sales_agent.invoke(state)

def call_support(state: SwarmState):
    return support_agent.invoke(state)

# --- 5. Route the INCOMING turn to whoever holds the baton (default: sales) ---
def route_to_active(state: SwarmState) -> Literal["sales", "support"]:
    return state.get("active_agent") or "sales"

builder = StateGraph(SwarmState)
builder.add_node("sales", call_sales)
builder.add_node("support", call_support)
builder.add_conditional_edges(START, route_to_active, ["sales", "support"])
# Each agent ends its turn after responding; the handoff tool (if called) has
# already moved control to the peer via Command(goto=..., graph=PARENT).
builder.add_edge("sales", END)
builder.add_edge("support", END)

# --- 6. A checkpointer is REQUIRED so active_agent persists across turns ---
graph = builder.compile(checkpointer=MemorySaver())

cfg = {"configurable": {"thread_id": "caller-1"}}
graph.invoke({"messages": [HumanMessage("What does the Pro plan cost?")]}, cfg)        # → sales
# Next turn STAYS with whoever is active; the topic shift triggers a handoff to support:
graph.invoke({"messages": [HumanMessage("Also, my login is broken — can you help?")]}, cfg)
```

The two ingredients that make this a swarm: each agent owns a `transfer_to_*` tool pointing at its peer, and `route_to_active` sends each new user turn to whoever currently holds the baton. No supervisor ever runs.

> 🐛 **No checkpointer ⇒ no swarm.** Without `checkpointer=MemorySaver()` (or a durable one), `active_agent` evaporates between `.invoke` calls and every turn restarts at the default. The swarm's "you stay with the specialist" property *is* persistence. See [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md).

---

## 🔄 The Active-Agent State Machine

A swarm is, formally, a state machine where the *states are agents* and the *transitions are handoffs*. Drawing it makes the dynamics obvious.

```mermaid
stateDiagram-v2
    [*] --> Sales: first turn (default)
    Sales --> Sales: user stays on sales topic
    Sales --> Support: transfer_to_support
    Support --> Support: user stays on support topic
    Support --> Sales: transfer_to_sales
    Sales --> [*]: conversation ends
    Support --> [*]: conversation ends

    note right of Sales
      active_agent = "sales"
      user's next turn → Sales
    end note
    note right of Support
      active_agent = "support"
      user's next turn → Support
    end note
```
*Notice the **self-loops**: while the user stays on-topic, the active agent keeps handling turns with **no handoff and no router call** — that's the efficiency win over a supervisor (no per-turn routing overhead). Handoffs only fire on a genuine topic change.*

> 🐛 **Ping-pong handoffs.** A poorly-prompted pair can bounce the baton back and forth ("this is sales" → "no, support" → "no, sales"…). Mitigate with crisp domain boundaries in each prompt, an explicit "only transfer if the topic clearly belongs to the other agent" rule, and (as a backstop) a handoff counter in state. See the pitfalls table.

---

## 📦 The `langgraph-swarm` Prebuilt

Wiring handoff tools, the `active_agent` tracker, the entry routing, and the checkpointer by hand is instructive but repetitive. The **`langgraph-swarm`** package packages exactly this: you pass your agents and a default, and it builds the handoff tools and the routing for you.

```python
# pip install langgraph-swarm
from langgraph_swarm import create_swarm, create_handoff_tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# Handoff tools generated for you (or hand-written like above):
to_support = create_handoff_tool(agent_name="support", description="Transfer to support for technical issues.")
to_sales   = create_handoff_tool(agent_name="sales",   description="Transfer to sales for pricing/purchasing.")

sales   = create_react_agent(model, [to_support], name="sales",
                             prompt="You are sales. Transfer to support for technical issues.")
support = create_react_agent(model, [to_sales], name="support",
                             prompt="You are support. Transfer to sales for pricing.")

# The prebuilt builds the swarm graph + active_agent tracking + entry routing.
swarm = create_swarm(agents=[sales, support], default_active_agent="sales").compile(
    checkpointer=MemorySaver()   # still required for cross-turn continuity
)
```

> 🧭 **Prebuilt vs hand-built.** Same trade-off as everywhere: the prebuilt ships the standard swarm fast; build it by hand when you need custom handoff payloads (precise context engineering at the seam), extra state, or non-standard entry logic. Note the checkpointer is *still* your responsibility — the prebuilt assumes you want persistence and you must provide a store.

---

## ⚖️ Swarm vs Supervisor — The Decisive Comparison

This is the comparison interviewers (and your own design reviews) care about most.

```mermaid
flowchart LR
    subgraph SUP["🧭 Supervisor"]
        direction TB
        su["Supervisor"] --> wa["Worker A"]
        su --> wb["Worker B"]
        wa --> su
        wb --> su
    end
    subgraph SW["🐝 Swarm"]
        direction TB
        sa["Agent A"] -->|handoff| sb["Agent B"]
        sb -->|handoff| sa
    end

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef ag fill:#dcfce7,stroke:#15803d,color:#000
    class su sup
    class wa,wb,sa,sb ag
```
*Notice the topological difference at a glance: supervisor arrows all return to a hub; swarm arrows go peer-to-peer with no hub. That single structural fact drives every row in the table below.*

| Dimension | 🧭 Supervisor | 🐝 Swarm |
|---|---|---|
| **Control flow** | Centralized — always returns to the hub | Decentralized — peer-to-peer, control *stays* with the target |
| **Who the user talks to** | Effectively the coordinator | Whichever agent currently holds the baton |
| **Decides next step** | The supervisor LLM, every turn | The active agent, only when it chooses to hand off |
| **Per-turn overhead** | A routing LLM call each turn | None while on-topic (self-loop) |
| **State signature** | Plan / findings / `_next` | `active_agent` (the baton) — **persistence required** |
| **Observability** | Excellent — one decision point | Harder — decisions are distributed |
| **Best for** | Task decomposition; aggregating sub-results | Conversational flows where specialists *own* the dialogue |
| **Failure mode** | Supervisor mis-routes / bottlenecks | Ping-pong handoffs; lost baton |

> 🎯 **The decision rule.** Ask: *does the user need to converse directly with specialists across turns?* If **yes** (sales↔support, multi-domain assistant), a swarm feels natural and saves per-turn routing. If you mostly need to **decompose a task and aggregate results**, use a supervisor — it's more observable and the default. When unsure, **start with a supervisor**; you can always introduce direct handoffs later.

---

## 🌍 Real-World Connection

Swarms shine in **multi-domain conversational assistants**. A travel concierge with Flights, Hotels, and Activities agents lets the user fluidly drift between booking a flight and asking about hotels — the right specialist simply takes over, no manager in the loop, and the conversation feels seamless because `active_agent` keeps continuity. Customer-support deflection bots use the same shape (Triage → Billing → Technical), and the pattern was popularized by OpenAI's Swarm/Agents SDK "handoffs" and is mirrored by LangGraph's `langgraph-swarm`. The trade-off teams report matches the table above: swarms feel great to users and cut per-turn routing cost, but distributed decision-making makes them harder to trace — so production swarms lean *heavily* on [observability](../10-observability-and-evaluation/README.md) to reconstruct "who handed off to whom, and why."

---

## ✅ Best Practices
- **Track `active_agent` in state and persist it** with a checkpointer — this is the swarm's defining mechanism, not optional.
- **Give each agent crisp domain boundaries** and an explicit "only hand off when the topic clearly belongs to the other agent" rule to prevent ping-pong.
- **Engineer the handoff payload** — carry forward the minimum useful context (e.g., last `AIMessage` + a transfer `ToolMessage`), not the whole history and not a dangling tool call.
- **Use `graph=Command.PARENT`** in handoff tools when agents are subgraphs, so `goto` resolves to sibling agents.
- **Default sensibly** — set a default active agent (often a triage/generalist) for the first turn.
- **Lean on tracing** — because decisions are distributed, instrument every handoff so you can reconstruct the conversation's path.

## ❌ Anti-Patterns
- ❌ **No checkpointer.** `active_agent` vanishes between turns and the "stay with the specialist" property is gone — it's not a swarm anymore.
- ❌ **Vague, overlapping agent domains.** Guarantees ping-pong handoffs and user frustration.
- ❌ **Dumping full history at every handoff.** Re-introduces the [context overload](./01-multi-agent-fundamentals.md) you went multi-agent to avoid.
- ❌ **Using a swarm for pure task decomposition.** If specialists don't need to *converse* with the user, a [supervisor](./02-supervisor-patterns.md) is simpler and more observable.
- ❌ **No handoff cap or boundaries.** Two agents can transfer indefinitely; add a counter as a backstop.
- ❌ **Forgetting `graph=Command.PARENT`.** Without it, `goto` looks for the target *inside* the current subgraph and fails to route to the sibling agent.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Conversation restarts at the default agent every turn | No checkpointer / new `thread_id` | Compile with a checkpointer; reuse the same `thread_id` |
| Agents endlessly transfer back and forth | Overlapping domains / weak handoff rules | Sharpen domain boundaries; add "transfer only if clearly the other's domain"; add a handoff counter |
| Handoff routes nowhere / errors | Missing `graph=Command.PARENT`, or `goto` name doesn't match a node | Use `Command.PARENT`; ensure `goto` exactly matches the sibling node name |
| Next agent gets confused by history | Bad context at the seam (too much, or a dangling tool call) | Pass scoped context: last AIMessage + transfer ToolMessage ([05](./05-multi-agent-coordination.md)) |
| Hard to debug "why did it hand off?" | Distributed decisions, no logging | Add tracing; log every handoff with reason ([10 · Tracing](../10-observability-and-evaluation/03-tracing.md)) |
| User stuck with the wrong specialist | Agent won't hand off (over-eager to help) | Add explicit triggers to the prompt for when to transfer |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build the pair.** Implement the sales↔support swarm above. Verify continuity: ask a sales question, then a *second* sales question, and confirm the second turn stays with sales (no re-routing) by inspecting `active_agent`.
2. **Trigger a handoff.** Send a support question while sales is active; confirm control transfers and the *next* turn goes straight to support.
3. **Break persistence.** Remove the checkpointer (or change `thread_id` each call) and observe that the conversation resets to the default agent every turn. Restore it.
4. **Add a third agent.** Introduce a `billing` agent with handoff tools to/from both sales and support. Draw the resulting active-agent state diagram.
5. **Prevent ping-pong (design).** Add a `handoff_count: int` to state, increment it in each handoff tool, and have agents refuse to transfer past a threshold (instead asking the user to clarify).

<details>
<summary>💡 Solution sketch (1 — verifying continuity)</summary>

```python
cfg = {"configurable": {"thread_id": "t1"}}
s1 = graph.invoke({"messages": [HumanMessage("What's the Pro plan price?")]}, cfg)
print("active after turn 1:", s1.get("active_agent"))       # → "sales"
s2 = graph.invoke({"messages": [HumanMessage("And the Team plan?")]}, cfg)
print("active after turn 2:", s2.get("active_agent"))       # → still "sales" (no handoff, no router)
```
The point: turn 2 never hits a router or supervisor — it goes straight to the active agent. That's the swarm efficiency win.
</details>

---

## 🎯 Key Takeaways
- A **swarm** is decentralized: agents hand control **directly** to peers via handoff tools; there is **no central router**.
- The defining state is **`active_agent`** — the "baton" recording who holds the conversation — and it **must be persisted** (checkpointer) so the user stays with the right specialist across turns.
- **Handoff tools** issue `Command(goto=<peer>, update={"active_agent": <peer>, ...}, graph=Command.PARENT)` — route + move the baton in one move.
- While the user stays on-topic, the active agent **self-loops with no routing overhead** — the efficiency edge over a supervisor.
- **Swarm vs supervisor:** swarm for conversational, peer-owned dialogue; supervisor (more observable) for task decomposition + aggregation. **When unsure, start supervisor.**
- Use **`langgraph-swarm`** for the standard case; hand-build for custom handoff payloads/state.

## 🔗 Related Topics
- ← [02 · Supervisor Patterns](./02-supervisor-patterns.md) — the centralized mirror image; read both to feel the contrast.
- ← [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md) — handoffs as a communication mechanism.
- → [04 · Routing Agents](./04-routing-agents.md) — a single entry-routing decision (vs the swarm's persistent active agent).
- → [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md) — context engineering at the handoff seam; ping-pong prevention.
- ← [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [07 · Persistence](../07-langgraph-advanced/02-persistence.md) — what makes `active_agent` survive turns.
- ← [07 · Workflow Orchestration](../07-langgraph-advanced/04-workflow-orchestration.md) — `Command` mechanics, subgraphs, `Command.PARENT`.

## 📚 Interview Notes / Further Reading
- **Q: What is a swarm architecture?** *A decentralized multi-agent topology where agents transfer control directly to one another via handoff tools — no central supervisor. The system tracks an `active_agent` in state so the user keeps interacting with whichever agent currently holds the conversation.*
- **Q: How is a swarm different from a supervisor?** *Supervisor = centralized; workers do a task and return results to a hub that re-decides each turn. Swarm = decentralized; agents hand the conversation sideways to peers and the peer keeps control. Supervisor is more observable; swarm avoids per-turn routing and feels more natural for conversational, multi-domain flows.*
- **Q: What is the role of `active_agent`?** *It's the "baton" — the persisted record of who currently owns the conversation. On each new user turn, the graph routes to the active agent. It must be stored via a checkpointer to survive between invocations.*
- **Q: How is a handoff implemented?** *A handoff tool returns `Command(goto=<target>, update={"active_agent": <target>, "messages": [...]}, graph=Command.PARENT)` — routing to the sibling agent in the parent graph and moving the baton in one object.*
- **Q: Why `graph=Command.PARENT`?** *Each agent is usually a subgraph; the target agent is a sibling node in the parent graph, so the handoff must navigate up a level for `goto` to resolve.*
- **Q: What's the main risk in a swarm and how do you mitigate it?** *Ping-pong handoffs (agents bouncing control). Mitigate with crisp domain boundaries, explicit "only transfer if clearly the other's domain" rules, and a handoff-count backstop.*
- Docs: [`langgraph-swarm`](https://github.com/langchain-ai/langgraph-swarm-py), [LangGraph multi-agent (swarm)](https://langchain-ai.github.io/langgraph/concepts/multi_agent/), [LangChain handoffs](https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs), and OpenAI's original [handoffs](https://openai.github.io/openai-agents-python/handoffs/) concept.
