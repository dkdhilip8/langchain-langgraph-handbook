# Multi-Agent Fundamentals

> **Level:** 🟡 Intermediate
> **Section:** 08-multi-agent-systems · **Prerequisites:** [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md), [06 · State Graphs](../06-langgraph-fundamentals/01-state-graphs.md), [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md)
> **You'll be able to:** explain *why* and *when* to split one agent into many, name the trade-offs honestly, recognize the four core topologies, and choose how agents should communicate.

## 📌 What You'll Learn
- The four real reasons to go multi-agent: **context overload, tool sprawl, specialization, separation of concerns**.
- The trade-offs you're buying: **latency, cost, coordination complexity, error propagation**.
- The four core **topologies**: network/peer, supervisor, hierarchical, swarm.
- The three **communication mechanisms**: shared state, message passing, handoffs.
- A concrete **decision framework** for single vs multi-agent — and which topology when.

---

## 🧠 Intuition First (Why This Exists)

Imagine hiring one brilliant generalist and asking them to be your lawyer, your accountant, your travel agent, *and* your copywriter — simultaneously, in one conversation, with one shared notebook. They'd be *fine* until the day the tasks collide: they'd file your taxes in the wrong jurisdiction, book a flight using a citation from a contract, and write marketing copy in legalese. Not because they're dumb — because **one mind juggling four roles, forty tools, and one ever-growing notebook degrades.**

That is *exactly* how a single LLM agent fails when you overload it. The model is the generalist; the system prompt is its (overstuffed) job description; the tools are its forty buttons; the context window is its one shared notebook. As you pile on, three things break, all at once:

- **It picks the wrong tool.** With 40 tools, the descriptions blur and the model misfires.
- **It loses the thread.** A 3,000-token system prompt with five personas means instruction #2 gets forgotten by the time it acts on instruction #47.
- **It blends roles.** "Be rigorous like a lawyer AND playful like a copywriter" averages into mush.

**Multi-agent systems** are organizational design for LLMs. Instead of one overloaded generalist, you hire a *team*: a researcher who only researches, a writer who only writes, a coordinator who delegates. Each gets a **focused prompt**, a **small toolset**, and — crucially — its **own clean context window**. The same move you make when you split a god-class into modules, or a monolith into services.

> 🧠 **The analogy that matters:** a multi-agent system is a *company org chart*, not a single super-employee. And like a real org, more headcount is not automatically better — every hire adds coordination overhead, meetings (LLM calls), and the chance that a message gets garbled between desks. The art is the **smallest team that gets the job done.**

The hard-won lesson the rest of this section drills in: **most problems don't need a multi-agent system.** One good agent, well-prompted, with the right tools, is the correct answer far more often than newcomers expect. Multi-agent is what you reach for when a single agent *demonstrably degrades* for a reason you can name.

---

## 🏗️ Mental Model — One Overloaded Agent vs a Team

```mermaid
flowchart LR
    subgraph Single["❌ One overloaded agent"]
        direction TB
        U1["👤 User"] --> G["🤖 Generalist<br/>40 tools · 5 personas ·<br/>one giant context window"]
        G -.- T1["🔧×40"]
        G --> U1
    end

    subgraph Multi["✅ A team of specialists"]
        direction TB
        U2["👤 User"] --> CO["🧭 Coordinator"]
        CO --> R["🔬 Researcher<br/>3 tools · clean context"]
        CO --> W["✍️ Writer<br/>2 tools · clean context"]
        CO --> RV["🔎 Reviewer<br/>1 tool · clean context"]
        R --> CO
        W --> CO
        RV --> CO
        CO --> U2
    end

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    class G bad
    class CO,R,W,RV good
```
*Notice what changed: on the left, **one** context window holds everything (the noise problem) and **one** prompt encodes every role (the blending problem). On the right, each specialist sees only what it needs. The coordinator's context stays clean because researchers do their messy work in *their own* windows and return only a summary.*

The single most underrated benefit is that **last point: context isolation.** When a researcher reads ten web pages, that's 20,000 tokens of noise. In a single agent, all of it pollutes the one context window the model reasons over for *every* subsequent step. In a multi-agent system, the researcher burns those tokens in its *own* window and hands back a 200-token summary. The coordinator never sees the mess. ([Context engineering](../04-memory-and-context/06-context-engineering.md) is the deep dive.)

---

## ⚙️ How It Works — The Four Reasons to Split

Splitting into multiple agents is justified by one (or more) of these four forces. If none of them apply, **don't split.**

```mermaid
flowchart TD
    Mono["🤖 One agent doing too much"] --> R1["1 · Context overload<br/>window full of noise →<br/>worse reasoning, higher cost"]
    Mono --> R2["2 · Tool sprawl<br/>too many tools →<br/>wrong-tool selection"]
    Mono --> R3["3 · Specialization<br/>distinct skills/personas →<br/>blend & dilute each other"]
    Mono --> R4["4 · Separation of concerns<br/>one giant prompt →<br/>untestable, unmaintainable"]

    R1 --> Fix["Split into focused agents<br/>(clean window · few tools ·<br/>one role · independently testable)"]
    R2 --> Fix
    R3 --> Fix
    R4 --> Fix

    classDef mono fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef reason fill:#fef3c7,stroke:#b45309,color:#000
    classDef fix fill:#dcfce7,stroke:#15803d,color:#000
    class Mono mono
    class R1,R2,R3,R4 reason
    class Fix fix
```
*Notice each reason maps to a concrete failure you can observe in traces: a bloated context, a wrong-tool call, a role-blended answer, an unmaintainable mega-prompt. If you can't point at the failure, you don't yet have a reason to split.*

**1. Context overload.** LLM quality degrades as the context window fills with irrelevant tokens ("lost in the middle," and just plain dilution). A long-running agent accumulates tool outputs, retries, and dead ends. Splitting lets each agent work in a fresh, relevant window.

**2. Tool sprawl.** Empirically, tool-selection accuracy drops as you add tools, especially when descriptions overlap (`search_web` vs `search_docs` vs `search_internal`). Give each agent the 3–6 tools for *its* job and selection sharpens. (See [Tools](../03-tools-and-agents/02-tools.md) on why descriptions are the API the model sees.)

**3. Specialization.** Different jobs want different *settings*: a coder wants `temperature=0` and a precise, terse prompt; a brainstormer wants warmth and creativity; a reviewer wants an adversarial, skeptical persona. You cannot encode contradictory dispositions in one prompt without averaging them away. Separate agents can even use *different models* (a cheap model for routing, a strong model for synthesis).

**4. Separation of concerns.** A 3,000-line function is a maintenance nightmare for the same reason a 3,000-token multi-role prompt is: you can't test, version, or reason about one responsibility in isolation. Splitting agents lets you unit-test the researcher independently of the writer.

### The Trade-Offs (the part newcomers skip)

Every one of those benefits is bought with a cost. Be honest about the bill:

```mermaid
flowchart LR
    subgraph Gains["✅ What you gain"]
        G1["Clean context"]
        G2["Sharp tool use"]
        G3["Specialized behavior"]
        G4["Maintainability"]
    end
    subgraph Costs["⚠️ What you pay"]
        C1["⏱️ Latency<br/>more sequential LLM calls"]
        C2["💸 Cost<br/>each hop = tokens + a call"]
        C3["🔀 Coordination complexity<br/>routing, state, protocols"]
        C4["💥 Error propagation<br/>one bad handoff poisons the rest"]
    end
    Gains -.you trade against.-> Costs

    classDef g fill:#dcfce7,stroke:#15803d,color:#000
    classDef c fill:#fee2e2,stroke:#b91c1c,color:#000
    class G1,G2,G3,G4 g
    class C1,C2,C3,C4 c
```
*Notice the symmetry: there's no free lunch. A 4-agent pipeline can easily be **4× the latency and cost** of one agent for a task one agent could have done. The benefits must outweigh that, or you've over-engineered.*

| Cost | What it looks like | Mitigation |
|---|---|---|
| **Latency** | Each delegation is another round-trip to the model; a supervisor → worker → supervisor loop is ≥3 calls | Run independent workers **in parallel** (see [05 · Coordination](./05-multi-agent-coordination.md)); use a fast model for routing |
| **Cost** | More calls, and history re-sent on each hop, multiplies tokens | Pass **summaries not full history** to the coordinator; use cheap models for routing/classification |
| **Coordination complexity** | You now own routing logic, shared-state schema, handoff protocols, termination conditions | Prefer the **simplest topology** (supervisor or router); lean on prebuilts (`langgraph-supervisor`) |
| **Error propagation** | A researcher hallucinates → the writer cites the hallucination → the report is wrong, *confidently* | **Validate at boundaries**, add a reviewer/grader, design for [partial failure](./05-multi-agent-coordination.md) |

> 🐛 **The cascading-error trap.** In a pipeline, errors don't just occur — they *compound*. If each of 4 agents is 90% reliable, the end-to-end success rate is 0.9⁴ ≈ **66%**. Multi-agent systems make reliability *engineering* (validation, grading, retries) non-optional. This is why [observability](../10-observability-and-evaluation/README.md) and [reflection loops](../07-langgraph-advanced/07-reflection-loops.md) show up so often here.

---

## 🧩 The Four Core Topologies

A *topology* is the shape of who-talks-to-whom. Four shapes cover almost everything.

```mermaid
flowchart TB
    subgraph N["① Network / Peer"]
        direction LR
        na["A"] <--> nb["B"]
        nb <--> nc["C"]
        na <--> nc
    end
    subgraph S["② Supervisor"]
        direction TB
        ss["🧭 Sup"] --> sa["A"]
        ss --> sb["B"]
        sa --> ss
        sb --> ss
    end
    subgraph H["③ Hierarchical"]
        direction TB
        ht["🧭 Top"] --> hs1["🧭 Sub-Sup 1"]
        ht --> hs2["🧭 Sub-Sup 2"]
        hs1 --> ha["A"]
        hs2 --> hb["B"]
    end
    subgraph W["④ Swarm"]
        direction LR
        wa["A"] -->|handoff| wb["B"]
        wb -->|handoff| wc["C"]
        wc -->|handoff| wa
    end

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef ag fill:#dcfce7,stroke:#15803d,color:#000
    class ss,ht,hs1,hs2 sup
    class na,nb,nc,sa,sb,ha,hb,wa,wb,wc ag
```
*Notice the trend from left to right: **control** moves from fully distributed (network), to fully centralized (supervisor), to centralized-in-layers (hierarchical), back to distributed-but-stateful (swarm). Centralized = easier to debug; distributed = more flexible. You almost always want to start centralized.*

| Topology | Who decides next? | Best for | Watch out for | Lesson |
|---|---|---|---|---|
| **Network / Peer** | Any agent can call any other | Truly emergent, open-ended collaboration | Hard to debug, can loop forever, no single point of observability | (covered conceptually here) |
| **Supervisor** | A central router LLM | Most things — clear task decomposition with a coordinator | Supervisor becomes a bottleneck; one router for too many workers loses track | [02](./02-supervisor-patterns.md) |
| **Hierarchical** | Nested supervisors | Large systems (>~6–8 workers); teams-of-teams | More layers = more latency; deeper to debug | [02](./02-supervisor-patterns.md) |
| **Swarm** | The active agent hands off directly | User-facing flows where specialists own the conversation (sales↔support) | Must track "active agent"; agents can ping-pong | [03](./03-swarm-architectures.md) |

> ✅ **Start with supervisor.** It's the most observable (every decision flows through one node you can log), the easiest to reason about, and it generalizes to hierarchical when you outgrow it. Reach for network/swarm only when the problem genuinely demands decentralization.

---

## 🔌 How Agents Communicate — Three Mechanisms

Topology is *who* talks to whom; this is *how*. There are three mechanisms, and real systems mix them.

```mermaid
flowchart TB
    subgraph SH["① Shared State (a blackboard)"]
        direction LR
        a1["Agent A"] -->|writes findings| BB[("📋 Shared State")]
        BB -->|reads findings| a2["Agent B"]
    end
    subgraph MP["② Message Passing"]
        direction LR
        b1["Agent A"] -->|"sends a message<br/>(append to list)"| b2["Agent B"]
    end
    subgraph HO["③ Handoff (transfer control)"]
        direction LR
        c1["Agent A"] -->|"Command(goto=B,<br/>update=...)"| c2["Agent B<br/>(now in control)"]
    end

    classDef bb fill:#e0e7ff,stroke:#4338ca,color:#000
    classDef ag fill:#dcfce7,stroke:#15803d,color:#000
    class BB bb
    class a1,a2,b1,b2,c1,c2 ag
```
*Notice the difference between #2 and #3: message passing **shares information** but A keeps control; a handoff **transfers control** — A stops and B takes over the conversation. Confusing these is the #1 multi-agent design bug.*

**① Shared state (the blackboard).** All agents read/write a common state object — `findings`, `plan`, `draft`. This is LangGraph's native model: the graph's `State` *is* the shared blackboard, and reducers merge concurrent writes. Great for accumulating results from parallel workers.

```python
from typing import Annotated, TypedDict
from operator import add
from langgraph.graph.message import add_messages

class TeamState(TypedDict):
    messages: Annotated[list, add_messages]   # conversation, appended
    findings: Annotated[list[str], add]       # each worker appends its finding
    plan: list[str]                           # written by the planner, read by all
    draft: str                                # written by the writer
```

**② Message passing.** Agents communicate by appending messages to a shared list (the `messages` channel with the [`add_messages` reducer](../06-langgraph-fundamentals/05-state-management-and-reducers.md)). The *full transcript* becomes the shared context. Simple, but watch the token bill — passing the entire history to every agent is the classic [context-bleed](./05-multi-agent-coordination.md) cost.

**③ Handoffs.** One agent *transfers control* to another. The active agent stops; the target agent takes over. In LangGraph this is a `Command` that both routes (`goto`) and updates state (`update`) in one move — the backbone of both supervisors (`goto=worker`) and swarms (`goto=peer`).

```python
from langgraph.types import Command

def supervisor(state) -> Command:
    decision = route(state)                  # decide who works next (LLM/structured output)
    # ONE object both navigates the graph AND writes state:
    return Command(goto=decision.next_agent, update={"task": decision.task})
```

> 🧠 **Handoffs are the keystone.** They unify "decide what's next" (`goto`) and "pass the baton" (`update`) into a single primitive. The next two lessons are really just two *disciplines* of using `Command`: a **supervisor** says `goto=<worker>` and workers say `goto=<supervisor>`; a **swarm** has peers say `goto=<other peer>`. Master `Command` here and 02–03 are variations on a theme. (Full mechanics in [07 · Workflow Orchestration](../07-langgraph-advanced/04-workflow-orchestration.md).)

---

## 💻 Code Example — A Minimal Two-Agent System

Let's make it concrete with the smallest possible multi-agent system: a **planner** that breaks a task into steps writes them to shared state, and an **executor** that carries them out. One graph, two nodes, a shared blackboard. (This is the embryo of the supervisor pattern in [02](./02-supervisor-patterns.md).)

```python
from typing import Annotated, TypedDict
from operator import add
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# --- Shared state: the blackboard both agents read/write ---
class State(TypedDict):
    task: str
    plan: list[str]                      # planner writes; executor reads
    results: Annotated[list[str], add]   # executor appends one result per step

# --- Agent 1: the planner (specialist: decomposition only) ---
def planner(state: State) -> dict:
    prompt = f"Break this task into 2-4 short, ordered steps:\n{state['task']}"
    text = model.invoke([HumanMessage(prompt)]).content
    steps = [s.strip("-• ").strip() for s in text.splitlines() if s.strip()]
    return {"plan": steps}               # writes ONLY the plan — clean separation

# --- Agent 2: the executor (specialist: execution only) ---
def executor(state: State) -> dict:
    out = []
    for step in state["plan"]:
        # In a real system this agent would have tools; here it just "does" the step.
        out.append(model.invoke([HumanMessage(f"Do this step concisely: {step}")]).content)
    return {"results": out}              # appends results via the `add` reducer

builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("executor", executor)
builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")   # planner → executor (a fixed handoff)
builder.add_edge("executor", END)
graph = builder.compile()

final = graph.invoke({"task": "Write a haiku about multi-agent systems and explain it."})
print("PLAN:", final["plan"])
print("RESULTS:", final["results"])
```

Two specialists, each with one job, communicating through shared state (`plan`, `results`). The planner never executes; the executor never plans. That separation is the whole point — and it's the seed that grows into supervisors, swarms, and routers.

> 🐛 **This example uses a *fixed* edge (`planner → executor`).** That makes it a *workflow*, not yet a true multi-agent *system* — there's no LLM deciding the flow. The leap to a real supervisor is replacing that fixed edge with a node that **decides** who goes next (via `Command(goto=...)`). Hold that thought for [02](./02-supervisor-patterns.md).

---

## 🌍 Real-World Connection

Anthropic's own engineering write-ups on their multi-agent research system land on exactly this framing: a **lead agent** that plans and spawns **parallel subagents**, each researching in an isolated context, returning summaries. They explicitly call out the costs you read above — multi-agent systems "burn through tokens fast" (often *much* more than single-agent chat) — and conclude they're worth it *only* for high-value tasks where parallelism and context isolation pay off. The same shape appears in coding assistants (a planner + an editor + a test-runner) and enterprise copilots (a router fronting domain specialists). Across all of them, the recurring wisdom is the throughline of this section: **don't reach for multi-agent until a single agent demonstrably breaks, then choose the simplest topology that fixes it.**

---

## ✅ Best Practices
- **Default to one agent.** Earn the right to split by observing a *named* failure (overload, sprawl, blending, unmaintainability).
- **Isolate context.** The biggest practical win is each agent working in a clean window and returning a *summary*, not raw work product.
- **Start centralized (supervisor).** It's the most debuggable; generalize to hierarchical later.
- **Use the right communication mechanism.** Shared state for accumulation, message passing for shared transcript, handoffs for transferring control. Don't conflate them.
- **Budget for cost & latency up front.** Estimate calls × tokens before building; parallelize independent work.
- **Engineer for reliability.** Validate at boundaries; add grading/reflection; assume agents will occasionally err and compound.

## ❌ Anti-Patterns
- ❌ **"Multi-agent because it sounds advanced."** A well-prompted single agent beats a sloppy team almost every time.
- ❌ **Splitting to add *steps*.** Needing more steps is a [loop](../07-langgraph-advanced/05-retry-loops.md)/[workflow](../07-langgraph-advanced/04-workflow-orchestration.md) problem, not a headcount problem.
- ❌ **Passing the full transcript to every agent.** It's expensive and re-introduces the context overload you split to avoid.
- ❌ **Network topology by default.** Everyone-talks-to-everyone is the hardest to debug; you rarely need it.
- ❌ **No termination strategy.** Multi-agent loops without a stop condition or step cap will run (and bill) forever.
- ❌ **Ignoring error propagation.** Shipping a pipeline with no validation and acting surprised when one bad hop ruins the output.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Multi-agent system is *slower & pricier* with no quality gain | Over-engineered; a single agent sufficed | Collapse back to one agent, or parallelize the workers |
| Final output is confidently wrong | An upstream agent erred and downstream trusted it | Validate at handoff boundaries; add a [reviewer/grader](../07-langgraph-advanced/06-evaluation-loops.md) |
| Token usage explodes | Full history re-sent to every agent | Pass summaries; use `Command(update=...)` to send only what's needed ([05](./05-multi-agent-coordination.md)) |
| Agents loop forever / never finish | No termination condition | Add a step counter in state + a recursion/iteration cap |
| One agent "takes over" and ignores its role | Roles blended, or it has tools outside its concern | Tighten each prompt; give each agent only its tools |
| Can't tell which agent did what | No per-agent observability | Add [tracing](../10-observability-and-evaluation/03-tracing.md); name nodes; log decisions |

---

## 🛠️ Exercise / Mini-Challenge

1. **Name the failure.** Take any over-broad agent you've built (or imagine one with 30 tools). Write down *which* of the four reasons (overload / sprawl / specialization / SoC) justifies splitting it — and if none do, say so.
2. **Estimate the bill.** For a hypothetical 4-agent pipeline where each agent makes ~2 model calls, estimate total calls and rough token cost vs a single agent doing the same task. Is the split worth it?
3. **Extend the two-agent system.** Add a third agent — a `reviewer` — that reads `results` and returns a `verdict: str`. Wire it as `executor → reviewer → END`. (Hint: add `verdict` to the state and one more node + edge.)
4. **Spot the mechanism.** For each of these, decide whether it's *shared state*, *message passing*, or a *handoff*: (a) a worker appends its finding to a `findings` list; (b) a supervisor calls `Command(goto="writer")`; (c) all agents read the running `messages` transcript.

<details>
<summary>💡 Solution sketch (3 & 4)</summary>

```python
# (3) Add a reviewer node
class State(TypedDict):
    task: str
    plan: list[str]
    results: Annotated[list[str], add]
    verdict: str                                   # NEW

def reviewer(state: State) -> dict:
    joined = "\n".join(state["results"])
    v = model.invoke([HumanMessage(f"Briefly critique these results:\n{joined}")]).content
    return {"verdict": v}

builder.add_node("reviewer", reviewer)
builder.add_edge("executor", "reviewer")           # was executor -> END
builder.add_edge("reviewer", END)
```

**(4)** (a) shared state — appending to a state channel via a reducer; (b) handoff — `Command(goto=...)` transfers control; (c) message passing — communicating via the shared `messages` transcript.
</details>

---

## 🎯 Key Takeaways
- **Multi-agent = org design for LLMs.** Split a generalist into specialists when one agent *demonstrably degrades* — for **context overload, tool sprawl, specialization, or separation of concerns**.
- **It's never free.** You pay in **latency, cost, coordination complexity, and error propagation** (errors *compound* across a pipeline). The benefits must clear that bar.
- **Four topologies:** network (peer), **supervisor** (centralized, the default), hierarchical (teams-of-teams), swarm (decentralized handoffs). Start centralized.
- **Three communication mechanisms:** shared state (blackboard), message passing (shared transcript), **handoffs** (`Command(goto, update)` — transfer control). Don't conflate "share info" with "transfer control."
- **The decision discipline:** does one agent already work? If not, *why* is it failing? The reason picks the topology.

## 🔗 Related Topics
- → [02 · Supervisor Patterns](./02-supervisor-patterns.md) — the centralized default, in depth.
- → [03 · Swarm Architectures](./03-swarm-architectures.md) — decentralized handoffs.
- → [04 · Routing Agents](./04-routing-agents.md) — the lightest-weight pattern (one hop).
- → [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md) — shared state, protocols, parallelism, failure.
- ← [03 · ReAct Agents](../03-tools-and-agents/06-react-agents.md) — each worker is one of these.
- ← [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — the shared blackboard's machinery.
- ← [04 · Context Engineering](../04-memory-and-context/06-context-engineering.md) — *why* context isolation helps.

## 📚 Interview Notes / Further Reading
- **Q: When should you use multiple agents instead of one?** *When a single agent demonstrably degrades for a nameable reason — context overload, tool sprawl, conflicting specializations, or unmaintainable separation of concerns. Not by default; one well-prompted agent is usually right.*
- **Q: What are the costs of going multi-agent?** *More latency (extra sequential LLM calls), higher cost (more calls, history re-sent), coordination complexity (routing/state/protocols), and error propagation — errors compound across a pipeline, so 90%-reliable agents chained 4-deep give ~66% end-to-end.*
- **Q: Name the core topologies.** *Network/peer (any-to-any, hardest to debug), supervisor (central router — the default), hierarchical (nested supervisors for scale), swarm (decentralized direct handoffs with an active-agent tracker).*
- **Q: How do agents communicate in LangGraph?** *Shared state (the graph's `State`, merged by reducers), message passing (the `messages` channel with `add_messages`), and handoffs (`Command(goto=..., update=...)` which routes and updates state in one move).*
- **Q: What's the difference between message passing and a handoff?** *Message passing shares information while the sender keeps control; a handoff transfers control — the sender stops and the target takes over.*
- **Q: Biggest practical benefit of multi-agent?** *Context isolation — each agent reasons over a clean, relevant window and returns a summary, instead of one window accumulating all the noise.*
- Further reading: [LangGraph multi-agent concepts](https://langchain-ai.github.io/langgraph/concepts/multi_agent/); LangChain docs on [multi-agent patterns](https://docs.langchain.com/oss/python/langchain/multi-agent/index); Anthropic's engineering posts on multi-agent research systems.
