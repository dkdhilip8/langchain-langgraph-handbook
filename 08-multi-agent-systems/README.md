# 08 · Multi-Agent Systems

> **Section goal:** Go from *one* agent that does everything to a **team of specialized agents** that plan, delegate, hand off, and coordinate — and know exactly *when* that complexity pays for itself and when it just hurts.
>
> **Prerequisites:** [03 · Tools & Agents](../03-tools-and-agents/README.md) (especially [ReAct agents](../03-tools-and-agents/06-react-agents.md)), [06 · LangGraph Fundamentals](../06-langgraph-fundamentals/README.md), and ideally [07 · LangGraph Advanced](../07-langgraph-advanced/README.md) (checkpointing, persistence, subgraphs).

---

## 🧠 Why This Section Exists

A single [ReAct agent](../03-tools-and-agents/06-react-agents.md) is wonderful — until you ask it to do *too much*. Bolt 40 tools onto one agent, stuff a 3,000-word system prompt with five different personas, and ask it to research **and** write **and** review **and** book travel, and it degrades in a very specific, predictable way: it picks the wrong tool, forgets earlier instructions, blends roles, and burns tokens re-reading a context window that's mostly noise.

**Multi-agent systems** are the answer to "one agent is doing too much." Instead of one generalist drowning in tools and context, you build a **team of specialists**, each with a focused prompt, a small toolset, and a clean context window — coordinated by a structure you design (a supervisor, a routing step, a swarm of peers, a hierarchy). The same instinct that makes you split a 2,000-line function into modules, or a monolith into services, applies to agents.

But — and this is the throughline of the whole section — **multi-agent is not free.** Every agent is more LLM calls, more latency, more places for errors to hide and propagate. The senior move is not "use many agents"; it's **knowing the smallest structure that solves your problem.** Most of the time that's one good agent. This section teaches you the patterns *and* the judgment to deploy them.

---

## 🗺️ How the Topics Relate

```mermaid
flowchart TD
    F["01 · Fundamentals<br/>why split · trade-offs · topologies ·<br/>shared state vs messages vs handoffs"]

    SUP["02 · Supervisor<br/>a router-LLM delegates to workers<br/>and aggregates results"]
    SW["03 · Swarm<br/>peers hand control directly<br/>to each other; active agent in state"]
    R["04 · Routing<br/>one classification hop →<br/>the right chain/agent/skill"]
    C["05 · Coordination<br/>shared state · handoff protocols ·<br/>parallelism · partial failure · termination"]

    RES["06 · Research Agents<br/>plan → parallel research →<br/>synthesize → cite (design)"]
    COD["07 · Coding Agents<br/>plan → edit → run tests → fix<br/>→ review (design)"]

    F --> SUP
    F --> SW
    F --> R
    SUP --> C
    SW --> C
    R --> C
    C --> RES
    C --> COD
    SUP -.canonical topology for.-> RES
    SUP -.canonical topology for.-> COD

    classDef found fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef topo fill:#dcfce7,stroke:#15803d,color:#000
    classDef coord fill:#fef3c7,stroke:#b45309,color:#000
    classDef build fill:#ede9fe,stroke:#6d28d9,color:#000
    class F found
    class SUP,SW,R topo
    class C coord
    class RES,COD build
```
*Notice the shape: **01** gives you the vocabulary and the decision framework; **02–04** are the three core coordination *topologies* (centralized supervisor, decentralized swarm, single-hop router); **05** is the cross-cutting engineering that every topology needs; **06–07** are two flagship *designs* that put it all together. Read 01 first, then any topology, then 05 before you build anything real.*

---

## 🖼️ Topology Gallery

The whole section is, at heart, a tour of a handful of shapes. Here they are side by side — internalize these four pictures and the rest is detail.

### 1. Network / Peer-to-Peer

```mermaid
flowchart LR
    U["👤 User"] --> A
    A["Agent A"] <--> B["Agent B"]
    B <--> C["Agent C"]
    A <--> C
    C --> U

    classDef agent fill:#dcfce7,stroke:#15803d,color:#000
    class A,B,C agent
```
*Every agent may talk to every other agent. Maximally flexible, hardest to reason about and debug. Rarely the right first choice.*

### 2. Supervisor (Orchestrator–Worker)

```mermaid
flowchart TD
    U["👤 User"] --> S["🧭 Supervisor<br/>(router LLM)"]
    S --> W1["Worker: Research"]
    S --> W2["Worker: Math"]
    S --> W3["Worker: Writing"]
    W1 --> S
    W2 --> S
    W3 --> S
    S --> U

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    class S sup
    class W1,W2,W3 worker
```
*One brain decides who works next; workers always report **back** to the supervisor. Centralized, observable, the default for most multi-agent systems. → [02](./02-supervisor-patterns.md)*

### 3. Hierarchical (Teams of Teams)

```mermaid
flowchart TD
    U["👤 User"] --> TOP["🧭 Top Supervisor"]
    TOP --> S1["Team A Supervisor"]
    TOP --> S2["Team B Supervisor"]
    S1 --> A1["Worker A1"]
    S1 --> A2["Worker A2"]
    S2 --> B1["Worker B1"]
    S2 --> B2["Worker B2"]

    classDef sup fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    class TOP,S1,S2 sup
    class A1,A2,B1,B2 worker
```
*Supervisors all the way down — each sub-supervisor is itself a graph (a subgraph). How you scale past ~6–8 workers without one router losing track. → [02](./02-supervisor-patterns.md) (scaling section)*

### 4. Swarm (Decentralized Handoffs)

```mermaid
flowchart LR
    U["👤 User"] <--> ACT(["active agent"])
    ACT -.is currently.-> A["Flights Agent"]
    A -->|"handoff"| B["Hotels Agent"]
    B -->|"handoff"| C["Billing Agent"]
    C -->|"handoff"| A

    classDef agent fill:#dcfce7,stroke:#15803d,color:#000
    classDef state fill:#e0e7ff,stroke:#4338ca,color:#000
    class A,B,C agent
    class ACT state
```
*No central router. Agents transfer control **directly** to one another; the system remembers who's "active" so the user keeps talking to the right specialist. → [03](./03-swarm-architectures.md)*

> 🧭 **The one-sentence contrast.** In a **supervisor**, control always returns to the center; in a **swarm**, control moves sideways and *stays* there; a **router** is a supervisor that makes exactly one decision and then gets out of the way.

---

## 📁 Files in This Section

| # | File | One-liner |
|---|------|-----------|
| 01 | [Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md) | *Why* split one agent into many (context overload, tool sprawl, specialization), the real **trade-offs** (latency, cost, coordination, error propagation), the four core **topologies**, and the three ways agents communicate (shared state · message passing · handoffs). The decision framework for single vs multi. |
| 02 | [Supervisor Patterns](./02-supervisor-patterns.md) | The **orchestrator–worker** pattern: a router LLM that delegates to specialized workers and aggregates their results. Build it as a LangGraph (supervisor routes via **structured output** / `Command(goto=...)`; workers are subgraphs / react-agents that return to the supervisor); scale it hierarchically; the **`langgraph-supervisor`** prebuilt. |
| 03 | [Swarm Architectures](./03-swarm-architectures.md) | **Decentralized hand-off** style: agents transfer control directly to one another via handoff tools, with the **active agent tracked in state** so the user stays with whoever they last spoke to. The **`langgraph-swarm`** prebuilt, and a clear contrast with the supervisor. |
| 04 | [Routing Agents](./04-routing-agents.md) | **Dispatch:** classify an incoming request and send it to the right chain/agent/skill. Intent · semantic/embedding · LLM routing; building a router node; **fallback/default** routes and **confidence thresholds**. How routing (one hop) differs from supervising (a managed loop). |
| 05 | [Multi-Agent Coordination](./05-multi-agent-coordination.md) | The cross-cutting engineering for *any* topology: **shared-state design**, message/handoff **protocols**, passing full history vs **summaries** vs **scratchpads**, avoiding **context bleed**, **parallel** agents with reducers, **error handling & partial failure**, and **termination/consensus**. |
| 06 | [Research Agents](./06-research-agents.md) | A deep **design** of a research system: a lead that **plans** sub-questions, **parallel** researcher workers (search → read → synthesize), a **writer** that composes a cited report, and a **reflection** loop on gaps. Design + partial implementation — the full build lives in [Projects · 04](../12-projects/04-research-agent.md). |
| 07 | [Coding Agents](./07-coding-agents.md) | A deep **design** of a coding system: **planning**, file/repo tools, the **edit → test → fix** self-correction loop grounded by *running the tests*, an optional **reviewer** agent, and **sandboxing/safety**. Design + partial implementation — the full build lives in [Projects · 05](../12-projects/05-coding-agent.md). |

---

## 📖 Recommended Reading Order

```mermaid
flowchart LR
    A["01 · Fundamentals<br/>🟡"] --> B["02 · Supervisor<br/>🟡"]
    B --> C["03 · Swarm<br/>🟡"]
    C --> D["04 · Routing<br/>🟡"]
    D --> E["05 · Coordination<br/>🔴"]
    E --> F["06 · Research<br/>🔴"]
    F --> G["07 · Coding<br/>🔴"]

    classDef yellow fill:#fef3c7,stroke:#b45309,color:#000
    classDef red fill:#fee2e2,stroke:#b91c1c,color:#000
    class A,B,C,D yellow
    class E,F,G red
```

1. **Read 01 first, always.** It defines the vocabulary (topology, handoff, shared state) and — most importantly — the *single-vs-multi* decision the rest of the section assumes you've already made.
2. **Then the topologies, 02 → 04.** Supervisor is the workhorse; read it even if you think you want a swarm. Routing (04) is the lightest-weight pattern and a great reality check against over-engineering.
3. **Read 05 before you build anything multi-agent for real.** Coordination is where multi-agent systems actually fail in production — context bleed, runaway loops, partial failures.
4. **06 and 07 are capstone designs.** Read them for the *architecture*; follow the links into [Projects](../12-projects/) when you want the full, runnable build.

> 💡 **Throughout this section** examples favor Anthropic Claude (`claude-sonnet-4-6`) and OpenAI, but every pattern is provider-agnostic — swap `ChatAnthropic` for `ChatOpenAI`, `ChatGoogleGenerativeAI`, etc. Use a model that exists in *your* account.

---

## 🧭 Single Agent vs Multi-Agent — Read This Before Building

The most expensive mistake in this section is reaching for a multi-agent system when a single agent would do. Use this gate:

```mermaid
flowchart TD
    Start["I have a task for an agent"] --> Q1{"Does ONE agent with<br/>its tools already do it<br/>acceptably?"}
    Q1 -->|Yes| Single["✅ Ship the single agent.<br/>Stop here."]
    Q1 -->|"No / it's degrading"| Q2{"WHY is it failing?"}

    Q2 -->|"Too many tools,<br/>picks wrong ones"| Split["Split by tool group →<br/>specialists"]
    Q2 -->|"Context window<br/>overloaded / noisy"| Iso["Isolate context →<br/>subagents with clean windows"]
    Q2 -->|"Distinct skills/personas<br/>blended together"| Spec["Separate by role →<br/>specialists"]
    Q2 -->|"Just needs more<br/>steps / a loop"| NotMA["⚠️ Not a multi-agent problem —<br/>fix the prompt / add a loop<br/>(see 05 Reasoning, 07 Advanced)"]

    Split --> Q3{"Do specialists need<br/>to talk to the USER<br/>directly?"}
    Iso --> Q3
    Spec --> Q3
    Q3 -->|"No — return to a coordinator"| SupRec["→ Supervisor (02)"]
    Q3 -->|"Yes — user stays with them"| SwRec["→ Swarm (03)"]
    Q3 -->|"Just pick one then done"| RouRec["→ Router (04)"]

    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    classDef warn fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef rec fill:#fef3c7,stroke:#b45309,color:#000
    class Single good
    class NotMA warn
    class SupRec,SwRec,RouRec rec
```
*Notice the first question is "does a single agent already work?" and the second is "**why** is it failing?" — because the *reason* it fails tells you which topology fixes it. "I just need more steps" is **not** a multi-agent problem; it's a [reasoning loop](../05-reasoning-patterns/README.md) or a [LangGraph workflow](../07-langgraph-advanced/04-workflow-orchestration.md).*

**Quick heuristics:**
- **Default to one agent.** A focused `create_react_agent` with 5–8 well-described tools solves a surprising amount.
- **Split when a single agent *degrades*** for a nameable reason: tool sprawl, context overload, or blended personas — not because multi-agent sounds impressive.
- **Centralized control (supervisor)** is the safe default once you do split — it's the most observable and debuggable.
- **Swarm** only when specialists genuinely need to *own* the user conversation (e.g., a sales↔support handoff where each agent talks to the customer).
- **Router** when you just need to pick a destination once and let it run.

---

## ✅ What You'll Be Able To Do After This Section

- Decide — with reasons, not vibes — whether a problem needs one agent or many, and *which* topology.
- Build a **supervisor** that routes to specialized workers via structured output and aggregates results.
- Build a **swarm** where agents hand off control with `Command` and an `active_agent` tracker.
- Build a **router** with semantic/LLM classification, confidence thresholds, and a safe default route.
- Design **shared state and handoff protocols** that avoid context bleed and handle partial failure.
- Architect a **research agent** and a **coding agent** end-to-end, and know where the full builds live.

---

## 🔗 Where This Leads & What It Builds On

- **Builds on:** [03 · Tools & Agents](../03-tools-and-agents/README.md) (workers are agents), [05 · Reasoning Patterns](../05-reasoning-patterns/README.md) (planning, reflection, self-correction power the lead/researcher/coder loops), [06](../06-langgraph-fundamentals/README.md)–[07 · LangGraph](../07-langgraph-advanced/README.md) (the graph, subgraphs, `Command`, checkpointing).
- **Leads to:** [09 · MCP](../09-mcp-integration/README.md) (give your agents a shared, standardized tool layer), [10 · Observability](../10-observability-and-evaluation/README.md) (tracing multi-agent runs is *essential*, not optional), [11 · Production](../11-production/README.md) (deploying and securing agent teams).
- **Projects:** [04 · Research Agent](../12-projects/04-research-agent.md), [05 · Coding Agent](../12-projects/05-coding-agent.md), [06 · Multi-Agent System](../12-projects/06-multi-agent-system.md), [07 · Enterprise Copilot](../12-projects/07-enterprise-copilot.md).
- 📒 Quick reference: [Agents cheatsheet](../cheatsheets/agents-cheatsheet.md) · [LangGraph cheatsheet](../cheatsheets/langgraph-cheatsheet.md).
