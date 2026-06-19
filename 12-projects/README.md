# 🚀 12 · Projects — End-to-End Builds

> **Where the handbook becomes real.** Everything in sections 00–11 was building toward this. These nine projects are *complete, runnable systems* — not snippets. Each one is a full build with architecture diagrams, runnable Python broken into modules, configuration, evaluation harnesses, and productionization notes.

If the concept sections taught you the *vocabulary*, the projects teach you the *grammar*: how the pieces actually fit together under real constraints (latency, cost, failure, observability, security).

---

## 🧠 How To Use This Section

These are not "read once" lessons. Treat each as a **starter repo you implement and extend**:

1. **Read the intro + diagrams** to lock in the mental model.
2. **Scaffold the file tree** exactly as shown.
3. **Type the code** (don't paste — typing builds muscle memory).
4. **Run it**, break it, and watch the traces in LangSmith.
5. **Do the evaluation step** — a project without an eval harness is a demo, not a system.
6. **Attempt at least one extension** before moving on.

> 💡 Every project favors **modern LangChain (v0.3+) and LangGraph** APIs: LCEL composition, `StateGraph`, tool calling, checkpointers, and structured output. Models are shown with Anthropic Claude / OpenAI but are provider-agnostic.

---

## 🗺️ The Nine Projects

```mermaid
flowchart TD
    subgraph A["Part A · Retrieval & Stateful Apps"]
        P1["01 · Production RAG System<br/>Ingestion · Citations · FastAPI · Eval"]
        P2["02 · Agentic RAG System<br/>Routing · Grading · CRAG fallback"]
        P3["03 · AI Assistant<br/>Memory · Tools · HITL · Streaming"]
        P4["04 · Research Agent<br/>Supervisor · Parallel workers · Synthesis"]
    end
    subgraph B["Part B · Agents & Platforms"]
        P5["05 · Coding Agent<br/>Plan · Edit · Test loop"]
        P6["06 · Multi-Agent System<br/>Supervisor + specialists"]
        P7["07 · Enterprise Copilot<br/>Auth · RBAC · Multi-source"]
        P8["08 · MCP-Enabled App<br/>MCP client + server"]
        P9["09 · Long-Running Workflow<br/>Durable · Resumable · HITL"]
    end

    P1 --> P2 --> P3 --> P4
    P4 --> P5 --> P6 --> P7
    P7 --> P8 --> P9

    classDef partA fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef partB fill:#f8d7da,stroke:#c62828,color:#000
    class P1,P2,P3,P4 partA
    class P5,P6,P7,P8,P9 partB
```
*Notice: difficulty and architectural surface area climb left-to-right. RAG → agentic RAG → stateful agent → multi-agent → platform.*

---

## 📇 Project Index

| # | Project | File | One-line description |
|---|---------|------|----------------------|
| 01 | Production RAG System | [`01-production-rag-system.md`](./01-production-rag-system.md) | A real RAG **service**: ingestion pipeline, retrieval+generation with citations, streaming FastAPI endpoint, caching, eval harness, observability. |
| 02 | Agentic RAG System | [`02-agentic-rag-system.md`](./02-agentic-rag-system.md) | LangGraph RAG with **query routing**, document grading, query rewriting, and a CRAG-style corrective fallback inside a bounded loop. |
| 03 | AI Assistant | [`03-ai-assistant.md`](./03-ai-assistant.md) | A stateful chat assistant with **checkpointer (short-term) + Store (long-term) memory**, tool use, streaming, and human-in-the-loop on sensitive tools. |
| 04 | Research Agent | [`04-research-agent.md`](./04-research-agent.md) | A **deep-research** agent: supervisor plans sub-questions, parallel researcher workers, cited synthesis, reflection/gap-check loop. |
| 05 | Coding Agent | [`05-coding-agent.md`](./05-coding-agent.md) | A plan → edit → run-tests → repair agent that operates on a real repo. |
| 06 | Multi-Agent System | [`06-multi-agent-system.md`](./06-multi-agent-system.md) | A supervisor orchestrating specialist sub-agents with shared state and handoffs. |
| 07 | Enterprise Copilot | [`07-enterprise-copilot.md`](./07-enterprise-copilot.md) | A multi-source copilot with auth, RBAC-scoped retrieval, and guardrails. |
| 08 | MCP-Enabled Application | [`08-mcp-enabled-application.md`](./08-mcp-enabled-application.md) | An app that consumes (and exposes) tools over the Model Context Protocol. |
| 09 | Long-Running Agent Workflow | [`09-long-running-agent-workflow.md`](./09-long-running-agent-workflow.md) | A durable, resumable workflow with interrupts, retries, and time-travel. |

> Projects **05–09** are authored alongside 01–04; their manifest paths above are canonical for cross-linking even while in progress.

---

## 📊 Difficulty & Skills Matrix

| Project | Level | LCEL/Chains | RAG | Tools | LangGraph | Memory | Multi-Agent | Eval | Production |
|---------|:-----:|:-----------:|:---:|:-----:|:---------:|:------:|:-----------:|:----:|:----------:|
| 01 Production RAG | 🟡 | ●●● | ●●● | ○ | ○ | ○ | ○ | ●●● | ●●● |
| 02 Agentic RAG | 🟡 | ●● | ●●● | ●● | ●●● | ○ | ○ | ●● | ●● |
| 03 AI Assistant | 🟡 | ●● | ● | ●●● | ●●● | ●●● | ○ | ●● | ●● |
| 04 Research Agent | 🔴 | ●● | ●● | ●●● | ●●● | ● | ●●● | ●● | ●● |
| 05 Coding Agent | 🔴 | ● | ● | ●●● | ●●● | ●● | ●● | ●● | ●● |
| 06 Multi-Agent | 🔴 | ● | ● | ●●● | ●●● | ●● | ●●● | ●● | ●●● |
| 07 Enterprise Copilot | 🔴 | ●● | ●●● | ●●● | ●●● | ●● | ●● | ●● | ●●● |
| 08 MCP App | 🟡 | ● | ● | ●●● | ●● | ● | ● | ● | ●● |
| 09 Long-Running | 🔴 | ● | ○ | ●● | ●●● | ●●● | ● | ●● | ●●● |

*Legend: ●●● core focus · ●● substantial · ● touched · ○ not central.*

---

## 🧭 Suggested Build Order

```mermaid
flowchart LR
    Start([Start]) --> P1["01 RAG"]
    P1 --> P2["02 Agentic RAG"]
    P2 --> P3["03 Assistant"]
    P3 --> P8["08 MCP App"]
    P3 --> P4["04 Research"]
    P4 --> P6["06 Multi-Agent"]
    P6 --> P5["05 Coding"]
    P6 --> P7["07 Copilot"]
    P7 --> P9["09 Long-Running"]
    P5 --> Done([Portfolio])
    P9 --> Done
    P8 --> Done

    classDef n fill:#eef,stroke:#558,color:#000
    class P1,P2,P3,P4,P5,P6,P7,P8,P9 n
```

1. **01 → 02** Build retrieval skills first; agentic RAG reuses the same ingestion pipeline.
2. **03** Introduces persistent state, tools, and HITL — the backbone of every agent that follows.
3. **08** A short, satisfying detour after 03 — wraps tools in a protocol.
4. **04 → 06** Move from single-agent orchestration to multi-agent coordination.
5. **05 / 07** Apply multi-agent skills to coding and enterprise scenarios.
6. **09** Capstone: durability, interrupts, and long-horizon execution.

---

## 🎓 What Each Project Teaches

| Project | The one big idea you walk away with |
|---------|--------------------------------------|
| 01 Production RAG | A RAG **service** has an offline ingestion plane and an online serving plane — and both need evaluation. |
| 02 Agentic RAG | Retrieval quality is a *control-flow* problem: route, grade, rewrite, and fall back. |
| 03 AI Assistant | Memory is two systems (thread-scoped checkpoints + cross-thread Store), and dangerous actions need a human gate. |
| 04 Research Agent | Decompose → fan out in parallel → synthesize → reflect. The supervisor pattern in its purest form. |
| 05 Coding Agent | Closing the loop with a *verifier* (the test suite) turns an LLM into a self-correcting engineer. |
| 06 Multi-Agent | Handoffs and shared state let specialists collaborate without a monolithic prompt. |
| 07 Enterprise Copilot | Security and access control are first-class: retrieval must be scoped to the *caller's* permissions. |
| 08 MCP App | Tools become portable infrastructure when they speak a protocol. |
| 09 Long-Running | Durable execution makes hour/day-long agent runs survivable, pausable, and auditable. |

---

## 🔗 Related Sections

- Concepts behind these builds: [`../02-rag/`](../02-rag/), [`../03-tools-and-agents/`](../03-tools-and-agents/), [`../04-memory-and-context/`](../04-memory-and-context/), [`../07-langgraph-advanced/`](../07-langgraph-advanced/), [`../08-multi-agent-systems/`](../08-multi-agent-systems/)
- Operational concerns: [`../10-observability-and-evaluation/`](../10-observability-and-evaluation/), [`../11-production/`](../11-production/)
- Before interviews: [`../13-interview-prep/`](../13-interview-prep/)

---

*Ship something. Then [start with Project 01 →](./01-production-rag-system.md)*
