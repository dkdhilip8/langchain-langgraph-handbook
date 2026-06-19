# 00 · Foundations

> **The "why" before the "how."** Before you wire up a single chain or graph, you need a clear mental model of *what an LLM actually is*, *why raw API calls don't scale into real systems*, and *what problems LangChain and LangGraph were built to solve.* This section is that on-ramp.

Most LangChain tutorials throw you straight into `prompt | model | parser` and hope the abstractions click. This handbook does the opposite. We start from first principles — the stateless, nondeterministic text-prediction engine at the bottom — and build *up* to the frameworks, so that every abstraction you meet later feels **inevitable** rather than arbitrary.

By the end of this section you will be able to explain, to a skeptical senior engineer, **why these frameworks exist, when to reach for each, and how their architectures fit together.** That clarity pays off in every later section.

---

## 🧭 How These 5 Lessons Relate

```mermaid
flowchart TD
    F1["01 · LLM Application Fundamentals<br/>What an LLM is · tokens · context<br/>stateless · the core challenges"]
    F2["02 · Why LangChain Exists<br/>The boilerplate & lock-in problem<br/>the Runnable standard interface"]
    F3["03 · Why LangGraph Exists<br/>Limits of linear chains<br/>loops · state · durability"]
    F4["04 · LangChain Architecture<br/>Packages · Runnable/LCEL<br/>core data types"]
    F5["05 · LangGraph Architecture<br/>StateGraph · nodes · edges<br/>reducers · checkpointers"]
    F6["06 · Environment Setup<br/>venv · install set · keys<br/>smoke test · project layout"]

    F1 -->|"raw API calls<br/>don't scale"| F2
    F2 -->|"chains are linear &<br/>stateless — agents aren't"| F3
    F2 -->|"how is the<br/>framework built?"| F4
    F3 -->|"how is the<br/>framework built?"| F5
    F4 -.->|"LangGraph builds<br/>on these primitives"| F5
    F5 --> F6
    F4 --> F6

    classDef intuition fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef arch fill:#fff3cd,stroke:#f57f17,color:#000
    classDef setup fill:#e3f2fd,stroke:#1565c0,color:#000
    class F1,F2,F3 intuition
    class F4,F5 arch
    class F6 setup
```

*Notice the shape: lessons **01–03** build intuition (green) — what LLMs are and why each framework exists. Lessons **04–05** are the architecture deep-dives (yellow) — and the dotted arrow shows that LangGraph is layered on top of LangChain's primitives, so read 04 before 05. Lesson **06** (blue) gets your machine ready to run everything that follows.*

---

## 📂 Files in This Section

| # | File | One-line description |
|---|------|----------------------|
| 01 | [LLM Application Fundamentals](./01-llm-application-fundamentals.md) | What an LLM *actually* is from an app developer's lens — tokens, context windows, sampling, the **stateless** truth, and why a single API call is not an application. |
| 02 | [Why LangChain Exists](./02-why-langchain-exists.md) | The problems LangChain solves — provider lock-in, prompt management, chaining, parsing, retrieval, tools, boilerplate — the **Runnable** standard interface, and *when not to use it*. |
| 03 | [Why LangGraph Exists](./03-why-langgraph-exists.md) | Why linear chains and the legacy `AgentExecutor` fall short for **cyclic, stateful, durable, controllable** flows — and how LangGraph fills the gap. |
| 04 | [LangChain Architecture](./04-langchain-architecture.md) | The package ecosystem (`langchain-core`, `langchain`, community & partner packages), the **Runnable/LCEL** core, and the core data types (Messages, Documents, PromptValue). |
| 05 | [LangGraph Architecture](./05-langgraph-architecture.md) | `StateGraph`, nodes, edges, **channels/reducers**, the **Pregel/superstep** execution model, compiled graphs, checkpointers, and the store. |
| 06 | [Environment Setup](./06-environment-setup.md) | Practical, OS-aware setup — Python version, virtualenv, the install set, `.env` keys, LangSmith vars, a verification smoke test, and a recommended project structure. |

---

## 🛤️ Recommended Reading Order

1. **Start with [01 — LLM Application Fundamentals](./01-llm-application-fundamentals.md).** Everything else assumes you understand tokens, context, and *statelessness*. Don't skip it even if you've "used the OpenAI API."
2. **Read [02 — Why LangChain Exists](./02-why-langchain-exists.md).** Now that you feel the pain of raw calls, the framework's value proposition lands.
3. **Read [03 — Why LangGraph Exists](./03-why-langgraph-exists.md).** Understand the *second* leap: from linear pipelines to stateful, cyclic agents.
4. **Read [04 — LangChain Architecture](./04-langchain-architecture.md)** then **[05 — LangGraph Architecture](./05-langgraph-architecture.md)**, in that order — LangGraph builds on LangChain's primitives, so the dependency runs 04 → 05.
5. **Finish with [06 — Environment Setup](./06-environment-setup.md)** and actually run the smoke test. From here you're ready for [01 · LangChain Core](../01-langchain-core/).

> 💡 If you are in a hurry and only want to *build*, you can read 01 → 02 → 06 and start coding, then return for 03–05 when you hit your first agent. But the architecture chapters are what separate "I can copy a tutorial" from "I can design a system."

---

## ✅ What "Done" Looks Like

After this section, tick these off:

- [ ] I can explain why LLMs are **stateless** and what that forces an application to do.
- [ ] I can name the core challenges of LLM apps: **nondeterminism, latency, cost, hallucination, context limits.**
- [ ] I can give a crisp answer to *"why use LangChain instead of the raw SDK?"* — **and** *"when would you not?"*
- [ ] I can explain the difference between a **chain (DAG)** and a **graph (with cycles)**, and pick the right one.
- [ ] I understand the LangChain **package layers** and the universal **Runnable** interface.
- [ ] I understand `StateGraph`, **reducers**, **checkpointers**, and the **superstep** execution model at a conceptual level.
- [ ] My environment is set up and the **smoke test passes.**

---

## 🔗 Where to Go Next

- ➡️ **Next section:** [01 · LangChain Core](../01-langchain-core/) — models, prompts, parsers, and composing chains with LCEL.
- 📐 Authoring standards & the full file manifest: [CONVENTIONS.md](../CONVENTIONS.md)
- 🏠 Back to the [handbook home](../README.md)
