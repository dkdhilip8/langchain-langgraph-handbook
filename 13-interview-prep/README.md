# 🎤 13 · Interview Prep

> **Section:** 13-interview-prep
> **You'll be able to:** walk into an LLM-engineering interview and explain LangChain, LangGraph, RAG, agents, and production trade-offs with senior-level clarity.

This section is your **pre-interview cram kit and confidence builder**. It assumes you've worked through (or can deep-dive into) the rest of the handbook. Instead of teaching concepts from scratch, it **drills you** with the questions you're actually asked — concept Q&A, LangGraph internals, open-ended system design, and rapid-fire flashcards — and cross-links every answer back to the full lesson so you can patch gaps fast.

---

## 🧭 How To Use This Section

1. **Self-test first, read second.** Read each question, answer it *out loud* (interviews are verbal), then check yourself against the model answer. Speaking it surfaces the gaps that silent reading hides.
2. **Time-box.** Concept questions should take 60–120s to answer cleanly. Design scenarios are 20–40 min whiteboard exercises — practice structuring, not just content.
3. **Follow the cross-links** (`🔗`) when an answer reveals a weak spot. Each Q&A points at the canonical lesson.
4. **Spaced repetition on flashcards.** Run [04-rapid-fire-flashcards.md](./04-rapid-fire-flashcards.md) the night before and the morning of.
5. **Rehearse a 60-second story** for each of your projects — interviewers always ask "tell me about something you built."

---

## 🗺️ Topic Map

```mermaid
mindmap
  root(("LLM Eng<br/>Interview"))
    Core Concepts
      LCEL vs legacy chains
      Prompting & templates
      Structured output
      Output parsing
    RAG
      Embeddings & chunking
      Vector stores & ANN
      Retrieval MMR/hybrid
      Reranking & eval
    Tools & Agents
      Tool/function calling
      ReAct loop
      AgentExecutor limits
    Memory
      Short vs long term
      Trimming & summarizing
    LangGraph
      State/nodes/edges
      Reducers
      Checkpointing
      HITL / interrupt
      Multi-agent
    System Design
      Production RAG
      Research agent
      Enterprise copilot
      Approval workflows
    Production
      Eval & monitoring
      Cost & latency
      Security & guardrails
```
*Notice: interviews sample across all branches — depth in RAG won't save you if you can't explain a reducer.*

---

## 📂 Files in This Section

| File | What it drills | When to use |
|---|---|---|
| [01-core-concepts-qa.md](./01-core-concepts-qa.md) | 30+ Q&A on LangChain core, RAG, tools/agents, memory, prompting, embeddings, parsing | Phone screen / fundamentals round |
| [02-langgraph-qa.md](./02-langgraph-qa.md) | 25+ Q&A on LangGraph internals: state, reducers, edges, checkpointing, HITL, durable execution, multi-agent | Framework-depth round |
| [03-system-design-scenarios.md](./03-system-design-scenarios.md) | 7 open-ended design problems with full model answers + diagrams | Onsite system-design round |
| [04-rapid-fire-flashcards.md](./04-rapid-fire-flashcards.md) | 60+ term→definition flashcards + gotcha Q&As | Last-minute review |

**Suggested order:** flashcards (warm-up) → core concepts → LangGraph → system design (capstone).

---

## 🎯 Tips for LLM-Engineering Interviews

**Structure every answer.** Use the "**intuition → mechanics → trade-off**" arc. Example for "what is RAG?": *"It grounds an LLM in your private data by retrieving relevant chunks at query time (intuition); we embed docs, store vectors, retrieve top-k by similarity, and stuff them into the prompt (mechanics); the hard parts are chunking and retrieval quality, not generation (trade-off)."* That last sentence is what separates senior from junior.

**Name specifics, not categories.** "Use a cross-encoder reranker like Cohere Rerank or `bge-reranker`" beats "improve retrieval." "Use MMR to cut redundancy" beats "get better chunks."

**Always volunteer the failure mode.** When asked about any technique, append "...and where it breaks." Interviewers are probing whether you've actually shipped this.

**Distinguish LangChain from LangGraph crisply.** LangChain = composable building blocks (models, prompts, retrievers, tools) glued with LCEL for mostly-linear pipelines. LangGraph = a stateful, cyclic execution engine for agents/workflows needing loops, branching, persistence, and human-in-the-loop. Knowing *when to graduate* from one to the other is a frequent senior signal. 🔗 [00-foundations/03-why-langgraph-exists.md](../00-foundations/03-why-langgraph-exists.md)

**Talk about evaluation and observability unprompted.** "How would you know it works?" is the question behind every design question. Mention LangSmith tracing, offline eval datasets, LLM-as-judge, and online metrics. 🔗 [10-observability-and-evaluation/](../10-observability-and-evaluation/)

**Cost and latency are first-class constraints.** Token budgets, caching, model tiering (route easy queries to cheap models), and streaming TTFT are senior concerns, not afterthoughts. 🔗 [11-production/04-cost-optimization.md](../11-production/04-cost-optimization.md)

**Be honest about hallucination and non-determinism.** Strong candidates frame LLM systems as *probabilistic* and design guardrails, retries, and human checkpoints accordingly — they don't pretend the model is a reliable function.

---

## 🔗 Related Sections
- The whole handbook is your study material; start at [00-foundations](../00-foundations/).
- Quick-reference [cheatsheets](../cheatsheets/) pair well with the flashcards.
- [Troubleshooting](../troubleshooting/) covers the "tell me about a bug you fixed" angle.
