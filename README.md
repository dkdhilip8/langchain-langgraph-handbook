# 🦜🔗 LangChain & LangGraph — The Complete Engineering Handbook

> **From absolute beginner to production-grade AI Engineer.**
> A structured, intuition-first curriculum for building **LLM applications, RAG systems, AI agents, and multi-agent architectures** with LangChain and LangGraph.

This repository is designed to read like an **internal training curriculum** at a top AI engineering team. It does not just teach you *how* APIs work — it teaches you *why* each abstraction exists, *when* to reach for it, and *how* the same ideas show up in real production systems. Every major concept is reinforced with **Mermaid diagrams**, **runnable Python**, **best practices**, **anti-patterns**, **pitfalls**, and **interview notes**.

---

## 🎯 Who This Is For

| You are... | This handbook gives you... |
|---|---|
| A backend/ML engineer new to LLM apps | A first-principles on-ramp — no hand-waving |
| A developer who has "used the OpenAI API" | The mental models to build *systems*, not scripts |
| An AI engineer shipping RAG/agents | Production patterns, eval, observability, cost & security |
| A senior engineer designing platforms | Enterprise architectures, multi-agent coordination, durable execution |
| A candidate prepping for interviews | Cheatsheets, Q&A banks, and system-design scenarios |

**Prerequisite:** comfortable reading and writing Python. Everything LLM-specific is taught from zero.

---

## 🗺️ The Learning Journey

```mermaid
flowchart TD
    A["00 · Foundations<br/>Why LLM apps are hard<br/>Why LangChain & LangGraph exist"] --> B["01 · LangChain Core<br/>Models · Prompts · Parsers · Chains/LCEL"]
    B --> C["02 · RAG<br/>Embeddings → Vector Stores → Retrieval → Advanced & Agentic RAG"]
    B --> D["03 · Tools & Agents<br/>Tool calling · Tools · Agents · Executors"]
    C --> E["04 · Memory & Context<br/>Short/long-term · Conversation · Retrieval · Context engineering"]
    D --> E
    E --> F["05 · Reasoning Patterns<br/>Planning · Reflection · Self-correction · Human-in-the-loop"]
    F --> G["06 · LangGraph Fundamentals<br/>State · Nodes · Edges · Reducers"]
    G --> H["07 · LangGraph Advanced<br/>Checkpointing · Persistence · Loops · Durable execution"]
    H --> I["08 · Multi-Agent Systems<br/>Supervisor · Swarm · Routing · Research & Coding agents"]
    I --> J["09 · MCP Integration<br/>Model Context Protocol"]
    J --> K["10 · Observability & Eval<br/>LangSmith · Tracing · Evaluation · Guardrails"]
    K --> L["11 · Production<br/>Deploy · Scale · Performance · Cost · Security · Enterprise"]
    L --> M["12 · Projects<br/>9 end-to-end builds"]
    M --> N["13 · Interview Prep + Cheatsheets + Troubleshooting"]

    classDef beginner fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef intermediate fill:#fff3cd,stroke:#f57f17,color:#000
    classDef advanced fill:#f8d7da,stroke:#c62828,color:#000
    class A,B beginner
    class C,D,E,F,G intermediate
    class H,I,J,K,L,M,N advanced
```

> 🟢 Beginner  🟡 Intermediate  🔴 Advanced. You can read **top-to-bottom** for the full journey, or jump via a **track** below.

---

## 📚 Repository Map

| # | Section | What it covers |
|---|---|---|
| 00 | [Foundations](./00-foundations/) | LLM app fundamentals, why LangChain & LangGraph exist, both architectures, environment setup |
| 01 | [LangChain Core](./01-langchain-core/) | Models & providers, chat models, prompts & templates, output parsers, structured outputs, chains & LCEL |
| 02 | [RAG](./02-rag/) | Embeddings, vector stores, loaders, splitters, retrievers, RAG fundamentals, advanced RAG, agentic RAG |
| 03 | [Tools & Agents](./03-tools-and-agents/) | Tool & function calling, tools, toolkits, agents, agent executors, ReAct |
| 04 | [Memory & Context](./04-memory-and-context/) | Memory systems, short/long-term, conversation, retrieval memory, context engineering |
| 05 | [Reasoning Patterns](./05-reasoning-patterns/) | Multi-step reasoning, planning, reflection, self-correction, human-in-the-loop |
| 06 | [LangGraph Fundamentals](./06-langgraph-fundamentals/) | State graphs, nodes, edges, conditional edges, state & reducers, first graph |
| 07 | [LangGraph Advanced](./07-langgraph-advanced/) | Checkpointing, persistence, memory, orchestration, retry/eval/reflection/planning loops, human approval, durable & long-running execution, production graph architectures |
| 08 | [Multi-Agent Systems](./08-multi-agent-systems/) | Multi-agent fundamentals, supervisor, swarm, routing, coordination, research & coding agents |
| 09 | [MCP Integration](./09-mcp-integration/) | Model Context Protocol fundamentals, integration, building servers |
| 10 | [Observability & Evaluation](./10-observability-and-evaluation/) | LangSmith, observability, tracing, evaluation frameworks, guardrails |
| 11 | [Production](./11-production/) | Deployments, scaling, performance, cost, security, enterprise architectures |
| 12 | [Projects](./12-projects/) | 9 end-to-end builds (RAG, agentic RAG, assistant, research/coding agents, multi-agent, copilot, MCP, long-running) |
| 13 | [Interview Prep](./13-interview-prep/) | Concept Q&A, LangGraph Q&A, system-design scenarios, flashcards |
| — | [Cheatsheets](./cheatsheets/) | LangChain, LangGraph, LCEL, RAG, agents, prompting |
| — | [Troubleshooting](./troubleshooting/) | Common pitfalls, debugging guide, error reference |

📐 Authoring standards & the file manifest live in [CONVENTIONS.md](./CONVENTIONS.md).

---

## 🛤️ Learning Tracks

Pick a track if you have a goal in mind. Each is a curated path through the handbook.

### Track 1 — "I'm brand new to LLM apps" (Foundations → First Chain)
`00 Foundations` → `01 LangChain Core` → `02 RAG (06 fundamentals)` → first project: [Production RAG System](./12-projects/01-production-rag-system.md)

### Track 2 — "I want to master RAG"
`02 RAG (all)` → `04 Memory & Context` → `10 Eval & Guardrails` → projects [01](./12-projects/01-production-rag-system.md) & [02](./12-projects/02-agentic-rag-system.md)

### Track 3 — "I want to build agents"
`03 Tools & Agents` → `05 Reasoning Patterns` → `06 LangGraph Fundamentals` → `07 LangGraph Advanced` → projects [04](./12-projects/04-research-agent.md) & [05](./12-projects/05-coding-agent.md)

### Track 4 — "I'm designing production multi-agent platforms"
`07 LangGraph Advanced` → `08 Multi-Agent Systems` → `09 MCP` → `10 Observability` → `11 Production` → projects [06](./12-projects/06-multi-agent-system.md) & [07](./12-projects/07-enterprise-copilot.md)

---

## ⚙️ Setup & Prerequisites

Full, OS-aware setup instructions are in [00-foundations/06-environment-setup.md](./00-foundations/06-environment-setup.md). The short version:

```bash
# 1. Create an isolated environment (Python 3.10+ recommended)
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 2. Install the core stack used throughout this handbook
pip install -U \
  langchain langchain-core langchain-community \
  langgraph \
  langchain-openai langchain-anthropic \
  langchain-chroma chromadb \
  langsmith \
  python-dotenv

# 3. Set your API keys (use a .env file — never hard-code keys)
#    .env
#    ANTHROPIC_API_KEY=sk-ant-...
#    OPENAI_API_KEY=sk-...
#    LANGSMITH_API_KEY=ls-...
#    LANGSMITH_TRACING=true
```

```python
# Smoke test — confirm your environment works
from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
print(model.invoke("In one sentence, what is LangGraph?").content)
```

> 💡 **Provider-agnostic by design.** Examples favor Anthropic Claude and OpenAI, but every pattern works across providers — swap `ChatAnthropic` for `ChatOpenAI`, `ChatGoogleGenerativeAI`, `ChatBedrock`, etc. Pick a model that exists in *your* account.

---

## 🧭 How To Use This Handbook

1. **Read intuition first.** Every file opens with a plain-language "why this exists" before any code. Don't skip it.
2. **Run the code.** Copy examples into a scratch file and execute them. Break them on purpose.
3. **Study the diagrams.** The Mermaid diagrams are not decoration — they encode the mental model.
4. **Do the exercises & projects.** Reading ≠ knowing. The [projects](./12-projects/) are where it becomes real.
5. **Use the troubleshooting & cheatsheets** as you build, and the [interview prep](./13-interview-prep/) before any exam or interview.

### Legend used throughout
- 🟢 / 🟡 / 🔴 — difficulty level
- 💻 — runnable code
- 🧠 — intuition / mental model
- ✅ — best practice  ❌ — anti-pattern  🐛 — pitfall
- 🎯 — key takeaway  🔗 — related topic

---

## 📈 Progress Checklist

- [ ] **00** Foundations — I understand *why* these frameworks exist
- [ ] **01** LangChain Core — I can compose chains with LCEL
- [ ] **02** RAG — I can build and improve a retrieval pipeline
- [ ] **03** Tools & Agents — I can give an LLM tools and let it act
- [ ] **04** Memory & Context — I can manage state across turns
- [ ] **05** Reasoning Patterns — I understand plan/reflect/correct loops
- [ ] **06** LangGraph Fundamentals — I can model a workflow as a graph
- [ ] **07** LangGraph Advanced — I can build durable, resumable graphs
- [ ] **08** Multi-Agent — I can coordinate specialized agents
- [ ] **09** MCP — I can integrate external tools via the protocol
- [ ] **10** Observability & Eval — I can trace, evaluate, and guard
- [ ] **11** Production — I can deploy, scale, secure, and optimize cost
- [ ] **12** Projects — I shipped end-to-end systems
- [ ] **13** Interview Prep — I can explain all of the above clearly

---

## 📝 A Note on Versions

LangChain and LangGraph evolve quickly. This handbook teaches **stable, conceptual patterns** (LCEL composition, `StateGraph`, tool calling, checkpointing) that have remained consistent, and flags areas that change. When an API detail differs in your installed version, the *idea* still applies — confirm specifics against the [official LangChain docs](https://python.langchain.com/) and [LangGraph docs](https://langchain-ai.github.io/langgraph/).

---

*Built as a complete beginner-to-expert curriculum. Start at [00-foundations](./00-foundations/) →*
