# 📐 Handbook Authoring Conventions

This file defines the **style, structure, and quality bar** for every content file in this repository, plus the **canonical file manifest** used for cross-linking. It is the single source of truth for how lessons are written.

---

## 1. Audience & Voice

- **Reader:** an AI Engineer building production LLM applications. Smart, technical, but possibly new to LangChain/LangGraph specifically.
- **Voice:** clear, confident, mentor-like. Explain like a senior engineer pair-teaching a sharp junior.
- **Intuition before mechanics.** Always answer *"why does this exist / what problem does it solve"* before *"here's the API."*
- **Connect to reality.** Tie concepts to real systems (chatbots, search, copilots, research agents).

---

## 2. Per-Lesson File Template

Every concept `.md` file should follow this skeleton (adapt sensibly; not every section is mandatory, but most should appear):

```markdown
# <Concept Name>

> **Level:** 🟢 Beginner | 🟡 Intermediate | 🔴 Advanced
> **Section:** <NN-section-name> · **Prerequisites:** [link](...), [link](...)
> **You'll be able to:** <one-line capability statement>

## 📌 What You'll Learn
- 3–6 concrete outcomes

## 🧠 Intuition First (Why This Exists)
Plain-language explanation. Use an analogy. State the problem it solves and what life
was like before it.

## 🏗️ Mental Model
A Mermaid diagram + 1–2 paragraphs describing how to *think* about the concept.

## ⚙️ How It Works
The actual mechanics. Diagrams (flowchart/sequence/state) where they aid understanding.

## 💻 Code Examples
Progressive Python: minimal → realistic → production-flavored. Every block runnable and
commented. Show inputs and expected outputs where helpful.

## 🌍 Real-World Connection
How production systems use this. A short case-style paragraph.

## ✅ Best Practices
## ❌ Anti-Patterns
## 🐛 Common Pitfalls & Troubleshooting
A small table: Symptom → Likely cause → Fix.

## 🛠️ Exercise / Mini-Challenge
1–3 hands-on tasks (with a hint or solution sketch).

## 🎯 Key Takeaways
Bulleted summary.

## 🔗 Related Topics
Cross-links to other handbook files.

## 📚 Interview Notes / Further Reading
Likely interview questions + crisp answers; links to official docs.
```

**README.md in each section folder** is different: it's a short index that introduces the section, lists its files with one-line descriptions, shows a Mermaid overview of how the topics relate, and recommends a reading order.

---

## 3. Content Quality Bar (non-negotiable)

- **No placeholders, no "TODO", no shallow stubs.** Every file is a complete lesson — typically **250–600+ lines** of genuine teaching.
- **Every major concept gets at least one Mermaid diagram.** Many files should have several (flowchart + sequence/state/architecture).
- **Code must be correct and idiomatic** for modern LangChain/LangGraph (see §5). Prefer LCEL and current APIs.
- **Explain trade-offs**, not just happy paths. Name the failure modes.
- **Be specific.** "Use a reranker like Cohere Rerank or a cross-encoder" beats "use a better retriever."

---

## 4. Mermaid Diagram Guidelines

Use the right diagram type for the job:

- **`flowchart`** — pipelines, decision flows, RAG/agent flows.
- **`sequenceDiagram`** — request/response interactions (user ↔ app ↔ model ↔ tool).
- **`stateDiagram-v2`** — LangGraph state machines, agent lifecycles.
- **`graph`/architecture** — system/deployment diagrams.
- **`mindmap`** — concept overviews (use sparingly).

Rules:
- Always fence with ` ```mermaid `.
- Keep node labels short; use `<br/>` for line breaks inside labels.
- Quote labels that contain special characters: `A["Retriever (top-k)"]`.
- Prefer `LR` or `TD` direction explicitly.
- Add a one-line caption under each diagram explaining what to notice.
- Use `classDef` for color-coding when it clarifies (e.g., LLM vs tool vs memory nodes).

Example:

```mermaid
flowchart LR
    Q["User Query"] --> R["Retriever"]
    R --> C["Context + Query"]
    C --> L["LLM"]
    L --> A["Answer"]
```
*Notice: the LLM never sees raw documents — only retrieved, formatted context.*

---

## 5. Tech Stack & Code Conventions

Target **modern LangChain (v0.3+) and LangGraph**. Use these import paths and patterns:

```python
# Models (provider packages, NOT the deprecated langchain.llms)
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Core primitives
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# LCEL composition with the pipe operator
chain = prompt | model | StrOutputParser()

# Structured output (preferred over manual parsing)
structured = model.with_structured_output(MySchema)

# Tool binding
model_with_tools = model.bind_tools([my_tool])

# LangGraph
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent, ToolNode
from typing import Annotated, TypedDict
```

Conventions:
- **Model IDs:** use realistic current identifiers, e.g. `ChatAnthropic(model="claude-sonnet-4-6")`, `ChatOpenAI(model="gpt-4o")`. Note that learners should pick a model available in their account.
- **State:** use `TypedDict` (or Pydantic) with `Annotated[..., reducer]` for LangGraph state.
- **Secrets:** always via env vars / `.env` + `python-dotenv`. Never hard-code keys.
- **Async:** show `.ainvoke`/`astream` where it matters for production.
- **Comments:** explain *why*, not just *what*. Keep examples self-contained.
- Prefer `.invoke` / `.stream` / `.batch` Runnable interface over legacy `.run`/`LLMChain`.

---

## 6. Cross-Linking — Canonical File Manifest

Use **relative links**. From a file inside `02-rag/`, link to a sibling as `./07-advanced-rag.md` and to another section as `../03-tools-and-agents/04-agents.md`. The complete manifest:

```
README.md
CONVENTIONS.md

00-foundations/
  README.md
  01-llm-application-fundamentals.md
  02-why-langchain-exists.md
  03-why-langgraph-exists.md
  04-langchain-architecture.md
  05-langgraph-architecture.md
  06-environment-setup.md

01-langchain-core/
  README.md
  01-models-and-providers.md
  02-chat-models.md
  03-prompts-and-prompt-templates.md
  04-output-parsers.md
  05-structured-outputs.md
  06-chains-and-lcel.md

02-rag/
  README.md
  01-embeddings.md
  02-vector-stores.md
  03-document-loaders.md
  04-text-splitters.md
  05-retrievers.md
  06-rag-fundamentals.md
  07-advanced-rag.md
  08-agentic-rag.md

03-tools-and-agents/
  README.md
  01-tool-calling-and-function-calling.md
  02-tools.md
  03-toolkits.md
  04-agents.md
  05-agent-executors.md
  06-react-agents.md

04-memory-and-context/
  README.md
  01-memory-systems-overview.md
  02-short-term-memory.md
  03-long-term-memory.md
  04-conversation-memory.md
  05-retrieval-memory.md
  06-context-engineering.md

05-reasoning-patterns/
  README.md
  01-multi-step-reasoning.md
  02-planning.md
  03-reflection.md
  04-self-correction.md
  05-human-in-the-loop.md

06-langgraph-fundamentals/
  README.md
  01-state-graphs.md
  02-nodes.md
  03-edges.md
  04-conditional-edges.md
  05-state-management-and-reducers.md
  06-building-your-first-graph.md

07-langgraph-advanced/
  README.md
  01-checkpointing.md
  02-persistence.md
  03-memory-architectures.md
  04-workflow-orchestration.md
  05-retry-loops.md
  06-evaluation-loops.md
  07-reflection-loops.md
  08-planning-loops.md
  09-human-approval-flows.md
  10-durable-execution.md
  11-long-running-workflows.md
  12-production-graph-architectures.md

08-multi-agent-systems/
  README.md
  01-multi-agent-fundamentals.md
  02-supervisor-patterns.md
  03-swarm-architectures.md
  04-routing-agents.md
  05-multi-agent-coordination.md
  06-research-agents.md
  07-coding-agents.md

09-mcp-integration/
  README.md
  01-mcp-fundamentals.md
  02-mcp-with-langchain-langgraph.md
  03-building-mcp-servers.md

10-observability-and-evaluation/
  README.md
  01-langsmith.md
  02-observability.md
  03-tracing.md
  04-evaluation-frameworks.md
  05-guardrails.md

11-production/
  README.md
  01-production-deployments.md
  02-scaling-considerations.md
  03-performance-optimization.md
  04-cost-optimization.md
  05-security-best-practices.md
  06-enterprise-architectures.md

12-projects/
  README.md
  01-production-rag-system.md
  02-agentic-rag-system.md
  03-ai-assistant.md
  04-research-agent.md
  05-coding-agent.md
  06-multi-agent-system.md
  07-enterprise-copilot.md
  08-mcp-enabled-application.md
  09-long-running-agent-workflow.md

13-interview-prep/
  README.md
  01-core-concepts-qa.md
  02-langgraph-qa.md
  03-system-design-scenarios.md
  04-rapid-fire-flashcards.md

cheatsheets/
  README.md
  langchain-cheatsheet.md
  langgraph-cheatsheet.md
  lcel-cheatsheet.md
  rag-cheatsheet.md
  agents-cheatsheet.md
  prompting-cheatsheet.md

troubleshooting/
  README.md
  common-pitfalls.md
  debugging-guide.md
  error-reference.md
```

When you reference a concept covered elsewhere, **link to it** rather than re-explaining at length. This keeps the handbook DRY and navigable.

---

## 7. Consistency Checklist (apply to every file before finishing)

- [ ] Opens with intuition/why, not API dump
- [ ] Has the level/prereqs header
- [ ] Contains at least one (ideally several) Mermaid diagram(s) with captions
- [ ] Code is modern, correct, runnable, commented
- [ ] Includes best practices, anti-patterns, and a pitfalls table
- [ ] Has key takeaways and cross-links
- [ ] Substantial (not a stub); teaches, doesn't just list
