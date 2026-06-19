# 🗂️ Cheatsheets — Index

> **Level:** 🟢 All levels
> **Section:** cheatsheets · **Prerequisites:** none (but more useful after [01-langchain-core](../01-langchain-core/) and [06-langgraph-fundamentals](../06-langgraph-fundamentals/))
> **You'll be able to:** find the exact import, signature, or snippet you need in seconds.

These are **dense, scannable quick references** — not lessons. They assume you already understand *why* a thing exists (the concept files teach that) and just need the *how* fast: the import path, the method signature, the minimal runnable snippet. Keep them open in a split pane while you build.

---

## 📌 What's Here

| Cheatsheet | Use it when you need… |
|---|---|
| [langchain-cheatsheet.md](./langchain-cheatsheet.md) | Models, messages, prompts, parsers, structured output, embeddings, vector stores, retrievers, imports |
| [langgraph-cheatsheet.md](./langgraph-cheatsheet.md) | `StateGraph`, nodes/edges, reducers, `Command`, checkpointers, `interrupt`, streaming, `create_react_agent` |
| [lcel-cheatsheet.md](./lcel-cheatsheet.md) | The Runnable interface, `|` pipe, `RunnableParallel`/`Passthrough`/`Lambda`/`Branch`, fallbacks/retry/config |
| [rag-cheatsheet.md](./rag-cheatsheet.md) | Ingestion (load/split/embed/store), retrieval options, a minimal RAG chain, advanced techniques, eval |
| [agents-cheatsheet.md](./agents-cheatsheet.md) | Tool definition, `bind_tools`, the tool loop, ReAct agent, multi-agent handoffs, supervisor/swarm, HITL |
| [prompting-cheatsheet.md](./prompting-cheatsheet.md) | Prompt template patterns, few-shot, system-prompt design, structured-output & RAG prompts, pitfalls |

---

## 🗺️ How They Relate

```mermaid
flowchart TD
    LC["langchain-cheatsheet<br/>(primitives)"] --> LCEL["lcel-cheatsheet<br/>(composition)"]
    LCEL --> RAG["rag-cheatsheet<br/>(retrieval pipeline)"]
    LCEL --> AG["agents-cheatsheet<br/>(tool loops)"]
    LC --> PR["prompting-cheatsheet<br/>(what goes in)"]
    AG --> LG["langgraph-cheatsheet<br/>(stateful orchestration)"]
    RAG --> LG

    classDef base fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef comp fill:#fff3cd,stroke:#f57f17,color:#000
    classDef adv fill:#f8d7da,stroke:#c62828,color:#000
    class LC,PR base
    class LCEL,RAG comp
    class AG,LG adv
```
*Notice: everything builds on LangChain primitives → LCEL composition → either RAG/agents → LangGraph for stateful orchestration.*

---

## 🧭 How To Use Them

1. **Don't read top-to-bottom.** Use `Ctrl/Cmd+F` for the symbol you need (`with_structured_output`, `add_messages`, `interrupt`).
2. **Copy, then adapt.** Every snippet is runnable in isolation given the imports at the top of its section. Swap model IDs for ones in *your* account.
3. **Trust the concept files for the "why."** Each cheatsheet cross-links to the lesson that explains the trade-offs.
4. **When something breaks**, jump to [troubleshooting](../troubleshooting/) — the pitfalls and error-reference files are organized symptom → cause → fix.

---

## ⚙️ The 80% Imports (memorize these)

```python
# Models (provider packages — NOT langchain.llms)
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Core primitives
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableParallel

# LangGraph
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent, ToolNode
from typing import Annotated, TypedDict
```

---

## 🔗 Related Topics
- [00-foundations](../00-foundations/) — why these frameworks exist
- [troubleshooting](../troubleshooting/) — when the snippets don't behave
- [13-interview-prep](../13-interview-prep/) — turn these into recall under pressure

> 💡 A cheatsheet is a *recall aid*, not a tutorial. If a snippet surprises you, that's a signal to revisit the concept file it links to.
