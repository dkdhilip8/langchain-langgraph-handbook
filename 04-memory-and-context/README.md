# 04 · Memory & Context

> **An LLM forgets everything the instant it finishes a response.** Memory is the discipline of *putting the right information back in front of the model* on the next call — and context engineering is the art of deciding *exactly* what that information should be. This section turns a stateless text-predictor into something that feels like it *remembers you*.

If [Section 02 — RAG](../02-rag/) taught the model to look things up in a knowledge base, and [Section 03 — Tools & Agents](../03-tools-and-agents/) taught it to *act*, this section teaches it to **persist** — to carry a conversation across turns, remember a user across sessions, and recall the one fact from three weeks ago that matters right now. None of that is "built into" the model. It is something *your application* must engineer, and LangChain + LangGraph give you first-class primitives to do it well.

The single most important idea in this whole section:

> 🧠 **The model is stateless. Every "memory" you observe is your application re-assembling context and feeding it back in.** There is no hidden brain. There is only *what you put in the context window this call.*

---

## 🗺️ The Memory Taxonomy (Read This First)

Memory is not one thing. Borrowing deliberately from **cognitive science**, we split it along two axes: **how long it lasts** (short-term vs long-term) and **what kind of knowledge it holds** (semantic / episodic / procedural). This taxonomy is the backbone of the entire section — every file below maps onto a branch of it.

```mermaid
mindmap
  root((Memory))
    Short-term / Working
      "Within one thread/session"
      "Message history"
      "LangGraph state"
      "Bounded by the context window"
    Long-term / Persistent
      Semantic
        "Facts & preferences"
        "User profile: name, role, likes"
      Episodic
        "Past events & interactions"
        "What happened last Tuesday"
      Procedural
        "How to do things"
        "System prompt, skills, few-shot rules"
    Where it lives
      In-context
        "Inside the prompt"
        "Costs tokens, finite"
      External store
        "Checkpointer (threads)"
        "Store/BaseStore (cross-thread)"
        "Vector DB (retrieval)"
```
*Notice the three branches. **Duration** (short vs long term) decides *which mechanism* you use — state+checkpointer vs `Store`. **Type** (semantic/episodic/procedural) decides *what you save and how you write it back*. **Location** (in-context vs external) is the physical reality underneath both: external storage is unlimited and cheap; the context window is tiny and expensive.*

A second view makes the **modern LangGraph mapping** explicit — this is the mental model to carry into the rest of the handbook:

```mermaid
flowchart TD
    subgraph STM["🟡 Short-Term Memory · scoped to ONE thread"]
        S1["Conversation state<br/>(messages)"]
        S2["Checkpointer<br/>MemorySaver / Postgres"]
        S1 -->|"persisted by"| S2
    end

    subgraph LTM["🟢 Long-Term Memory · shared ACROSS threads"]
        L1["Facts · preferences · events"]
        L2["Store / BaseStore<br/>(namespaced, optional vector search)"]
        L1 -->|"persisted by"| L2
    end

    KEY1["thread_id"] -.->|"keys"| STM
    KEY2["user_id / namespace"] -.->|"keys"| LTM

    STM -->|"both feed the prompt"| CTX["Context Window<br/>(assembled each call)"]
    LTM -->|"recall relevant items"| CTX
    CTX --> MODEL["🤖 LLM"]

    classDef stm fill:#fff3cd,stroke:#f57f17,color:#000
    classDef ltm fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef ctx fill:#e3f2fd,stroke:#1565c0,color:#000
    class S1,S2 stm
    class L1,L2 ltm
    class CTX,MODEL ctx
```
*Notice the two keys. **`thread_id`** identifies *a conversation* and is how the **checkpointer** restores short-term memory. **`user_id`** (used as a namespace) identifies *a person* and is how the **`Store`** retrieves long-term memory that should survive even a brand-new conversation. Confusing these two is the #1 memory bug.*

---

## 📚 Files in This Section

| # | File | What it covers | Level |
|---|------|----------------|-------|
| 01 | [Memory Systems Overview](./01-memory-systems-overview.md) | Why memory matters (LLMs are stateless), the cognitive-science taxonomy (working vs long-term; semantic / episodic / procedural), *where* memory physically lives (in-context vs external store), and the central constraint: a finite context window. | 🟢 |
| 02 | [Short-Term Memory](./02-short-term-memory.md) | Within-thread memory: message history, **trimming** (`trim_messages`) and **summarization** to fit the window, token budgeting, and how **LangGraph state + a checkpointer** (`thread_id`, `MemorySaver`) is the modern STM mechanism. | 🟡 |
| 03 | [Long-Term Memory](./03-long-term-memory.md) | Across-thread persistence: storing facts/preferences that survive sessions, the LangGraph **`Store`/`BaseStore`** API, namespaces, semantic search over memories, write-vs-read flows, and management strategies (when to write, dedup, decay). | 🟡 |
| 04 | [Conversation Memory](./04-conversation-memory.md) | Conversation-history patterns specifically: `RunnableWithMessageHistory`, `ChatMessageHistory` backends (in-memory, Redis, SQL), **buffer vs window vs summary** memory — and why LangGraph persistence is the recommended modern path. | 🟡 |
| 05 | [Retrieval Memory](./05-retrieval-memory.md) | Memory as **RAG over the user's own history**: store interactions/facts as embeddings and recall the relevant ones, dedup, **recency/importance** weighting, and reflection-style memory generation. Contrast with replaying full history. | 🟡 |
| 06 | [Context Engineering](./06-context-engineering.md) | The senior-engineer discipline of deciding **what goes into the context window** each call: assembling system prompt + instructions + retrieved knowledge + memories + tool results + conversation, ordering ("lost in the middle"), compression, token budgeting, and **write / select / compress / isolate** strategies. | 🔴 |

---

## 🛤️ Recommended Reading Order

```mermaid
flowchart TD
    A["01 · Memory Systems Overview<br/>The map & the vocabulary"] --> B["02 · Short-Term Memory<br/>State + checkpointer, fit the window"]
    A --> C["03 · Long-Term Memory<br/>Store/BaseStore across threads"]
    B --> D["04 · Conversation Memory<br/>History patterns, classic vs modern"]
    C --> E["05 · Retrieval Memory<br/>Memory = RAG over your past"]
    D --> F["06 · Context Engineering<br/>Tie RAG + memory + tools together"]
    E --> F

    F --> NEXT["▶ 06 · LangGraph Fundamentals<br/>▶ 07 · LangGraph Advanced (persistence)"]

    classDef intro fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef core fill:#fff3cd,stroke:#f57f17,color:#000
    classDef capstone fill:#f8d7da,stroke:#c62828,color:#000
    classDef next fill:#e3f2fd,stroke:#1565c0,color:#000
    class A intro
    class B,C,D,E core
    class F capstone
    class NEXT next
```
*Read **01 first** for the vocabulary. Then **02 and 03** are the two pillars (short-term via checkpointer, long-term via `Store`) — read both before moving on. **04 and 05** are deeper dives into conversation history and retrieval-based recall. **06 is the capstone** that unifies everything — read it last, because it assumes you know the pieces it is orchestrating.*

**Suggested approach:**
1. Read **01** even if you "know what memory is" — the *taxonomy* and the *statelessness framing* are used everywhere after.
2. Read **02 → 03** as a pair: short-term (`thread_id` + checkpointer) then long-term (`user_id` + `Store`). Internalize the two-keys diagram above.
3. **04** zooms into conversation history specifically and bridges the classic LangChain memory classes to the modern path.
4. **05** reframes long-term memory as retrieval — this is where "remember three weeks ago" actually becomes feasible.
5. **06** is the senior skill: given a finite window, decide what earns a seat. Re-read the taxonomy after finishing it.

---

## ✅ What You Should Be Able To Do After This Section

- Explain *why* an LLM has no memory and what your application must do to compensate.
- Classify any "remember this" requirement as short-term vs long-term, and semantic / episodic / procedural — and pick the right mechanism.
- Keep a long conversation inside the context window with **trimming** and **summarization**, and reason about a token budget.
- Use a **checkpointer** (`thread_id`) for thread memory and a **`Store`** (`user_id` namespace) for cross-thread memory — the modern LangGraph way.
- Wire the classic `RunnableWithMessageHistory` when you need it, and know when to graduate to LangGraph persistence.
- Build **retrieval memory** (RAG over history) with dedup and recency/importance weighting.
- **Engineer context** deliberately: assemble, order, compress, and budget the inputs to every model call.

---

## 🔗 Where This Leads

- **[Section 06 · LangGraph Fundamentals](../06-langgraph-fundamentals/)** — short-term memory *is* LangGraph state; see [state & reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) for how `add_messages` accumulates history.
- **[Section 07 · LangGraph Advanced](../07-langgraph-advanced/)** — the deep mechanics live here: [checkpointing](../07-langgraph-advanced/01-checkpointing.md), [persistence](../07-langgraph-advanced/02-persistence.md), and [memory architectures](../07-langgraph-advanced/03-memory-architectures.md). This section is the *concepts*; 07 is the *production plumbing*.
- **[Section 02 · RAG](../02-rag/)** — [retrieval memory](./05-retrieval-memory.md) reuses the entire RAG stack ([embeddings](../02-rag/01-embeddings.md), [vector stores](../02-rag/02-vector-stores.md), [retrievers](../02-rag/05-retrievers.md)), just pointed at the user's history instead of a document corpus.
- **[Section 05 · Reasoning Patterns](../05-reasoning-patterns/)** — [reflection](../05-reasoning-patterns/03-reflection.md) is how agents *generate* the memories worth keeping.
- **[LangGraph Cheatsheet](../cheatsheets/langgraph-cheatsheet.md)** — keep the checkpointer/store snippets handy.

> 🎯 **Section thesis:** Memory is not a model feature — it is an *application architecture*. You store state outside the model (threads via checkpointer, facts via `Store`, history via a vector index) and, on every call, you **engineer the context** by selecting and compressing exactly what the model needs to behave as if it remembers.
