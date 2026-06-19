# Memory Architectures

> **Level:** 🔴 Advanced
> **Section:** 07-langgraph-advanced · **Prerequisites:** [Checkpointing](./01-checkpointing.md), [Persistence](./02-persistence.md), [Long-Term Memory (concepts)](../04-memory-and-context/03-long-term-memory.md)
> **You'll be able to:** design a complete memory system for a graph app — short-term + long-term, namespaced per user, with memories written and retrieved from inside nodes.

## 📌 What You'll Learn

- How to combine the **checkpointer (short-term)** with the **`Store` (long-term)** into one coherent memory system.
- The three flavors of long-term memory: **semantic**, **episodic**, and **procedural**.
- **Namespacing** the Store per user/tenant so memories never collide.
- **Writing** memories from inside a node and **retrieving** relevant ones (including semantic search).
- A **reference memory architecture** you can adapt.

---

## 🧠 Intuition First (Why This Exists)

Humans have two memory systems. **Working memory** holds the current conversation ("we're debating where to eat"). **Long-term memory** holds durable knowledge that survives any single conversation ("Ada is vegetarian and hates cilantro"). A good assistant needs both — and crucially, it needs to *move* facts from the first into the second so it doesn't relearn them every session.

LangGraph mirrors this exactly:

```mermaid
flowchart LR
    subgraph Human
        WM["Working memory<br/>(this conversation)"]
        LTM["Long-term memory<br/>(who you are)"]
    end
    subgraph LangGraph
        CP["Checkpointer<br/>(thread state)"]
        ST["Store<br/>(BaseStore)"]
    end
    WM -. analogous .-> CP
    LTM -. analogous .-> ST
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class WM,LTM,CP,ST a
```

*Notice: the checkpointer is automatic and per-thread; the Store is something **you write to and read from deliberately, inside nodes**.* See [04 · Memory & Context](../04-memory-and-context/) for the conceptual foundations; this lesson is the LangGraph implementation.

---

## 🏗️ Mental Model: Combined Memory Architecture

```mermaid
flowchart TB
    User["👤 User turn"] --> G["Graph (one thread)"]

    subgraph SHORT["Short-term — Checkpointer (per thread_id)"]
        MSGS["messages + scratchpad<br/>(auto-saved each super-step)"]
    end

    subgraph LONG["Long-term — Store (cross-thread, per user)"]
        SEM["Semantic<br/>facts & preferences"]
        EPI["Episodic<br/>past interactions / examples"]
        PROC["Procedural<br/>learned instructions / rules"]
    end

    G <--> MSGS
    G -->|"recall relevant memories"| LONG
    G -->|"write new memories"| LONG
    LONG -->|"inject into prompt"| G

    classDef short fill:#fff3cd,stroke:#f57f17,color:#000
    classDef long fill:#d4f4dd,stroke:#2e7d32,color:#000
    class MSGS short
    class SEM,EPI,PROC long
```

*The graph reads short-term state for free (checkpointer), and explicitly pulls relevant long-term memories into the prompt and writes new ones back.*

### The three flavors of long-term memory

| Type | Question it answers | Example | Typical write trigger |
|---|---|---|---|
| **Semantic** | *What do I know?* | "User is vegetarian", "Company HQ is Berlin" | extracted facts from conversation |
| **Episodic** | *What happened / good examples?* | "Last time, the user preferred concise answers"; few-shot success cases | after a notable interaction |
| **Procedural** | *How should I behave?* | "Always cite sources"; refined system prompt/rules | reflection on feedback |

---

## ⚙️ How It Works

### The Store API

The Store is a key-value store with **namespaces** (a tuple) + **keys**, optional **semantic search** via embeddings, and TTLs.

```python
from langgraph.store.memory import InMemoryStore       # dev/tests
# from langgraph.store.postgres import PostgresStore    # production

store = InMemoryStore()

ns = ("user-42", "memories")          # namespace: tuple → isolates this user
store.put(ns, "fav-food", {"text": "vegetarian; dislikes cilantro"})
item = store.get(ns, "fav-food")
print(item.value)                      # {"text": "vegetarian; dislikes cilantro"}

# List/search within the namespace
for it in store.search(ns):            # all items in namespace
    print(it.key, it.value)
```

#### Semantic search (recall by meaning, not exact key)

```python
from langgraph.store.memory import InMemoryStore
from langchain_openai import OpenAIEmbeddings

# Index config makes the store embed item values for similarity search.
store = InMemoryStore(
    index={"embed": OpenAIEmbeddings(model="text-embedding-3-small"),
           "dims": 1536}
)
ns = ("user-42", "memories")
store.put(ns, "m1", {"text": "User is vegetarian and dislikes cilantro."})
store.put(ns, "m2", {"text": "User lives in Berlin and prefers metric units."})

# Natural-language recall — returns the most relevant memories:
hits = store.search(ns, query="What dietary restrictions does the user have?", limit=3)
for h in hits:
    print(h.value["text"])             # -> vegetarian/cilantro memory ranks first
```

> On **LangGraph Platform**, every deployment ships a DB-backed `BaseStore`; you enable semantic search by adding an `index` block (embed model + dims + fields) in `langgraph.json`.

### Accessing the Store inside a node

When you compile with `store=...`, LangGraph **injects** it into nodes. Declare a `store: BaseStore` parameter (and `config` for the user id) and LangGraph supplies it.

```mermaid
sequenceDiagram
    participant U as User
    participant R as recall_node
    participant LLM
    participant W as write_memory_node
    participant S as Store

    U->>R: new message ("what should I cook?")
    R->>S: search(ns, query=message)
    S-->>R: relevant memories (vegetarian, ...)
    R->>LLM: prompt + memories + message
    LLM-->>R: answer (a veggie recipe)
    R->>W: (state flows on)
    W->>LLM: extract new durable facts?
    LLM-->>W: {"text": "user wants quick weeknight meals"}
    W->>S: put(ns, key, fact)
```

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def _ns(config: RunnableConfig) -> tuple:
    # Namespace memories per user so tenants never collide.
    user_id = config["configurable"]["user_id"]
    return (user_id, "memories")

def recall_and_answer(state: State, config: RunnableConfig, *, store: BaseStore) -> dict:
    last = state["messages"][-1].content
    # 1) Retrieve relevant long-term memories by meaning
    memories = store.search(_ns(config), query=last, limit=5)
    memo = "\n".join(f"- {m.value['text']}" for m in memories) or "(none yet)"
    # 2) Inject them as context
    sys = SystemMessage(content=f"Known facts about the user:\n{memo}")
    answer = model.invoke([sys, *state["messages"]])
    return {"messages": [answer]}

def write_memory(state: State, config: RunnableConfig, *, store: BaseStore) -> dict:
    # 3) Extract a durable fact and persist it (id-keyed so it upserts).
    import uuid
    convo = state["messages"][-2:]
    extract = model.invoke(
        [SystemMessage(content="Extract ONE durable fact about the user, or reply NONE."), *convo]
    ).content.strip()
    if extract and extract.upper() != "NONE":
        store.put(_ns(config), str(uuid.uuid4()), {"text": extract})
    return {}

builder = StateGraph(State)
builder.add_node("recall_and_answer", recall_and_answer)
builder.add_node("write_memory", write_memory)
builder.add_edge(START, "recall_and_answer")
builder.add_edge("recall_and_answer", "write_memory")
builder.add_edge("write_memory", END)

graph = builder.compile(
    checkpointer=MemorySaver(),                              # short-term
    store=InMemoryStore(index={"embed": "openai:text-embedding-3-small", "dims": 1536}),  # long-term
)

cfg = {"configurable": {"thread_id": "sess-1", "user_id": "user-42"}}
# Note: thread_id scopes the conversation; user_id scopes long-term memory.
```

*The key insight: `thread_id` and `user_id` are **different axes**. A user has many threads (conversations) but **one** long-term memory namespace shared across all of them.*

### Per-user namespace layout

```mermaid
flowchart TD
    subgraph Store
        subgraph U42["namespace root: user-42"]
            N1["('user-42','memories')<br/>semantic facts"]
            N2["('user-42','episodes')<br/>past interactions"]
            N3["('user-42','rules')<br/>procedural prefs"]
        end
        subgraph U99["namespace root: user-99"]
            M1["('user-99','memories')"]
        end
    end
    T1["thread sess-1"] -.shares.-> U42
    T2["thread sess-2"] -.shares.-> U42
    T3["thread sess-1"] -.-> U99
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#000
    class N1,N2,N3,M1,T1,T2,T3 a
```

*Notice: two different threads of the same user **share** the long-term namespace — that's how the assistant remembers "Ada is vegetarian" in a brand-new conversation.*

---

## 🌍 Real-World Connection

A coaching assistant keeps each session as a thread (short-term: the back-and-forth). After each session, a `write_memory` node distills durable facts — goals, blockers, preferred tone — into the user's long-term namespace as **semantic** memories, logs the session summary as an **episodic** memory, and, if the user gives feedback like "be more direct," updates a **procedural** rule. Next week, in a fresh thread, the `recall` node semantically searches those namespaces, injects the most relevant ones, and the coach picks up as if it never forgot — across months and dozens of conversations.

## ✅ Best Practices

- **Two axes, two keys:** `thread_id` for the conversation, a stable `user_id` (namespace) for long-term memory.
- **Write memories deliberately** in a dedicated node — usually after answering — and **upsert by id** to avoid duplicates.
- **Retrieve by relevance** (semantic search) and inject only the top-k into the prompt; don't dump the whole store.
- **Separate the three memory types** into distinct namespaces (`memories`, `episodes`, `rules`).
- **Set TTLs / consolidation** so the store doesn't accumulate stale or contradictory facts; periodically dedupe/summarize.
- **Keep memory writes cheap and safe** — extraction is itself an LLM call; gate it (only when something new is learned).

## ❌ Anti-Patterns

- ❌ Storing long-term facts **in the checkpointer** (they vanish when the thread is pruned and don't cross sessions).
- ❌ A **single global namespace** for all users — privacy leak and noisy recall.
- ❌ **Injecting the entire store** into every prompt — cost and distraction; use search + top-k.
- ❌ Writing a new memory **every turn** without dedup — the store fills with near-duplicates.
- ❌ Treating episodic logs as semantic facts — keep them separate so recall stays precise.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Memories don't persist across conversations | Stored in checkpointer, not Store; or namespace keyed by `thread_id` | Use the Store, namespace by `user_id` |
| `store` is `None` in node | Compiled without `store=...`, or didn't declare the param | Compile with `store=`, add `*, store: BaseStore` |
| Semantic search returns nothing | No `index` config / no embeddings | Configure `index={"embed":..., "dims":...}` |
| Recall pulls irrelevant memories | Searching the whole store, wrong namespace | Search the right namespace; lower `limit`; better query |
| Store grows with duplicates | New key every write | Upsert by stable id; dedupe/consolidate periodically |
| Cross-user contamination | Shared namespace | Namespace `(user_id, ...)` and authorize at app layer |

## 🛠️ Exercise / Mini-Challenge

1. **Build it.** Implement the `recall_and_answer` → `write_memory` graph above with an `InMemoryStore` (with an embedding index). In thread `s1`, tell it "I'm vegetarian." In a *new* thread `s2` (same `user_id`), ask "what should I cook?" Confirm it recalls the restriction.
2. **Three types.** Add separate namespaces for `episodes` and `rules`. After a session, log a one-line summary (episodic) and, if the user says "be concise," store a rule (procedural). Inject the rule into the system prompt next time.
3. **Dedup.** Modify `write_memory` to search for a similar existing memory before writing; update instead of inserting a duplicate.
4. **Isolation.** Show that `user-42` and `user-99` never see each other's memories.

## 🎯 Key Takeaways

- A complete memory system = **checkpointer (short-term, per thread)** + **Store (long-term, per user)**.
- Long-term memory comes in **semantic / episodic / procedural** flavors — keep them in separate namespaces.
- The Store is accessed **inside nodes** (inject `store: BaseStore`); you **write** and **retrieve** memories explicitly.
- **Namespace by `user_id`** so a user's memories follow them across all their threads, and tenants stay isolated.
- **Retrieve by relevance** (semantic search, top-k) and **write deliberately** (upsert, dedupe) — don't dump or duplicate.

## 🔗 Related Topics

- ⬅️ [02 · Persistence](./02-persistence.md) — the Store backends and retention.
- 🧠 [04 · Memory & Context (section)](../04-memory-and-context/) — conceptual memory background.
- 🧩 [Long-Term Memory](../04-memory-and-context/03-long-term-memory.md) · [Retrieval Memory](../04-memory-and-context/05-retrieval-memory.md)
- 🔁 [07 · Reflection Loops](./07-reflection-loops.md) — how procedural memory gets refined.
- 🏭 [12 · Production Graph Architectures](./12-production-graph-architectures.md) — where memory fits in a full system.

## 📚 Interview Notes / Further Reading

- **"Difference between checkpointer and Store?"** Checkpointer = thread-scoped working state (automatic); Store = cross-thread, per-user durable memory (explicit reads/writes in nodes).
- **"How do you implement long-term memory?"** Namespace a `BaseStore` per user, write extracted facts in a node, retrieve relevant ones via semantic search, inject into the prompt.
- **"Semantic vs episodic vs procedural memory?"** Facts you know / things that happened / how you should behave.
- Docs: [Memory](https://docs.langchain.com/oss/python/langgraph/memory), [Persistence (Store)](https://docs.langchain.com/oss/python/langgraph/persistence), [Semantic search](https://docs.langchain.com/langsmith/semantic-search).
