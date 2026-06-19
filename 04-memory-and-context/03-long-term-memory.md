# Long-Term Memory

> **Level:** 🟡 Intermediate
> **Section:** 04-memory-and-context · **Prerequisites:** [01 · Memory Systems Overview](./01-memory-systems-overview.md), [02 · Short-Term Memory](./02-short-term-memory.md), [01 · Embeddings](../02-rag/01-embeddings.md)
> **You'll be able to:** persist facts, preferences, and events that survive across sessions using the LangGraph `Store`/`BaseStore`, retrieve them (including by semantic search), and design *when* to write, dedup, and decay memories.

## 📌 What You'll Learn
- What long-term (cross-thread) memory is and how it differs from short-term thread state.
- The LangGraph **`Store` / `BaseStore`** API: `put` / `get` / `search` / `delete`, **namespaces**, and items.
- How to wire a `Store` into a graph alongside a checkpointer, accessed via `runtime.store`.
- **Semantic search** over memories with an embedding index.
- Memory-management strategy: **when to write**, **deduplication**, and **decay/forgetting**.

---

## 🧠 Intuition First (Why This Exists)

Short-term memory dies with the conversation. Close the chat, open a new one tomorrow, and the thread's `messages` are gone (or at least scoped to a different `thread_id`). But some things *should* outlive any single conversation: your name, that you prefer Python, that you're allergic to peanuts, that last week you reported a billing bug. That durable, cross-conversation knowledge is **long-term memory.**

The human analogy: short-term memory is what you're holding in mind during a phone call; long-term memory is what you *still know about your friend* the next time they call — independent of any particular call. A good assistant feels personal precisely because it has long-term memory: it greets you correctly, respects your preferences, and recalls your history without you repeating yourself.

> 🧠 **The defining property:** long-term memory is **scoped to an entity (a user, an org, an assistant), not to a thread.** It is recalled into context *on demand*, in *any* conversation, as long as you look it up under the right namespace.

Why can't the checkpointer do this? Because a checkpointer is keyed by `thread_id` — it's a per-conversation tape. There is no `thread_id` that means "everything Alex has ever told me across all chats." For that you need a separate, *thread-independent* store keyed by *user*. That is exactly what LangGraph's `Store` provides.

A second reason long-term memory is its own thing: **size and selectivity.** Long-term memory can be huge (months of facts and events). You never load all of it into the window. You *recall a relevant slice* — often by semantic search — and inject just that. So long-term memory looks a lot like [RAG](../02-rag/06-rag-fundamentals.md), but the corpus is *the user's own history* rather than a document base. (We push that lens further in [05 · Retrieval Memory](./05-retrieval-memory.md).)

---

## 🏗️ Mental Model: Two Stores, Two Keys

A production memory-enabled graph compiles with **both** a checkpointer (short-term, `thread_id`) and a store (long-term, namespace). They are siblings, not substitutes.

```mermaid
flowchart TB
    subgraph APP["graph.compile(checkpointer=..., store=...)"]
        direction LR
        CP[("💾 Checkpointer<br/>SHORT-TERM<br/>key: thread_id")]
        ST[("🗄️ Store / BaseStore<br/>LONG-TERM<br/>key: namespace, e.g. (user_id,)")]
    end

    T1["Thread A<br/>(today)"] -.->|thread_id=A| CP
    T2["Thread B<br/>(tomorrow)"] -.->|thread_id=B| CP
    USER["👤 user_id = alex"] ==>|same namespace| ST

    ST -->|"recall in ANY thread"| BOTH["Both A and B can read<br/>Alex's long-term memories"]
    T1 --> BOTH
    T2 --> BOTH

    classDef cp fill:#fff3cd,stroke:#f57f17,color:#000
    classDef st fill:#d4f4dd,stroke:#2e7d32,color:#000
    class CP cp
    class ST st
```
*Notice the asymmetry. Threads A and B have **separate** short-term memories (different `thread_id`s in the checkpointer). But both can read the **same** long-term memories because they query the store under the **same namespace** (`alex`). That cross-thread reach is the entire point of the `Store`.*

The data model inside a `Store` is deliberately simple — think "namespaced JSON documents":

```mermaid
flowchart LR
    NS["Namespace (tuple)<br/>('memories', 'alex')"] --> K1["key: '8af2..'<br/>value: {data: 'Prefers Python'}"]
    NS --> K2["key: 'b13c..'<br/>value: {data: 'Works in fintech'}"]
    NS --> K3["key: 'c901..'<br/>value: {data: 'Allergic to peanuts'}"]

    NS2["('memories', 'sam')"] --> K4["key: '...'<br/>value: {data: 'Prefers Go'}"]

    classDef ns fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef item fill:#d4f4dd,stroke:#2e7d32,color:#000
    class NS,NS2 ns
    class K1,K2,K3,K4 item
```
*Notice: a **namespace** is a tuple (like a folder path) — usually `(category, user_id)`. Within it, each memory is a **key → value** pair, where the value is an arbitrary JSON-able dict. Two users live in different namespaces, so Alex's memories can never surface for Sam. This namespace boundary is your privacy/isolation guarantee.*

---

## ⚙️ How It Works

### The `BaseStore` contract

Every store (in-memory, Postgres, Redis, custom) implements the same small interface. Sync methods and their async (`a`-prefixed) counterparts:

| Method | What it does |
|---|---|
| `put(namespace, key, value, index=None)` | Store or overwrite one item (`value` is a dict) |
| `get(namespace, key)` | Fetch one item by key; returns an `Item` or `None` |
| `search(namespace_prefix, *, query=None, filter=None, limit=10)` | List/search items under a namespace; `query` enables **semantic** search |
| `delete(namespace, key)` | Remove one item |
| `list_namespaces(*, prefix=None, ...)` | Enumerate namespaces |

A returned `Item` has `.namespace`, `.key`, `.value` (your dict), plus `.created_at` / `.updated_at`. That's the whole API. Everything below is *policy* on top of it.

### Standalone usage (no graph)

```python
from langgraph.store.memory import InMemoryStore   # dev only; use a DB store in prod

store = InMemoryStore()
namespace = ("memories", "alex")     # (category, user_id)

# WRITE a memory
store.put(namespace, "fav-language", {"data": "User prefers Python"})
store.put(namespace, "field",        {"data": "User works in fintech"})

# READ one by key
item = store.get(namespace, "fav-language")
print(item.value)          # {'data': 'User prefers Python'}
print(item.updated_at)     # timestamp metadata, for free

# LIST everything under the namespace (no query → returns all)
for it in store.search(namespace):
    print(it.key, it.value)
```

> 💾 **Development vs production.** `InMemoryStore` lives in RAM and vanishes on restart — perfect for learning, useless for real users. In production use `PostgresStore` (vector search via `pgvector`), `RedisStore`, or another backed implementation. The API is identical; you just construct a different store and call `store.setup()` once.

### Wiring a `Store` into a graph

Compile with `store=...` (alongside the checkpointer), then access it inside any node via the `runtime`. The modern pattern uses `Runtime[Context]` to also carry the `user_id`:

```python
from dataclasses import dataclass
import uuid
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.runtime import Runtime
from langchain.chat_models import init_chat_model

model = init_chat_model("claude-sonnet-4-6")

@dataclass
class Context:
    user_id: str            # who we're talking to (drives the namespace)

def call_model(state: MessagesState, runtime: Runtime[Context]):
    user_id = runtime.context.user_id
    namespace = ("memories", user_id)
    store = runtime.store

    # 1) RECALL: pull memories relevant to the latest message.
    recalled = store.search(namespace, query=str(state["messages"][-1].content), limit=5)
    profile = "\n".join(f"- {m.value['data']}" for m in recalled)
    system = f"You are a helpful assistant.\nWhat you know about the user:\n{profile or '(nothing yet)'}"

    # 2) (Naive) WRITE: persist a fact if the user asks to be remembered.
    last = state["messages"][-1].content.lower()
    if "remember" in last:
        store.put(namespace, str(uuid.uuid4()), {"data": state["messages"][-1].content})

    response = model.invoke([{"role": "system", "content": system}, *state["messages"]])
    return {"messages": [response]}

builder = StateGraph(MessagesState, context_schema=Context)
builder.add_node(call_model)
builder.add_edge(START, "call_model")

graph = builder.compile(checkpointer=MemorySaver(), store=InMemoryStore())  # ← both!
```

Now the same user is recognized across *different* threads:

```python
# Thread 1 — teach it something
graph.invoke({"messages": "Please remember I prefer Python and work in fintech."},
             {"configurable": {"thread_id": "t1"}}, context=Context(user_id="alex"))

# Thread 2 — BRAND NEW conversation, same user → long-term recall works
out = graph.invoke({"messages": "What do you know about me?"},
                   {"configurable": {"thread_id": "t2"}}, context=Context(user_id="alex"))
print(out["messages"][-1].content)
# -> mentions Python + fintech, even though thread t2 never heard them.
```

> 🔎 Older examples inject the store as a node parameter (`def call_model(state, config, *, store: BaseStore)`) and read `user_id` from `config["configurable"]`. That still works; `Runtime[Context]` is the newer, typed accessor. Either is fine — pick one and be consistent.

### Read/write flow at a glance

```mermaid
sequenceDiagram
    autonumber
    participant U as User (thread t2)
    participant N as call_model node
    participant S as Store (ns = memories/alex)
    participant M as LLM
    U->>N: "What do you know about me?"
    N->>S: search(ns, query="what do you know about me", limit=5)
    S-->>N: [Prefers Python, Works in fintech, ...]
    N->>M: system(profile) + messages
    M-->>N: grounded answer
    N->>S: (optional) put(ns, key, {new fact}) if learned something
    N-->>U: response
    Note over S: Same ns is readable from ANY thread → cross-session memory
```
*Notice the **recall-before-generate** shape (steps 2–4): exactly like RAG, but the retrieval target is the user's own memories. The optional **write-after** (step 6) is how the store grows. Reads happen every turn; writes happen only when there's something worth persisting.*

### Semantic search over memories

Listing all of a user's memories doesn't scale once there are hundreds. Configure an **embedding index** so `search(query=...)` returns the *most relevant* memories by vector similarity — the same machinery as a [vector store](../02-rag/02-vector-stores.md), built into the `Store`.

```python
from langgraph.store.memory import InMemoryStore
from langchain.embeddings import init_embeddings

embeddings = init_embeddings("openai:text-embedding-3-small")  # 1536-dim

# index tells the store to embed memory values and enable semantic search.
store = InMemoryStore(index={"embed": embeddings, "dims": 1536, "fields": ["data"]})

ns = ("memories", "alex")
store.put(ns, "1", {"data": "User is vegetarian and dislikes spicy food"})
store.put(ns, "2", {"data": "User is training for a marathon"})
store.put(ns, "3", {"data": "User works as a data engineer"})

# Semantic recall: returns the marathon memory first, by MEANING not keywords.
hits = store.search(ns, query="any fitness goals I should know about?", limit=2)
for h in hits:
    print(round(h.score or 0, 3), h.value["data"])
```

`fields=["data"]` says *which value field(s) to embed*. `dims` must match your embedding model. In production (`PostgresStore` with `pgvector`) this is the same call — only the backend differs. For LangSmith deployments, you configure the index in `langgraph.json` instead of in code.

---

## 🧱 Memory-Management Strategy (the hard part)

The API is easy. The *policy* — what to remember and how to keep it clean — is where production systems live or die.

### When to write

You generally do **not** want to persist every utterance. Three common triggers:

```mermaid
flowchart TD
    EV["A conversation turn happens"] --> Q{"Worth remembering<br/>long-term?"}
    Q -->|"Explicit"| W1["User said 'remember…'<br/>→ write verbatim"]
    Q -->|"Extracted (hot path)"| W2["LLM detects a durable fact<br/>in this turn → write it"]
    Q -->|"Reflected (background)"| W3["After/between sessions, an LLM<br/>reviews the thread → writes a summary<br/>of key facts/events"]
    Q -->|"No"| SKIP["Don't store<br/>(ephemeral chit-chat)"]

    classDef w fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef s fill:#ffe0b2,stroke:#e65100,color:#000
    class W1,W2,W3 w
    class SKIP s
```
*Notice the three write modes. **Explicit** ("remember X") is trivial and high-precision. **Hot-path extraction** runs an LLM each turn to pull out durable facts — accurate but adds latency/cost to every message. **Background reflection** runs *off the critical path* (after a session, or on a schedule) to distill the conversation into memories — cheaper per turn and produces higher-quality, deduplicated memories. Reflection is covered more in [05 · Retrieval Memory](./05-retrieval-memory.md) and [Reflection](../05-reasoning-patterns/03-reflection.md).*

A clean way to do hot-path extraction is with structured output, so the model returns memories as data, not prose:

```python
from pydantic import BaseModel, Field

class Memory(BaseModel):
    fact: str = Field(description="A durable, self-contained fact about the user")

class Extracted(BaseModel):
    memories: list[Memory] = Field(default_factory=list,
        description="Durable facts worth remembering long-term; empty if none.")

extractor = model.with_structured_output(Extracted)

def extract_and_store(state, store, namespace):
    result = extractor.invoke(
        [{"role": "system", "content":
          "Extract ONLY durable facts/preferences worth remembering across sessions. "
          "Ignore ephemeral chit-chat. Return an empty list if nothing qualifies."}]
        + state["messages"]
    )
    for mem in result.memories:
        store.put(namespace, str(uuid.uuid4()), {"data": mem.fact})
```

### Deduplication

Naive writing produces duplicates ("likes Python", "prefers Python", "is a Python developer"). Strategies, cheapest first:
- **Stable keys for stable facts.** Use a deterministic key (e.g., `"profile:favorite_language"`) so a re-write *overwrites* instead of duplicating. Great for single-valued attributes.
- **Search-before-write.** Before inserting, `search` the namespace for a near-duplicate; if one exists, update it instead of adding.
- **LLM merge.** Periodically (in a reflection job) fetch a namespace, ask the model to merge/de-duplicate into a clean set, and rewrite.

```python
# Stable-key dedup for single-valued facts:
store.put(("profile", user_id), "favorite_language", {"data": "Python"})
# Later, a "corrected" preference simply overwrites — no duplicate:
store.put(("profile", user_id), "favorite_language", {"data": "Rust"})
```

### Decay / forgetting

Memory shouldn't grow forever, and stale facts mislead. Options:
- **Recency/importance scoring** at recall time: prefer recent or high-importance memories (detailed in [05](./05-retrieval-memory.md)).
- **TTL / pruning** of old, low-value episodic memories via `delete`.
- **Supersede on contradiction:** when a new fact contradicts an old one ("now prefers Rust"), update or delete the old.
- **Consolidation:** roll many episodic memories into one semantic summary, then delete the originals.

> ✅ Treat long-term memory like a small curated database, not a log. Quality of recall depends far more on *what you keep clean* than on *how much you store*.

---

## 💻 Code Example: a full personal-assistant memory loop

```python
# pip install -U langgraph langchain-openai langchain python-dotenv
from dotenv import load_dotenv; load_dotenv()
import uuid
from dataclasses import dataclass
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.runtime import Runtime
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

model = init_chat_model("claude-sonnet-4-6")
store = InMemoryStore(index={"embed": init_embeddings("openai:text-embedding-3-small"),
                             "dims": 1536, "fields": ["data"]})

@dataclass
class Context:
    user_id: str

def assistant(state: MessagesState, runtime: Runtime[Context]):
    ns = ("memories", runtime.context.user_id)
    s = runtime.store
    last = state["messages"][-1].content

    # Recall semantically relevant memories
    mems = s.search(ns, query=str(last), limit=5)
    known = "\n".join(f"- {m.value['data']}" for m in mems) or "(nothing yet)"
    sys = f"You are a personal assistant. Known facts about the user:\n{known}"

    reply = model.invoke([{"role": "system", "content": sys}, *state["messages"]])

    # Persist explicit "remember" requests with a deterministic-ish dedup check
    if "remember" in str(last).lower():
        # search-before-write dedup
        dupes = s.search(ns, query=str(last), limit=1)
        if not dupes or (dupes[0].score or 0) < 0.9:
            s.put(ns, str(uuid.uuid4()), {"data": str(last)})

    return {"messages": [reply]}

g = (StateGraph(MessagesState, context_schema=Context)
     .add_node(assistant))
g.add_edge(START, "assistant")
graph = g.compile(checkpointer=MemorySaver(), store=store)

ctx = Context(user_id="alex")
graph.invoke({"messages": "Remember I'm vegetarian."},
             {"configurable": {"thread_id": "a"}}, context=ctx)
graph.invoke({"messages": "Remember I'm training for a marathon."},
             {"configurable": {"thread_id": "a"}}, context=ctx)

# New thread, same user → recall persists across sessions
out = graph.invoke({"messages": "Suggest a dinner before my long run tomorrow."},
                   {"configurable": {"thread_id": "b"}}, context=ctx)
print(out["messages"][-1].content)   # vegetarian + endurance-aware suggestion
```

---

## 🌍 Real-World Connection

- **ChatGPT "Memory"** is a long-term **semantic** store: an extractor pulls durable facts ("user is learning Italian", "prefers concise answers") and prepends them to future system prompts — exactly the recall-before-generate loop above, namespaced per account.
- **An enterprise copilot** ([Project 07](../12-projects/07-enterprise-copilot.md)) namespaces memory by `org_id` *and* `user_id`: org-level procedural memory (compliance rules — written by app code, read-only to the agent to prevent prompt injection) plus per-user semantic memory (role, projects, preferences).
- **Coding agents** persist *procedural* memory ("this repo uses pnpm; run `make lint` before commit") as a self-updating instructions memory, so the agent gets better at *your* codebase over time without retraining.

---

## ✅ Best Practices
- **Compile with both a checkpointer and a store.** They cover different durations; you usually need both.
- **Namespace by entity** — `("memories", user_id)`, or `(org_id, user_id, category)`. This *is* your isolation boundary.
- **Recall a small, relevant slice each turn** (semantic `search` with a `limit`), never the whole namespace.
- **Be deliberate about writes.** Prefer explicit + background reflection over indiscriminate hot-path storage; dedup with stable keys or search-before-write.
- **Use a DB-backed store in production** (`PostgresStore`/`RedisStore`) and call `store.setup()` once.
- **Make org/policy memory read-only to the agent**; write it from application code to avoid prompt-injection tampering.

## ❌ Anti-Patterns
- **One global namespace for all users.** Catastrophic privacy leak — Alex's facts appear in Sam's prompts.
- **Storing the entire transcript as long-term memory.** That's a log, not memory; it bloats recall and costs. Distill it.
- **Never deduping.** Recall fills with redundant variants of the same fact and crowds the window.
- **Loading all memories into context.** Defeats the purpose of external storage; recall a relevant slice.
- **Relying on the checkpointer for cross-session facts.** Threads don't share `thread_id`s; use the `Store`.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| New session doesn't recall the user | Using only a checkpointer (thread-scoped) | Add a `Store`; recall by `user_id` namespace |
| User A sees user B's facts | Shared/missing namespace | Namespace by `user_id`; verify the key per call |
| `store.search(query=...)` returns nothing relevant | No embedding index configured | Construct store with `index={"embed":…,"dims":…,"fields":[…]}` |
| Recall is noisy / redundant | No deduplication | Stable keys, search-before-write, or periodic LLM merge |
| Memory lost on restart | `InMemoryStore` is RAM-only | Use `PostgresStore`/`RedisStore` + `setup()` |
| `dims` mismatch error | Index `dims` ≠ embedding model size | Match `dims` to the model (e.g., 1536 for `text-embedding-3-small`) |
| Agent "remembers" false facts an attacker injected | Writing memory from model output unchecked | Validate/extract via structured output; restrict policy writes to app code |

---

## 🛠️ Exercise / Mini-Challenge

1. **Prove cross-thread recall.** Using the full example, write a fact in `thread_id="a"`, then read it back in `thread_id="b"` with the *same* `user_id`. Then change `user_id` and confirm the memory disappears. Explain which key controls cross-thread vs cross-user behavior.

2. **Add an extractor.** Replace the naive `if "remember"` write with the `with_structured_output` extractor from the strategy section, so the agent silently persists durable facts it *infers* (not just ones explicitly flagged). Test with "I just moved to Berlin and I'm gluten-free" and confirm two clean memories appear.

3. **Implement dedup.** Insert "I love Python", "I prefer Python", and "Python is my favorite" across turns. First with random keys (observe 3 duplicates), then with a stable key `"profile:favorite_language"` (observe 1). Reflect on when stable keys vs search-before-write is the better dedup strategy.

---

## 🎯 Key Takeaways
- **Long-term memory is cross-thread and entity-scoped** — it survives sessions and is recalled in *any* conversation, keyed by a **namespace** (e.g., `user_id`), not a `thread_id`.
- The LangGraph **`Store`/`BaseStore`** provides a tiny, uniform API — `put/get/search/delete` over namespaced JSON items — backed by in-memory, Postgres, Redis, or custom stores.
- Wire it with `graph.compile(checkpointer=..., store=...)` and use it inside nodes via `runtime.store`; the typical shape is **recall-before-generate, write-after**.
- Configure an **embedding index** to make `search(query=...)` semantic — the same machinery as RAG, aimed at the user's history.
- The real work is **policy**: *when to write* (explicit / extracted / reflected), *deduplication* (stable keys, search-before-write, LLM merge), and *decay* (recency/importance, pruning, consolidation). Treat memory as a curated database, not a log.

## 🔗 Related Topics
- ◀ Prev: [02 · Short-Term Memory](./02-short-term-memory.md) — the thread-scoped counterpart.
- ▶ Next: [04 · Conversation Memory](./04-conversation-memory.md) — classic history patterns and the modern path.
- [05 · Retrieval Memory](./05-retrieval-memory.md) — episodic recall, recency/importance, reflection.
- [06 · Context Engineering](./06-context-engineering.md) — fitting recalled memories into the budget.
- [02 · Embeddings](../02-rag/01-embeddings.md) · [02 · Vector Stores](../02-rag/02-vector-stores.md) — the index under semantic memory.
- [07 · Memory Architectures](../07-langgraph-advanced/03-memory-architectures.md) · [07 · Persistence](../07-langgraph-advanced/02-persistence.md) — production store backends.

## 📚 Interview Notes / Further Reading
- **Q: "How does an agent remember a user across sessions?"** A long-term store (`BaseStore`) keyed by a namespace like `user_id`, queried (often semantically) at the start of each turn and written to when durable facts appear. The checkpointer can't do this because it's thread-scoped.
- **Q: "Checkpointer vs Store?"** Checkpointer = short-term, per-thread conversation state. Store = long-term, cross-thread, entity-scoped memory. Compile with both.
- **Q: "How do you decide what to remember?"** Explicit requests, hot-path LLM extraction, and background reflection — then dedup (stable keys / search-before-write) and decay (recency, pruning, consolidation).
- **Q: "How do you prevent one user's memory leaking to another?"** Namespacing — the namespace tuple (e.g., `(category, user_id)`) is the isolation boundary.
- Docs: [LangGraph stores / long-term memory](https://langchain-ai.github.io/langgraph/concepts/persistence/#memory-store) · [`BaseStore` reference](https://langchain-ai.github.io/langgraph/reference/store/).
