# Conversation Memory

> **Level:** 🟡 Intermediate
> **Section:** 04-memory-and-context · **Prerequisites:** [02 · Short-Term Memory](./02-short-term-memory.md), [03 · Prompts & Templates](../01-langchain-core/03-prompts-and-prompt-templates.md), [06 · Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** wire conversation history into a chain with `RunnableWithMessageHistory` and the classic memory classes, choose among buffer/window/summary strategies, and know when to graduate to LangGraph persistence.

## 📌 What You'll Learn
- The classic LangChain conversation-memory model: `ChatMessageHistory`, `RunnableWithMessageHistory`, and `session_id`.
- The three historical memory *strategies* — **buffer**, **window**, **summary** (and the hybrid) — and their trade-offs.
- History **backends**: in-memory, file, Redis, SQL/Postgres.
- Why these classic memory classes are largely **deprecated** in favor of LangGraph persistence — and exactly how the concepts map across.

---

## 🧠 Intuition First (Why This Exists)

[Short-term memory](./02-short-term-memory.md) showed *what* conversation memory is (re-sending the thread) and the *modern* mechanism (LangGraph state + checkpointer). This file zooms into the **conversation-history layer specifically** and covers the **classic LangChain memory API** you will absolutely encounter in existing codebases, tutorials, and interviews.

A bit of history makes the design click. Early LangChain (the `langchain` v0.0.x / `LLMChain` era) had a family of `Memory` objects — `ConversationBufferMemory`, `ConversationBufferWindowMemory`, `ConversationSummaryMemory`, `ConversationSummaryBufferMemory`, `ConversationTokenBufferMemory`, etc. You attached one to an `LLMChain` or `ConversationChain`, and it transparently read prior turns into the prompt and saved the new ones afterward. They were the *first* answer to statelessness.

Those classes were powerful but tangled: memory state lived inside the chain object, persistence was bolted on per-backend, and they predated the unified Runnable interface. The LangChain team introduced **`RunnableWithMessageHistory`** as the LCEL-native bridge — a wrapper that adds history to *any* Runnable — and has since pointed users toward **LangGraph persistence** as the recommended long-term direction.

> 🧠 **The throughline:** all of these — old `Memory` classes, `RunnableWithMessageHistory`, LangGraph checkpointers — solve the *same* problem (re-send the right history) at different levels of polish. Understanding the lineage lets you read any LangChain codebase and choose the right tool for new ones.

> ⚠️ **Status note.** The legacy `Conversation*Memory` classes and even `RunnableWithMessageHistory` are **deprecated / discouraged for new code** in modern LangChain. We teach them because you'll meet them in the wild and they crystallize the *strategies* (buffer/window/summary). For anything new, prefer LangGraph persistence — see [02 · Short-Term Memory](./02-short-term-memory.md) and the migration note at the end.

---

## 🏗️ Mental Model: A Wrapper That Loads-Before and Saves-After

Conversation memory, at every level of abstraction, is a wrapper around your core chain that does two things automatically: **load** the prior history into the prompt before the model runs, and **save** the new exchange afterward — all keyed by a session id.

```mermaid
flowchart LR
    IN["👤 {input}<br/>+ session_id"] --> LOAD["LOAD history<br/>for session_id"]
    LOAD --> PROMPT["Prompt:<br/>system + history + input"]
    PROMPT --> MODEL["🤖 Model"]
    MODEL --> SAVE["SAVE (input, output)<br/>to history[session_id]"]
    SAVE --> OUT["💬 output"]

    STORE[("📚 Message History store<br/>session_id → messages")]
    STORE -. read .-> LOAD
    SAVE -. write .-> STORE

    classDef store fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef step fill:#fff3cd,stroke:#f57f17,color:#000
    class STORE store
    class LOAD,PROMPT,MODEL,SAVE step
```
*Notice this is the **same load→run→save round-trip** as the LangGraph checkpointer diagram in [02](./02-short-term-memory.md) — `session_id` plays the role of `thread_id`, and the "Message History store" plays the role of the checkpointer. The mechanisms differ; the shape is identical.*

The key abstraction is **`BaseChatMessageHistory`**: an object that stores an ordered list of messages for one session and knows how to `add_messages` and be `clear`-ed. Swap its *implementation* (RAM, Redis, SQL) and you swap *where* history persists — without touching your chain.

---

## ⚙️ How It Works

### `ChatMessageHistory` — the storage object

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

history = InMemoryChatMessageHistory()
history.add_message(HumanMessage("Hi, I'm Alex."))
history.add_message(AIMessage("Hello Alex!"))
print(history.messages)   # [HumanMessage(...), AIMessage(...)]
```

This is just an ordered message list with persistence hooks. By itself it does nothing automatic — you'd have to call it manually. `RunnableWithMessageHistory` automates the load/save around a chain.

### `RunnableWithMessageHistory` — the LCEL bridge

You build a normal LCEL chain whose prompt has a `MessagesPlaceholder` for history, then wrap it. The wrapper injects history into that placeholder on the way in and appends the new turn on the way out, keyed by `session_id`.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise assistant."),
    MessagesPlaceholder("history"),     # ← prior turns get injected here
    ("human", "{input}"),
])
chain = prompt | model                   # an ordinary LCEL chain

# A factory that returns the history object for a given session id.
_store: dict[str, InMemoryChatMessageHistory] = {}
def get_history(session_id: str) -> InMemoryChatMessageHistory:
    return _store.setdefault(session_id, InMemoryChatMessageHistory())

with_memory = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",          # which input field is the user's message
    history_messages_key="history",      # which placeholder receives the history
)

cfg = {"configurable": {"session_id": "alex-1"}}   # ← like thread_id
print(with_memory.invoke({"input": "My name is Alex."}, cfg).content)
print(with_memory.invoke({"input": "What's my name?"}, cfg).content)
# -> "Your name is Alex."  History loaded/saved automatically per session_id.
```

The three moving parts: a **prompt with a `MessagesPlaceholder`**, a **`get_history(session_id)` factory**, and the **`session_id`** in config. Change the `session_id` and you get a separate conversation — exactly like `thread_id`.

### The three classic strategies (buffer / window / summary)

The legacy `Memory` classes are really three *policies* for how much history to keep — the same trim-vs-summarize tension from [02](./02-short-term-memory.md), named:

```mermaid
flowchart TD
    H["Conversation history"] --> B["🟦 Buffer<br/>Keep EVERYTHING verbatim<br/>ConversationBufferMemory"]
    H --> W["🟨 Window<br/>Keep last k turns<br/>ConversationBufferWindowMemory"]
    H --> S["🟩 Summary<br/>Replace old turns with an LLM summary<br/>ConversationSummaryMemory"]
    H --> SB["🟪 Summary+Buffer (hybrid)<br/>Summary of old + recent verbatim<br/>ConversationSummaryBufferMemory"]

    B --> Bx["Full fidelity · unbounded cost · overflows"]
    W --> Wx["Bounded & cheap · forgets older turns"]
    S --> Sx["Compact & long-range · lossy detail · extra LLM call"]
    SB --> SBx["Best of both · most common in practice"]

    classDef buf fill:#bbdefb,stroke:#0d47a1,color:#000
    classDef win fill:#fff3cd,stroke:#f57f17,color:#000
    classDef sum fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef hyb fill:#f3e5f5,stroke:#6a1b9a,color:#000
    class B,Bx buf
    class W,Wx win
    class S,Sx sum
    class SB,SBx hyb
```
*Notice these map one-to-one onto modern techniques: **buffer** = send full history (fine until it overflows), **window** = `trim_messages(strategy="last")`, **summary** = the summarization node from [02](./02-short-term-memory.md), **summary+buffer** = the recommended hybrid (summarize old, keep recent). The *names* are legacy; the *ideas* are evergreen.*

| Strategy | Legacy class | Modern equivalent | Keeps | Cost | Loses |
|---|---|---|---|---|---|
| **Buffer** | `ConversationBufferMemory` | Send full `messages` | All turns verbatim | Grows unbounded | Nothing — until it overflows |
| **Window** | `ConversationBufferWindowMemory(k=...)` | `trim_messages(strategy="last")` | Last *k* turns | Bounded, cheap | Anything older than *k* |
| **Token buffer** | `ConversationTokenBufferMemory` | `trim_messages(max_tokens=...)` | Last *N* tokens | Bounded by tokens | Older turns |
| **Summary** | `ConversationSummaryMemory` | Summarization node | A running summary | One LLM call/turn | Fine-grained detail |
| **Summary + buffer** | `ConversationSummaryBufferMemory` | Summarize old + keep recent | Summary + recent verbatim | Moderate | Detail in the summarized part |

> 💡 If you understand [02 · Short-Term Memory](./02-short-term-memory.md), you already understand these — they're the same trimming/summarization choices wearing 2022 names.

### Summary-memory compression loop

The summary strategy runs a small loop: when the buffer gets large, fold the older messages into a growing summary string and keep only that plus the most recent turns.

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant Mem as Summary memory
    participant Sum as Summarizer LLM
    participant Chat as Chat LLM
    U->>Mem: new turn
    Mem->>Mem: append to recent buffer
    alt buffer exceeds threshold
        Mem->>Sum: "Update running summary with these old turns"
        Sum-->>Mem: new running summary
        Mem->>Mem: drop summarized turns; keep summary + recent
    end
    Mem->>Chat: summary + recent turns + new turn
    Chat-->>U: response
```
*Notice the running summary is **incrementally updated**, not rebuilt from scratch each time — the summarizer is fed (old summary + newly-aged turns) and returns an updated summary. This keeps long conversations bounded while preserving a thread of the early context.*

### Backends: where history actually lives

`BaseChatMessageHistory` has many implementations, so you can persist conversations beyond process memory by swapping the factory's return type:

| Backend | Class (illustrative) | Use when |
|---|---|---|
| In-memory | `InMemoryChatMessageHistory` | Dev, tests, single-process demos |
| File | `FileChatMessageHistory` | Simple local persistence |
| Redis | `RedisChatMessageHistory` | Fast, distributed, TTL-friendly sessions |
| SQL / Postgres | `SQLChatMessageHistory` | Durable, queryable, relational systems |
| MongoDB, DynamoDB, … | community packages | Match your existing data store |

```python
# Swap RAM for Redis — only the factory changes; the chain is untouched.
# pip install -U langchain-redis  (community/partner package)
from langchain_redis import RedisChatMessageHistory

def get_history(session_id: str):
    return RedisChatMessageHistory(session_id, redis_url="redis://localhost:6379")

with_memory = RunnableWithMessageHistory(
    chain, get_history, input_messages_key="input", history_messages_key="history"
)
# Now conversations survive restarts and are shared across app instances.
```

That swap is the whole point of the `BaseChatMessageHistory` abstraction: **your chain code doesn't know or care where history is stored.**

---

## 💻 Code Examples

### Window memory via trimming inside the wrapper

To bound a `RunnableWithMessageHistory` chain, trim *inside* the chain before the model (the wrapper itself loads the full history; you decide how much to actually use):

```python
from langchain_core.messages.utils import trim_messages, count_tokens_approximately
from langchain_core.runnables import RunnableLambda

# Trim the injected history down to a token budget before the prompt uses it.
trimmer = trim_messages(strategy="last", token_counter=count_tokens_approximately,
                        max_tokens=1500, start_on="human", end_on=("human", "tool"))

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are concise."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

# Apply the trimmer to the history field as the dict flows into the prompt.
chain = (
    RunnableLambda(lambda x: {**x, "history": trimmer.invoke(x["history"])})
    | prompt | model
)
with_memory = RunnableWithMessageHistory(
    chain, get_history, input_messages_key="input", history_messages_key="history"
)
```

### The same conversation, the modern way (for contrast)

Here is the LangGraph equivalent of the basic example — no factory, no placeholder bookkeeping; the checkpointer handles it:

```python
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver

def call_model(state: MessagesState):
    return {"messages": model.invoke(state["messages"])}

graph = (StateGraph(MessagesState).add_node(call_model))
graph.add_edge(START, "call_model")
app = graph.compile(checkpointer=MemorySaver())

cfg = {"configurable": {"thread_id": "alex-1"}}   # thread_id ≈ session_id
app.invoke({"messages": "My name is Alex."}, cfg)
print(app.invoke({"messages": "What's my name?"}, cfg)["messages"][-1].content)
# Same result, less ceremony, and you also get checkpoint history, time-travel,
# human-in-the-loop, and a long-term Store for free (see 03 + section 07).
```

---

## 🌍 Real-World Connection

You'll see *both* styles in production:
- **Legacy services** built in 2022–2023 commonly use `RunnableWithMessageHistory` with a `RedisChatMessageHistory` keyed by `session_id` — a perfectly serviceable chat backend. If you join such a team, this is the code you'll read and maintain.
- **New services** lean on **LangGraph persistence** because conversation memory is rarely the *only* requirement — they also want durable resumable threads, human approval steps, time-travel debugging, and cross-session long-term memory. A checkpointer + `Store` delivers all of that under one model, which is why it's the recommended path (and why [Project 03 · AI Assistant](../12-projects/03-ai-assistant.md) is built on LangGraph, not `RunnableWithMessageHistory`).

The practical takeaway: **know the classic API well enough to maintain it, build new systems on LangGraph.**

---

## ✅ Best Practices
- **Use a `MessagesPlaceholder`**, not string concatenation, to inject history — it preserves roles and is provider-correct.
- **Always pass a stable `session_id`** per conversation; treat it like a primary key.
- **Bound history** even with `RunnableWithMessageHistory` (trim inside the chain) — the wrapper won't cap size for you.
- **Pick a persistent backend** (Redis/SQL) for anything beyond a demo; in-memory dies with the process and isn't shared across instances.
- **For new projects, default to LangGraph persistence** — you get conversation memory *plus* durability, long-term memory, and HITL in one model.

## ❌ Anti-Patterns
- **Building new systems on the deprecated `Conversation*Memory` classes.** Learn them to read old code; don't start there.
- **Forgetting to bound history**, then hitting context-overflow on long chats (buffer memory's classic failure).
- **Hand-concatenating history into a single string** — you lose role structure and confuse the model and tool-calling.
- **Reusing one `session_id` across users** — conversations bleed together.
- **Storing history only in RAM** in a multi-replica deployment — each replica has a *different* memory; users get inconsistent recall.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| History never appears in the prompt | Missing `MessagesPlaceholder` or wrong `history_messages_key` | Add the placeholder; match the key names exactly |
| `KeyError` on `input` | `input_messages_key` doesn't match your invoke dict | Align the key with the field you pass |
| Each request starts fresh | New/absent `session_id`, or in-memory store per request | Pass a stable `session_id`; use a shared backend |
| Long chats overflow the window | Buffer strategy with no bound | Trim inside the chain or switch to summary |
| Inconsistent memory across servers | In-memory history in a multi-replica app | Use Redis/SQL backend shared by all replicas |
| Deprecation warnings | Using legacy memory classes | Migrate to LangGraph persistence ([02](./02-short-term-memory.md)) |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build a session chatbot.** Implement the `RunnableWithMessageHistory` example with an in-memory store. Hold a 4-turn conversation under `session_id="A"`, then switch to `session_id="B"` and confirm it's a blank slate. Map each piece to its LangGraph equivalent (`session_id`→`thread_id`, history store→checkpointer).

2. **Swap the backend.** Change `get_history` to return a `FileChatMessageHistory` (or Redis if you have it running). Restart your script and confirm the conversation persists. Note that *not one line of the chain* changed — that's the `BaseChatMessageHistory` abstraction earning its keep.

3. **Implement summary memory by hand.** Add a step that, once history exceeds ~1500 tokens, summarizes the older messages and replaces them with a single system summary message before the prompt. Compare its behavior on a 30-turn chat against plain buffer memory (which will eventually overflow). Then re-read [02](./02-short-term-memory.md) and note you just rebuilt `ConversationSummaryBufferMemory`.

---

## 🎯 Key Takeaways
- Conversation memory is a **load-before / save-after wrapper** keyed by a session id — the same shape whether it's a legacy `Memory` class, `RunnableWithMessageHistory`, or a LangGraph checkpointer.
- **`RunnableWithMessageHistory`** adds history to any LCEL chain via a `MessagesPlaceholder`, a `get_history(session_id)` factory, and a `session_id` — the LCEL-native bridge from the old `Memory` classes.
- The classic strategies — **buffer / window / summary / summary+buffer** — map one-to-one onto modern **send-all / trim / summarize / hybrid**. Same ideas, legacy names.
- History **backends** (in-memory, file, Redis, SQL) are interchangeable behind `BaseChatMessageHistory`; pick a durable, shared one for production.
- The legacy classes are **deprecated for new code**; **LangGraph persistence is the recommended modern path** because it bundles conversation memory with durability, long-term memory, and human-in-the-loop.

## 🔗 Related Topics
- ◀ Prev: [03 · Long-Term Memory](./03-long-term-memory.md)
- ▶ Next: [05 · Retrieval Memory](./05-retrieval-memory.md) — recalling relevant history by similarity.
- [02 · Short-Term Memory](./02-short-term-memory.md) — the modern checkpointer-based mechanism this maps to.
- [03 · Prompts & Templates](../01-langchain-core/03-prompts-and-prompt-templates.md) — `MessagesPlaceholder` and prompt composition.
- [06 · Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md) — the Runnable interface `RunnableWithMessageHistory` wraps.
- [07 · Persistence](../07-langgraph-advanced/02-persistence.md) — production checkpointer backends and migration target.

## 📚 Interview Notes / Further Reading
- **Q: "How did LangChain handle conversation memory before LangGraph?"** With `Memory` classes (buffer/window/summary) attached to chains, later unified via `RunnableWithMessageHistory` (a `MessagesPlaceholder` + a `get_history(session_id)` factory).
- **Q: "Buffer vs window vs summary memory?"** Buffer keeps everything (overflows), window keeps last *k* (cheap, forgets), summary compresses old turns with an LLM (compact, lossy). The hybrid summary+buffer is most common.
- **Q: "Why move to LangGraph persistence?"** It delivers conversation memory *plus* durable/resumable threads, time-travel, human-in-the-loop, and a cross-thread long-term `Store` under one model — versus history-only and now-deprecated wrappers.
- **Q: "What does `BaseChatMessageHistory` give you?"** A swappable storage backend (RAM/Redis/SQL) behind a stable interface, so the chain is agnostic to where history lives.
- Docs: [`RunnableWithMessageHistory`](https://python.langchain.com/docs/how_to/message_history/) · [Migrating off memory classes](https://python.langchain.com/docs/versions/migrating_memory/).
