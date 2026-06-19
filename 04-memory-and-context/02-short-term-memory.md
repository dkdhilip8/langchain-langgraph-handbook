# Short-Term Memory

> **Level:** 🟡 Intermediate
> **Section:** 04-memory-and-context · **Prerequisites:** [01 · Memory Systems Overview](./01-memory-systems-overview.md), [02 · Chat Models](../01-langchain-core/02-chat-models.md), [05 · LangGraph Architecture](../00-foundations/05-langgraph-architecture.md)
> **You'll be able to:** keep a multi-turn conversation coherent *and* inside the context window using LangGraph state + a checkpointer, with trimming and summarization to manage the token budget.

## 📌 What You'll Learn
- What short-term (within-thread) memory *is* and why it's bounded by the context window.
- The **modern mechanism**: LangGraph **state + a checkpointer**, keyed by `thread_id` (`MemorySaver` and beyond).
- Two window-management strategies — **trimming** (`trim_messages`) and **summarization** — and when to use each.
- **Token budgeting**: counting tokens and deciding what to cut.
- How `add_messages` accumulates history and how to *prune* it safely with `RemoveMessage`.

---

## 🧠 Intuition First (Why This Exists)

Short-term memory is the conversation you're *currently* having. When you tell a friend "and then *he* said..." they know who "he" is because they were holding the last few sentences in mind. That's working memory: a small, recent buffer that makes the *current* exchange coherent.

For an LLM, short-term memory is **the message history of one thread, re-sent on every call.** We saw in [the overview](./01-memory-systems-overview.md) that the model is stateless, so "the conversation so far" only exists because the application keeps it and feeds it back. Short-term memory is the machinery for *keeping it well* — accumulating it, persisting it between calls, and crucially **trimming it so it fits.**

Why is fitting it the hard part? Because the context window is finite (say, 200K tokens) and three things happen as a chat grows:

1. **You eventually overflow** — the history exceeds the window and the call errors outright.
2. **Cost scales with history** — every turn re-sends *all* prior tokens; a 50-turn chat pays for the first turn 50 times.
3. **Quality degrades** — even within the limit, models get "distracted" by stale, off-topic content and lose accuracy. This is the *"lost in the middle"* effect ([more in 06](./06-context-engineering.md)).

> 🧠 **The tension that defines short-term memory:** the model needs enough history to stay coherent, but every token of history costs money, latency, and attention. Short-term memory management is the art of **keeping just enough, recently and relevantly, to fit the budget.**

Before LangGraph, developers solved this with the classic `ConversationBufferMemory` / `ConversationSummaryMemory` classes (covered in [04 · Conversation Memory](./04-conversation-memory.md) for completeness). The **modern, recommended approach** is LangGraph state + a checkpointer, which is what we focus on here.

---

## 🏗️ Mental Model: State Is the Buffer, the Checkpointer Is the Disk

Think of LangGraph **state** as RAM holding the current conversation, and the **checkpointer** as the disk that saves and restores that RAM between calls, indexed by `thread_id`.

```mermaid
flowchart LR
    IN["👤 New message"] --> G

    subgraph G["Compiled Graph (one invoke)"]
        direction TB
        LOAD["1 · Checkpointer LOADS<br/>state for this thread_id"]
        NODE["2 · Node reads state['messages']<br/>(full history) → calls model"]
        APPEND["3 · add_messages reducer<br/>APPENDS the new reply"]
        SAVE["4 · Checkpointer SAVES<br/>updated state"]
        LOAD --> NODE --> APPEND --> SAVE
    end

    SAVE --> OUT["💬 Reply"]
    CP[("💾 Checkpointer<br/>thread_id → messages")]
    CP -. load .-> LOAD
    SAVE -. persist .-> CP

    classDef store fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef step fill:#fff3cd,stroke:#f57f17,color:#000
    class CP store
    class LOAD,NODE,APPEND,SAVE step
```
*Notice the round-trip on every `invoke`: **load → run → append → save.** You never manage the history list yourself. The `thread_id` in the config is the index into the checkpointer; the `add_messages` reducer is what makes new messages *accumulate* rather than overwrite.*

The key insight: **`MessagesState` + `add_messages` gives you accumulation; the checkpointer gives you persistence.** Together they *are* short-term memory. Everything else in this file is about controlling the *size* of that accumulating list.

---

## ⚙️ How It Works

### The accumulation primitive: `add_messages`

LangGraph state for chat uses an `Annotated` list with the `add_messages` reducer. A reducer decides how a node's return value is *merged* into state. `add_messages` **appends** (and can update by id) instead of replacing — that's why history grows turn over turn. (Reducers are covered fully in [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md).)

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class ChatState(TypedDict):
    # The reducer makes returns APPEND to the list, not overwrite it.
    messages: Annotated[list[AnyMessage], add_messages]

# Shortcut: langgraph ships this exact shape as `MessagesState`.
from langgraph.graph import MessagesState  # equivalent to ChatState above
```

### The persistence primitive: the checkpointer + `thread_id`

A **checkpointer** snapshots state after every step and restores it at the start of the next `invoke` — keyed by `thread_id`. `MemorySaver` is the in-RAM checkpointer for development; production uses a database-backed one (see [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md)).

```python
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

def call_model(state: MessagesState):
    return {"messages": model.invoke(state["messages"])}

builder = StateGraph(MessagesState)
builder.add_node(call_model)
builder.add_edge(START, "call_model")

graph = builder.compile(checkpointer=MemorySaver())   # ← short-term memory enabled

cfg = {"configurable": {"thread_id": "conv-1"}}        # ← which conversation
graph.invoke({"messages": "Hi, I'm Alex and I love Python."}, cfg)
graph.invoke({"messages": "What language did I say I love?"}, cfg)
# -> "You said you love Python."  History restored across invokes.

# A DIFFERENT thread_id has its own, separate short-term memory:
graph.invoke({"messages": "What language do I love?"},
             {"configurable": {"thread_id": "conv-2"}})
# -> "I don't have that information yet."  Different thread = blank slate.
```

> 💾 In production, swap `MemorySaver()` for `PostgresSaver`/`SqliteSaver` so memory survives restarts. The interface is identical — only the storage backend changes. See [07 · Persistence](../07-langgraph-advanced/02-persistence.md).

### The problem: history grows without bound

Left alone, `messages` grows forever. Eventually you overflow the window, and well before that you're overpaying. We need to **bound the list before sending it to the model.** Two strategies:

```mermaid
flowchart TD
    HIST["Full thread history<br/>(grows every turn)"] --> Q{"How to fit<br/>the window?"}
    Q -->|"Keep recent, drop old"| TRIM["✂️ Trimming<br/>trim_messages(...)<br/>fast · lossy · cheap"]
    Q -->|"Compress old into a summary"| SUMM["📝 Summarization<br/>LLM summarizes old turns<br/>keeps gist · costs a call"]
    TRIM --> SEND["Bounded message list → model"]
    SUMM --> SEND

    classDef trim fill:#ffe0b2,stroke:#e65100,color:#000
    classDef summ fill:#d4f4dd,stroke:#2e7d32,color:#000
    class TRIM trim
    class SUMM summ
```
*Notice the trade-off. **Trimming** is a cheap mechanical cut — keep the last N tokens, discard the rest (information is *lost*). **Summarization** spends an extra LLM call to *compress* old turns into a paragraph (information is *condensed*, not lost — though detail blurs). Many production systems combine both: summarize old turns, then trim the summary+recent block to a hard cap.*

### Strategy A — Trimming with `trim_messages`

`trim_messages` keeps a window of messages within a token budget. The standard recipe for chat: keep the **last** messages, start on a `human` turn, and don't end mid-tool-call.

```python
from langchain_core.messages.utils import trim_messages, count_tokens_approximately

def call_model(state: MessagesState):
    trimmed = trim_messages(
        state["messages"],
        strategy="last",                       # keep the most RECENT messages
        token_counter=count_tokens_approximately,  # or pass the `model` for exact counts
        max_tokens=4000,                       # the budget for history
        start_on="human",                      # don't begin on an AI/tool message
        end_on=("human", "tool"),              # keep tool results paired with their calls
        include_system=True,                   # always retain the system message
    )
    return {"messages": model.invoke(trimmed)}
```

Key parameters:
- **`strategy="last"`** keeps the newest messages (the usual choice). `"first"` keeps the oldest.
- **`token_counter`** — use `count_tokens_approximately` for speed, or pass the chat `model` itself for provider-exact counts (slower; calls the tokenizer).
- **`start_on`/`end_on`** prevent malformed histories (e.g., an orphaned `ToolMessage` with no preceding tool call), which some providers reject.
- **`include_system=True`** pins your system prompt so it's never trimmed away.

> 🐛 **Trimming only affects what you *send*, not what's *stored*.** The checkpointer still holds the full history. That's usually what you want (you can summarize later), but if the stored thread itself is the problem, you must *prune* state — see `RemoveMessage` below.

### Strategy B — Summarization

When dropping old turns loses information you need ("earlier we agreed on the API schema"), compress instead. The idea: once history exceeds a threshold, ask an LLM to summarize the *older* messages into one block, keep the *recent* messages verbatim, and replace the old ones.

```python
from langchain_core.messages import SystemMessage, RemoveMessage
from langchain_core.messages.utils import count_tokens_approximately

SUMMARY_TRIGGER_TOKENS = 6000
KEEP_RECENT = 6  # keep the last N messages verbatim

def summarize_if_needed(state: MessagesState):
    msgs = state["messages"]
    if count_tokens_approximately(msgs) < SUMMARY_TRIGGER_TOKENS:
        return  # nothing to do; under budget

    # Split: older messages get summarized, recent ones stay verbatim.
    older, recent = msgs[:-KEEP_RECENT], msgs[-KEEP_RECENT:]

    summary = model.invoke(
        older + [SystemMessage(
            "Summarize the conversation above into a concise paragraph that preserves "
            "names, decisions, facts, and open questions. This summary will REPLACE the "
            "earlier turns, so retain anything needed to continue coherently."
        )]
    ).content

    # Rewrite state: delete the old messages, prepend the summary as a system note.
    # RemoveMessage(id=...) tells the add_messages reducer to DROP that message.
    return {"messages": (
        [RemoveMessage(id=m.id) for m in older]
        + [SystemMessage(f"Summary of earlier conversation: {summary}")]
    )}
```

`RemoveMessage` is how you *prune persisted state*: returning it makes the `add_messages` reducer delete those messages from the thread, so the checkpointer's stored history shrinks too. This is the durable counterpart to trimming.

> ✅ **Easiest path in modern LangChain:** if you're using a prebuilt agent (`create_agent`), drop in `SummarizationMiddleware(model=..., trigger=("tokens", 4000), keep=("messages", 20))` and it handles this loop for you. Build the manual version above when you need custom control.

### Putting it together: a window-managed chat loop

```mermaid
flowchart TD
    START0([User turn]) --> APPEND["Append to state (add_messages)"]
    APPEND --> CHECK{"history ><br/>token budget?"}
    CHECK -->|"no"| MODEL["Call model on full history"]
    CHECK -->|"yes, mildly"| TRIM["trim_messages → recent window"]
    CHECK -->|"yes, badly"| SUMM["Summarize old → RemoveMessage + summary"]
    TRIM --> MODEL
    SUMM --> MODEL
    MODEL --> SAVE["Checkpointer saves state"]
    SAVE --> END0([Reply])

    classDef warn fill:#ffe0b2,stroke:#e65100,color:#000
    classDef ok fill:#d4f4dd,stroke:#2e7d32,color:#000
    class TRIM warn
    class SUMM,MODEL ok
```
*Notice the two thresholds: a soft one (trim recent window) and a hard one (summarize + prune). Cheap trimming handles ordinary growth; expensive summarization kicks in only when you'd otherwise lose important older context.*

---

## 💻 Code Examples

### Full runnable example: checkpointer + trimming

```python
# pip install -U langchain-anthropic langgraph langchain-core python-dotenv
from dotenv import load_dotenv; load_dotenv()

from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages, count_tokens_approximately

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
SYSTEM = SystemMessage("You are a concise, friendly assistant.")

def call_model(state: MessagesState):
    # Always send the system message + a trimmed recent window.
    window = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=2000,
        start_on="human",
        end_on=("human", "tool"),
    )
    response = model.invoke([SYSTEM, *window])
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node(call_model)
builder.add_edge(START, "call_model")
graph = builder.compile(checkpointer=MemorySaver())

cfg = {"configurable": {"thread_id": "demo"}}
for turn in ["Hi, I'm Alex.", "I work in fintech.", "Recommend a Python web framework.",
             "Remind me — what's my name and field?"]:
    out = graph.invoke({"messages": turn}, cfg)
    print("AI:", out["messages"][-1].content)
# The last answer still recalls "Alex" + "fintech" because those recent turns
# fit inside the 2000-token window. Push the window smaller and watch it forget.
```

### Async + streaming (production flavor)

```python
async def call_model(state: MessagesState):
    window = trim_messages(state["messages"], strategy="last",
                           token_counter=count_tokens_approximately, max_tokens=2000,
                           start_on="human", end_on=("human", "tool"))
    return {"messages": [await model.ainvoke([SYSTEM, *window])]}

# Stream tokens to a UI while still persisting via the checkpointer:
async for chunk in graph.astream({"messages": "Tell me a short story."}, cfg,
                                 stream_mode="messages"):
    print(chunk, end="", flush=True)
```

### Inspecting and pruning stored state

```python
# What does the checkpointer actually hold for this thread?
snapshot = graph.get_state(cfg)
print(len(snapshot.values["messages"]), "messages stored")

# Prune persisted history (durable, unlike trimming) with RemoveMessage:
from langchain_core.messages import RemoveMessage
old = snapshot.values["messages"][:-4]            # everything but the last 4
graph.update_state(cfg, {"messages": [RemoveMessage(id=m.id) for m in old]})
print(len(graph.get_state(cfg).values["messages"]), "messages after prune")
```

---

## 🌍 Real-World Connection

A production chat assistant (e.g., [Project 03 · AI Assistant](../12-projects/03-ai-assistant.md)) almost always runs this exact pattern:

- **Per conversation:** a `thread_id` (often the chat/session id) backed by a `PostgresSaver`, so a user can close their laptop and resume the thread tomorrow.
- **Window management:** `trim_messages` to a budget on every turn for routine growth, plus a summarization step that fires when a conversation gets long (think: a 200-message support thread compressed to "Customer X reported issue Y on plan Z; we tried A, B; pending C").
- **Cost control:** because trimming/summarizing caps the input size, the cost per turn stops growing linearly with conversation length — the difference between a chatbot that's economical at turn 200 and one that isn't.

The OpenAI/Anthropic chat UIs you use daily do precisely this under the hood: a sliding window plus periodic summarization, persisted per conversation.

---

## ✅ Best Practices
- **Use a checkpointer + stable `thread_id`** as your default short-term memory. Don't hand-manage history lists.
- **Always pin the system message** (`include_system=True` or prepend it after trimming) so instructions survive.
- **Trim by *tokens*, not message count** — messages vary wildly in size; a token budget is what the window actually cares about.
- **Use `start_on`/`end_on`** to avoid orphaned tool messages that some providers reject.
- **Combine trim + summary:** cheap trimming for normal growth, summarization for long sessions to avoid losing early decisions.
- **In production, persist to a DB-backed checkpointer** so memory survives process restarts.

## ❌ Anti-Patterns
- **Sending the full unbounded history every turn.** It's fine until it isn't — then you get cost blowups and hard context-overflow errors.
- **Trimming by a fixed message count** (e.g., "last 10") regardless of size — ten long tool outputs can still blow the budget.
- **Summarizing on *every* turn.** That doubles your LLM calls; only summarize past a threshold.
- **Forgetting that trimming doesn't shrink stored state** — if the *stored* thread is huge, you must prune with `RemoveMessage`.
- **Reusing one `thread_id` for different users/conversations** — their histories will bleed together.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `context_length_exceeded` / 400 on long chats | History exceeds the window | Add `trim_messages` to a budget; summarize old turns |
| Model "forgets" mid-conversation | `max_tokens` too small, trimming away relevant turns | Raise the budget, or summarize instead of dropping |
| Provider rejects the request after a tool call | History trimmed to start/end on the wrong role | Set `start_on="human"`, `end_on=("human","tool")` |
| System instructions stop being followed | System message got trimmed out | `include_system=True` or always prepend it |
| Memory lost after server restart | `MemorySaver` is in-RAM only | Use `PostgresSaver`/`SqliteSaver` ([07](../07-langgraph-advanced/02-persistence.md)) |
| Costs grow linearly with chat length | No window management | Cap input with trimming/summarization |
| Two users see each other's history | Shared/duplicate `thread_id` | One `thread_id` per conversation |

---

## 🛠️ Exercise / Mini-Challenge

1. **Make it forget on purpose.** Take the full runnable example and set `max_tokens=80`. Re-run the four turns. The final "what's my name?" should now fail because "Alex" was trimmed out of the window. Then raise it back and confirm recall returns. *Lesson:* short-term memory is exactly "what fit in the window this call."

2. **Add summarization.** Insert a `summarize_if_needed` node *before* `call_model` (wire `START → summarize → call_model`). Lower `SUMMARY_TRIGGER_TOKENS` so it fires quickly, have a long chat, then `graph.get_state(cfg)` and confirm the old messages were replaced by a single summary `SystemMessage`. *Hint:* return `RemoveMessage(id=...)` for the messages you compress.

3. **Token budget math.** With a 200K-token window, a 2K-token system prompt, and 8K reserved for the model's reply, how many tokens are left for history? If your average turn is ~400 tokens, roughly how many recent turns fit? (This is the kind of estimate [context engineering](./06-context-engineering.md) formalizes.)

---

## 🎯 Key Takeaways
- **Short-term memory = LangGraph state (`MessagesState` + `add_messages`) persisted by a checkpointer, keyed by `thread_id`.** That's the modern, recommended mechanism.
- History grows without bound, so you must **fit it to the window**: **trim** (cheap, lossy) for normal growth, **summarize** (an LLM call, condensing) when you'd lose important older context.
- **Budget in tokens, not messages.** Use `trim_messages` with `start_on`/`end_on` and pin the system message.
- **Trimming changes only what you *send*; `RemoveMessage` changes what's *stored*.** Use the latter to durably prune a thread.
- A DB-backed checkpointer makes short-term memory survive restarts and lets users resume conversations.

## 🔗 Related Topics
- ◀ Prev: [01 · Memory Systems Overview](./01-memory-systems-overview.md)
- ▶ Next: [03 · Long-Term Memory](./03-long-term-memory.md) — cross-thread persistence with `Store`.
- [04 · Conversation Memory](./04-conversation-memory.md) — the classic buffer/window/summary memory classes this modernizes.
- [06 · Context Engineering](./06-context-engineering.md) — token budgeting across *all* context sources.
- [06 · State & Reducers](../06-langgraph-fundamentals/05-state-management-and-reducers.md) — how `add_messages` works.
- [07 · Checkpointing](../07-langgraph-advanced/01-checkpointing.md) · [07 · Persistence](../07-langgraph-advanced/02-persistence.md) — production checkpointer backends.

## 📚 Interview Notes / Further Reading
- **Q: "How do you stop a chatbot's context from growing forever?"** Trim to a token budget with `trim_messages`, and/or summarize older turns into a compact block; persist via a checkpointer so you can do both incrementally.
- **Q: "Trimming vs summarization?"** Trimming drops old messages (fast, lossy); summarization compresses them with an extra LLM call (preserves gist, costs a call). Combine them.
- **Q: "What's the role of `thread_id`?"** It's the key the checkpointer uses to load/save a specific conversation's state — it's what makes short-term memory *per-conversation*.
- **Q: "Does trimming delete history from storage?"** No — it only changes what you send to the model. Use `RemoveMessage` to prune persisted state.
- Docs: [Add & manage memory](https://langchain-ai.github.io/langgraph/how-tos/memory/add-memory/) · [`trim_messages`](https://python.langchain.com/docs/how_to/trim_messages/).
