# Memory Systems Overview

> **Level:** 🟢 Beginner
> **Section:** 04-memory-and-context · **Prerequisites:** [00 · LLM Application Fundamentals](../00-foundations/01-llm-application-fundamentals.md), [01 · Chat Models](../01-langchain-core/02-chat-models.md)
> **You'll be able to:** explain *why* LLMs need external memory, classify any memory requirement using a cognitive-science taxonomy, and decide *where* a given memory should physically live.

## 📌 What You'll Learn
- Why an LLM is **stateless**, and what that forces your application to do.
- A taxonomy of memory borrowed from cognitive science: **working/short-term vs long-term**, and **semantic vs episodic vs procedural**.
- *Where* memory physically lives: **in-context** (inside the prompt) vs an **external store**.
- The central constraint that governs everything: the **context window is finite, expensive, and lossy** at the edges.
- How this taxonomy maps onto concrete LangChain/LangGraph mechanisms you'll use in the rest of the section.

---

## 🧠 Intuition First (Why This Exists)

Imagine hiring a brilliant consultant with **total amnesia**. Every morning they walk in knowing everything about the world — physics, law, your programming language — but **nothing about you, your company, or what you discussed yesterday.** To get useful work, you hand them a single sheet of paper each morning summarizing who you are and where you left off. They read it, do excellent work for the day, and then forget all of it overnight. Tomorrow you write a *new* sheet.

That consultant is an LLM. The sheet of paper is the **context window**. "Memory," for an LLM application, is the entire system of *deciding what to write on that sheet each day* and *where to keep the notes you draw from.*

This is not a metaphor that *mostly* holds — it is **literally how the technology works**. A chat model is a pure function:

```
output_text = model(input_tokens)
```

It has **no internal state that persists between calls.** When ChatGPT "remembers" your name from earlier in the conversation, it is *not* because the model stored it. It is because the application **re-sent the entire prior conversation** as part of the input on the next call. Take that prior conversation out of the input, and the "memory" vanishes instantly.

> 🧠 **The core realization:** there is no hidden brain. Every memory you observe is your application *re-assembling context and feeding it back in.* Memory is an **application architecture**, not a model capability. This is the single idea that the whole section is built on.

Once you internalize that, the engineering questions become obvious:
- What do we keep? (Everything? Just the last 10 turns? A summary?)
- Where do we keep it between calls? (In RAM? A database? A vector index?)
- How much of it fits on the "sheet of paper," and what do we cut when it overflows?

The rest of this section answers those questions. This file builds the **map and the vocabulary**.

---

## 🏗️ Mental Model: The Stateless Core + External Memory

Here is the architecture every memory-capable LLM app shares, no matter how fancy. A stateless model sits in the middle. Around it, your application maintains memory in external stores and, *on each call*, assembles a context window from those stores plus the new input.

```mermaid
flowchart LR
    U["👤 User turn"] --> ASM["Context Assembler<br/>(your app)"]

    subgraph EXT["External Memory (persists between calls)"]
        direction TB
        H["Conversation history<br/>(this thread)"]
        F["Facts & preferences<br/>(this user)"]
        V["Vector index<br/>(past interactions)"]
    end

    EXT -->|"read relevant slices"| ASM
    ASM -->|"assembled prompt<br/>(fits the window)"| M["🤖 Stateless LLM<br/>output = f(input)"]
    M -->|"response"| U
    M -.->|"write new memories"| EXT

    classDef store fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef model fill:#fff3cd,stroke:#f57f17,color:#000
    classDef app fill:#e3f2fd,stroke:#1565c0,color:#000
    class H,F,V store
    class M model
    class ASM,U app
```
*Notice the two arrows touching the model: a **solid read path** (memory flows *in* as context) and a **dotted write path** (new memories flow *out* to storage). The model itself is just `output = f(input)` — completely stateless. All the intelligence about *what to remember* lives in the app, not the model.*

Two questions define every memory design, and they are **independent**:

1. **How long must this survive?** → *short-term* (this conversation) vs *long-term* (forever, across conversations).
2. **What kind of knowledge is it?** → *semantic* (facts), *episodic* (events), *procedural* (how-to / behavior).

We'll take each axis in turn.

---

## ⚙️ How It Works

### Axis 1 — Duration: Short-Term vs Long-Term

Cognitive scientists distinguish **working memory** (the handful of things you're actively holding in mind right now — a phone number you just heard) from **long-term memory** (everything you know that isn't currently active — your childhood address). LLM applications mirror this split exactly.

```mermaid
flowchart TD
    Q{"How long must<br/>this information last?"}
    Q -->|"Only within<br/>this conversation"| STM["🟡 Short-Term / Working Memory<br/><br/>• The message history of one thread<br/>• Lives in LangGraph <b>state</b><br/>• Persisted by a <b>checkpointer</b> keyed by <b>thread_id</b><br/>• Bounded by the context window"]
    Q -->|"Across conversations,<br/>indefinitely"| LTM["🟢 Long-Term / Persistent Memory<br/><br/>• Facts, preferences, past events<br/>• Lives in a <b>Store / BaseStore</b><br/>• Keyed by a <b>namespace</b> (e.g. user_id)<br/>• Recalled into context on demand"]

    classDef stm fill:#fff3cd,stroke:#f57f17,color:#000
    classDef ltm fill:#d4f4dd,stroke:#2e7d32,color:#000
    class STM stm
    class LTM ltm
```
*Notice the keys. **Short-term memory is keyed by `thread_id`** — it answers "what did *this conversation* contain?" **Long-term memory is keyed by a namespace such as `user_id`** — it answers "what do I know about *this person*, regardless of which conversation we're in?" Picking the wrong key is the most common memory bug in production.*

| | Short-Term (Working) | Long-Term (Persistent) |
|---|---|---|
| **Scope** | One thread / session | Across all threads, forever |
| **Question it answers** | "What have *we* said so far?" | "What do I know about this *user/world*?" |
| **LangGraph mechanism** | State + **checkpointer** | **`Store` / `BaseStore`** |
| **Key** | `thread_id` | namespace (e.g. `("memories", user_id)`) |
| **Size pressure** | High — competes for the context window | Low — DB-sized; you only *recall* slices |
| **Covered in** | [02 · Short-Term Memory](./02-short-term-memory.md) | [03 · Long-Term Memory](./03-long-term-memory.md) |

A concrete example. A user says, *"Call me Alex and I prefer Python."* Then, twenty turns later in the same chat, *"What did I ask you to call me?"* — that's **short-term**: the answer is in this thread's history. But if they close the app, come back tomorrow in a brand-new conversation, and you *still* greet them as Alex and default to Python — that's **long-term**: the preference outlived the thread because you wrote it to a `Store`.

### Axis 2 — Type: Semantic, Episodic, Procedural

Long-term memory is not monolithic. Cognitive science splits it into three kinds, and the distinction is genuinely useful for deciding *what to store and how to write it back into context.*

```mermaid
flowchart LR
    LTM["Long-Term Memory"] --> SEM["📘 Semantic<br/><i>Facts</i>"]
    LTM --> EPI["📅 Episodic<br/><i>Events</i>"]
    LTM --> PRO["🛠️ Procedural<br/><i>How-to / behavior</i>"]

    SEM --> SEMx["'User's name is Alex'<br/>'Prefers Python'<br/>'Works in fintech'"]
    EPI --> EPIx["'On Jun 3 we debugged<br/>a Redis timeout together'<br/>'Last order was #4471'"]
    PRO --> PROx["System prompt<br/>Few-shot examples<br/>'Always answer in metric units'"]

    classDef sem fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef epi fill:#f3e5f5,stroke:#6a1b9a,color:#000
    classDef pro fill:#fff3cd,stroke:#f57f17,color:#000
    class SEM,SEMx sem
    class EPI,EPIx epi
    class PRO,PROx pro
```
*Notice how each type is recalled differently. **Semantic** memory is usually injected as a compact "user profile" block. **Episodic** memory is retrieved by similarity ("have we discussed this before?") and is the natural fit for [retrieval memory](./05-retrieval-memory.md). **Procedural** memory mostly lives in the system prompt and is updated rarely — it shapes *behavior*, not knowledge.*

| Type | What it stores | Human analogy | Where it ends up in the prompt | Typical mechanism |
|---|---|---|---|---|
| **Semantic** | Facts, preferences, profile | "I know Paris is in France" | A compact profile block in the system message | `Store` keyed by user; write on extraction |
| **Episodic** | Specific past events/interactions | "I remember my graduation" | Retrieved snippets relevant to *now* | Vector index over interactions (see [05](./05-retrieval-memory.md)) |
| **Procedural** | How to behave / do tasks | "I know how to ride a bike" | Instructions, rules, few-shot examples | System prompt; occasionally a self-updating "instructions" memory |

You don't need to over-formalize this in code — but the categories sharpen design decisions. "Remember the user likes Python" is *semantic* (store as a fact). "Remember we fixed their bug last Tuesday" is *episodic* (store the interaction, retrieve by relevance). "Always reply tersely" is *procedural* (bake it into the system prompt).

### Axis 3 — Location: In-Context vs External Store

The third lens is purely physical: **where do the bytes sit?** There are only two answers, and the trade-off between them is the engine that drives all of context engineering.

```mermaid
flowchart TB
    subgraph IC["🟠 In-Context — inside the prompt"]
        direction TB
        IC1["The model can use it <b>directly</b>, with full attention"]
        IC2["But: costs tokens every call · finite window · re-sent each time"]
    end
    subgraph ES["🔵 External Store — outside the model"]
        direction TB
        ES1["Effectively <b>unlimited</b> & cheap to keep"]
        ES2["But: invisible to the model until you <b>retrieve</b> it into context"]
    end
    IC -->|"overflow → move to"| ES
    ES -->|"recall relevant slice → load into"| IC

    classDef ic fill:#ffe0b2,stroke:#e65100,color:#000
    classDef es fill:#bbdefb,stroke:#0d47a1,color:#000
    class IC,IC1,IC2 ic
    class ES,ES1,ES2 es
```
*Notice the cycle. **In-context** memory is powerful (the model sees it) but scarce (tokens, window limit, paid for on every call). **External** storage is cheap and vast but inert — the model can't see it until you *select and load* a slice into context. The entire job of [context engineering](./06-context-engineering.md) is managing the arrows between these two boxes.*

This is why "just put everything in the prompt" fails at scale, and why "just store everything in a database" is useless on its own. Real systems do **both**: keep the bulk in external stores, and *each call* pull in only the slice that earns its place in the window.

---

## 💻 Code Examples

Let's make the abstraction concrete. We'll demonstrate the **statelessness problem** first, then the **minimal fix** — the same pattern every memory system elaborates on.

### 1. The problem: a stateless model forgets immediately

```python
# pip install -U langchain-anthropic langchain-core python-dotenv
from dotenv import load_dotenv
load_dotenv()  # loads ANTHROPIC_API_KEY from .env — never hard-code keys

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# Two SEPARATE calls. The model has no memory between them.
model.invoke([HumanMessage("My name is Alex.")])
reply = model.invoke([HumanMessage("What's my name?")])
print(reply.content)
# -> "I don't have access to your name..." 
# The first call left NO trace. This is the statelessness truth.
```

### 2. The fix in one line: feed history back as context

```python
from langchain_core.messages import AIMessage

# We — the application — keep the history and RE-SEND it.
history = [
    HumanMessage("My name is Alex."),
    AIMessage("Nice to meet you, Alex!"),
    HumanMessage("What's my name?"),
]
reply = model.invoke(history)
print(reply.content)
# -> "Your name is Alex."
# Nothing changed about the MODEL. We changed the INPUT.
# "Memory" = the app re-assembling context. That's the whole trick.
```

That's it. Everything else in this section — checkpointers, stores, trimming, summarization, retrieval — is sophistication layered on top of *"the app keeps the notes and re-sends the relevant ones."*

### 3. A peek at the modern mechanism (full treatment in [02](./02-short-term-memory.md))

You don't want to manage the `history` list by hand in real systems. LangGraph does it for you via **state + a checkpointer**, keyed by `thread_id`:

```python
# pip install -U langgraph
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver

def call_model(state: MessagesState):
    # state["messages"] is the FULL thread history, restored automatically.
    return {"messages": model.invoke(state["messages"])}

builder = StateGraph(MessagesState)
builder.add_node(call_model)
builder.add_edge(START, "call_model")

# The checkpointer is the "external store" for short-term memory.
graph = builder.compile(checkpointer=MemorySaver())

# thread_id selects WHICH conversation's memory to load/save.
cfg = {"configurable": {"thread_id": "alex-session-1"}}
graph.invoke({"messages": "My name is Alex."}, cfg)
out = graph.invoke({"messages": "What's my name?"}, cfg)  # same thread_id!
print(out["messages"][-1].content)
# -> "Your name is Alex."  — history persisted by the checkpointer.
```

Notice we never built the history list ourselves. The checkpointer **saved** the messages under `thread_id="alex-session-1"` after the first call and **restored** them before the second. Change the `thread_id` and the "memory" is gone — proving again that memory is just *which notes the app reloads.*

---

## 🌍 Real-World Connection

Every assistant you've used implements exactly this architecture:

- **A customer-support copilot** keeps *short-term* memory of the current ticket conversation (checkpointer, keyed by ticket/thread id) and *long-term* semantic memory of the customer's account, plan, and past issues (a `Store`, keyed by customer id). When you say "like last time," it retrieves the *episodic* memory of your prior ticket via similarity search.
- **A coding agent** (see [Project 05](../12-projects/05-coding-agent.md)) keeps the current task's reasoning in short-term state, stores *procedural* memory ("this repo uses 2-space indent, run `make test` before committing") as a persistent instructions file, and retrieves *episodic* memory of files it edited earlier in the session.
- **ChatGPT's "Memory" feature** is precisely a long-term **semantic** store: it extracts durable facts ("user is a vegetarian", "user is learning Spanish") and silently prepends them to future conversations' system prompts.

In each case the model is the same stateless function. The product magic is entirely in the **memory architecture and context engineering** around it.

---

## ✅ Best Practices
- **Separate the two axes in your design.** Decide duration (thread vs cross-thread) and type (semantic/episodic/procedural) independently. The combination dictates the mechanism.
- **Default to external storage; pull into context on demand.** Keep the window for what *this turn* needs.
- **Key short-term memory by `thread_id`, long-term by `user_id`/namespace.** Write these keys down in your design before coding.
- **Treat the context window as a *budget*** (see [06](./06-context-engineering.md)) — every token spent on memory is a token unavailable for reasoning or output.
- **Make writes intentional.** Decide explicitly *when* a fact is durable enough to persist long-term, rather than dumping everything.

## ❌ Anti-Patterns
- **"The model remembers."** It does not. If you ever find yourself assuming hidden state, stop — re-derive what's actually in the input.
- **Stuffing the entire history into every prompt forever.** Works in a demo, explodes in cost and latency, and eventually overflows the window (see [02](./02-short-term-memory.md)).
- **Using one global memory for all users.** Without namespacing, user A's facts leak into user B's prompts — a privacy and correctness disaster.
- **Conflating short-term and long-term.** Storing each turn's transcript in a permanent cross-thread store, or trying to make thread state survive across sessions by hand. Use the right tool for each.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model "forgets" within a single chat | History not being re-sent; no checkpointer, or a new `thread_id` each call | Use a checkpointer and a *stable* `thread_id` per conversation ([02](./02-short-term-memory.md)) |
| Memory survives but is *wrong user's* data | Missing/incorrect namespace on long-term store | Namespace by `user_id`: `("memories", user_id)` ([03](./03-long-term-memory.md)) |
| Costs/latency climb as a chat gets longer | Unbounded history sent every turn | Trim or summarize to a token budget ([02](./02-short-term-memory.md)) |
| New session doesn't recall the user | Relying on thread state for cross-session facts | Persist durable facts to a `Store`, not just the checkpointer |
| Model ignores a fact that *is* in context | Buried in the middle of a huge prompt ("lost in the middle") | Order & compress context deliberately ([06](./06-context-engineering.md)) |

---

## 🛠️ Exercise / Mini-Challenge

1. **Classify these requirements.** For each, name (a) duration: short- or long-term, (b) type: semantic/episodic/procedural, (c) the LangGraph mechanism you'd use:
   - "Greet returning users by the name they gave us last week."
   - "Within this support chat, remember which error code we're debugging."
   - "Always respond in the user's preferred language."
   - "When the user says 'like the bug we fixed before,' find that prior conversation."
   *Hint:* the answers span all three types and both durations. (Sketch: name = long-term/semantic/`Store`; error code = short-term/episodic-within-thread/checkpointer state; language = long-term/procedural/system prompt from `Store`; prior bug = long-term/episodic/retrieval memory.)

2. **Break statelessness on purpose.** Take the checkpointer example above, run two messages with `thread_id="A"`, then ask "what's my name?" with `thread_id="B"`. Observe the model forget. Explain in one sentence *why*, using the word "key."

3. **Draw your app.** Pick any assistant you'd like to build and redraw the "stateless core + external memory" diagram for it. Label what goes in short-term state, what goes in the long-term `Store`, and what (if anything) needs a vector index.

---

## 🎯 Key Takeaways
- An LLM is **stateless**: `output = f(input)`. Every observed "memory" is your application re-assembling context and feeding it back in.
- Memory splits along **three axes**: *duration* (short-term vs long-term), *type* (semantic / episodic / procedural), and *location* (in-context vs external store).
- **Short-term = thread state + checkpointer, keyed by `thread_id`.** **Long-term = `Store`/`BaseStore`, keyed by a namespace like `user_id`.**
- The **context window is finite, costly, and lossy in the middle** — so you keep the bulk of memory externally and recall only relevant slices each call.
- "Remembering" is therefore an **application architecture**, and choosing *what to load into the window* is the senior skill of [context engineering](./06-context-engineering.md).

## 🔗 Related Topics
- ▶ Next: [02 · Short-Term Memory](./02-short-term-memory.md) — state + checkpointer, trimming, summarization.
- [03 · Long-Term Memory](./03-long-term-memory.md) — the `Store`/`BaseStore` API.
- [05 · Retrieval Memory](./05-retrieval-memory.md) — episodic memory via RAG over history.
- [06 · Context Engineering](./06-context-engineering.md) — managing the in-context ↔ external arrows.
- Foundations: [Why LLM apps are hard](../00-foundations/01-llm-application-fundamentals.md) · [LangGraph architecture](../00-foundations/05-langgraph-architecture.md).
- [07 · Memory Architectures](../07-langgraph-advanced/03-memory-architectures.md) — the production plumbing.

## 📚 Interview Notes / Further Reading
- **Q: "Why do LLMs need a memory system if they have a context window?"** Because the window is *per-call and finite*; the model retains nothing between calls. Memory is the external system that decides what to put back into the window each time.
- **Q: "Difference between short-term and long-term memory in an agent?"** Short-term is thread-scoped conversation state (checkpointer, `thread_id`); long-term is cross-thread, durable knowledge (`Store`, namespaced by user). One answers "what did *we* say," the other "what do I *know* about this user."
- **Q: "Semantic vs episodic vs procedural memory?"** Facts vs specific events vs how-to/behavior. Semantic → profile block; episodic → retrieval; procedural → system prompt.
- Docs: [LangGraph memory concepts](https://langchain-ai.github.io/langgraph/concepts/memory/) · [Persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/).
