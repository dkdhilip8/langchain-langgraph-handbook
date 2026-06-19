# Chat Models

> **Level:** 🟢 Beginner
> **Section:** 01-langchain-core · **Prerequisites:** [01 · Models & Providers](./01-models-and-providers.md)
> **You'll be able to:** construct conversations from typed messages, stream responses token-by-token, batch requests, read token-usage metadata for cost tracking, and trim history to fit the context window.

## 📌 What You'll Learn
- The **message types** (`System`, `Human`, `AI`, `Tool`) and what each role is *for*.
- Calling `.invoke` with a **list of messages** (not just a string).
- **Streaming** with `.stream` / `astream` and why it transforms UX.
- **Batching** many inputs efficiently with `.batch`.
- Reading **token-usage metadata** for cost and budgeting.
- **Multimodal** messages and trimming history with **`trim_messages`**.

---

## 🧠 Intuition First (Why This Exists)

A raw LLM is a text-completion engine — give it a string, it continues the string. But applications aren't monologues; they're **conversations with roles**. The system has standing instructions ("You are a terse SQL assistant"). The user asks things. The assistant replies. Tools return results. If you smush all of that into one undifferentiated string, the model can't tell *your instructions* apart from *the user's text* — which is exactly how prompt-injection attacks and confused responses happen.

**Messages are the structure that encodes "who said what."** A chat model takes an ordered list of typed messages and returns the next assistant message. That ordering *is* the conversation. This is also why chat models — not text LLMs — power every modern assistant: roles are first-class.

Two more reasons messages matter:
1. **Streaming.** Because the model generates left-to-right, it can emit tokens as they're produced. A message-based interface lets LangChain hand you those chunks live, so your UI shows text appearing instead of a 10-second spinner.
2. **Tool calling.** When a model decides to call a tool, that decision rides *inside an `AIMessage`* (as `tool_calls`), and the tool's result comes back as a `ToolMessage`. The message list is the substrate agents are built on (see [Tool Calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md)).

> 🧠 **Mental model:** A conversation is a **list**. You append messages to it; the model reads the whole list and returns the next `AIMessage`; you append that too. Everything stateful in LLM apps — memory, agents, multi-turn chat — is bookkeeping over this list.

---

## 🏗️ Mental Model

```mermaid
flowchart LR
    subgraph History["Conversation = ordered list of messages"]
        direction TB
        SYS["SystemMessage<br/>standing instructions"]
        H1["HumanMessage<br/>user turn"]
        A1["AIMessage<br/>assistant turn"]
        H2["HumanMessage<br/>next user turn"]
        SYS --> H1 --> A1 --> H2
    end

    History --> MODEL["ChatModel.invoke(messages)"]
    MODEL --> OUT["AIMessage<br/>content · usage_metadata · tool_calls"]
    OUT -.->|"append & repeat"| History

    classDef sys fill:#f3e5f5,stroke:#6a1b9a,color:#000
    classDef human fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef ai fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef model fill:#fff3cd,stroke:#f57f17,color:#000
    class SYS sys
    class H1,H2 human
    class A1 ai
    class MODEL model
```

*Notice: the model is stateless — it has no memory between calls. **You** carry the history by passing the full list every time and appending the reply. Persisting that list across turns is the job of [memory](../04-memory-and-context/01-memory-systems-overview.md) and [LangGraph state](../06-langgraph-fundamentals/05-state-management-and-reducers.md).*

### The message types

| Class | Role string | Purpose | Who creates it |
|---|---|---|---|
| `SystemMessage` | `system` | Standing instructions, persona, rules, output format | You (usually first, once) |
| `HumanMessage` | `user` | The user's input | You |
| `AIMessage` | `assistant` | The model's reply; may carry `tool_calls` | The model (you append it back) |
| `ToolMessage` | `tool` | Result of executing a tool the model requested | You, after running a tool |
| `FunctionMessage` | `function` | **Legacy** precursor to `ToolMessage` (old OpenAI functions API) | Rarely — prefer `ToolMessage` |

> 🐛 `FunctionMessage` / the `function_call` API is the **old** OpenAI mechanism. Modern tool calling uses `tool_calls` on `AIMessage` and `ToolMessage` for results. You'll still see `FunctionMessage` in older code — treat it as deprecated and use `ToolMessage`.

---

## ⚙️ How It Works

### Constructing and invoking with messages

```python
from dotenv import load_dotenv; load_dotenv()
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

messages = [
    SystemMessage(content="You are a terse assistant. Answer in <= 12 words."),
    HumanMessage(content="What is the capital of France?"),
]
reply = model.invoke(messages)     # -> AIMessage(content="Paris.")
print(reply.content)

# Continue the conversation: append the model's reply, then the next human turn.
messages.append(reply)
messages.append(HumanMessage(content="And of Japan?"))
print(model.invoke(messages).content)   # -> "Tokyo."  (model sees full history)
```

LangChain also accepts a lighter **tuple shorthand** — `(role, content)` — which is handy and equivalent:

```python
model.invoke([
    ("system", "You are a terse assistant."),
    ("human", "What is the capital of France?"),
])
```

And a bare string is auto-wrapped as a single `HumanMessage` (convenient for quick calls):

```python
model.invoke("Capital of France?")   # == model.invoke([HumanMessage("Capital of France?")])
```

> ✅ In real apps you'll rarely build these lists by hand — a [`ChatPromptTemplate`](./03-prompts-and-prompt-templates.md) generates them from variables. But understanding the underlying list is essential for debugging and for memory/agents.

### Streaming — `.stream` and `astream`

`.invoke` blocks until the full answer is ready. `.stream` yields **`AIMessageChunk`** objects as tokens arrive, so you can render text live. The chunks are *additive* — concatenate their `.content` to rebuild the full message.

```python
for chunk in model.stream("Write a haiku about streaming data."):
    print(chunk.content, end="", flush=True)   # prints incrementally as it generates
print()
```

```mermaid
sequenceDiagram
    participant UI as UI / caller
    participant M as ChatModel
    participant API as Provider API

    UI->>M: model.stream(messages)
    M->>API: POST /chat (stream=true)
    API-->>M: chunk "Data"
    M-->>UI: AIMessageChunk("Data")
    API-->>M: chunk " flows"
    M-->>UI: AIMessageChunk(" flows")
    API-->>M: chunk " by"
    M-->>UI: AIMessageChunk(" by")
    Note over UI: render tokens live — no long spinner
    API-->>M: [DONE] + usage
    M-->>UI: final chunk (usage_metadata)
```

*Notice: streaming doesn't make generation faster — total time is similar — but **time-to-first-token** drops to milliseconds, which is what users perceive as "fast." For async servers (FastAPI, etc.) use `astream`.*

```python
import asyncio

async def main():
    async for chunk in model.astream("Count to five."):
        print(chunk.content, end="", flush=True)

asyncio.run(main())
```

> 🧠 Streaming composes through whole **chains**, not just the model. `(prompt | model | StrOutputParser()).stream(...)` streams parsed string chunks — see [Chains & LCEL](./06-chains-and-lcel.md). For event-level streaming (tokens *and* tool calls *and* chain steps), there's `astream_events`.

### Batching — `.batch`

To process many independent inputs, `.batch` runs them **concurrently** (up to a configurable limit) — far faster than a Python `for` loop of `.invoke` calls.

```python
questions = [
    "Capital of France?",
    "Capital of Japan?",
    "Capital of Brazil?",
]
results = model.batch(questions, config={"max_concurrency": 5})
for r in results:
    print(r.content)   # Paris. / Tokyo. / Brasília.
```

```mermaid
flowchart LR
    IN["List of N inputs"] --> B{".batch(max_concurrency=k)"}
    B --> C1["invoke #1"]
    B --> C2["invoke #2"]
    B --> C3["… up to k in flight"]
    C1 --> OUT["List of N AIMessages<br/>(order preserved)"]
    C2 --> OUT
    C3 --> OUT
    classDef io fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef work fill:#fff3cd,stroke:#f57f17,color:#000
    class IN,OUT io
    class C1,C2,C3 work
```

*Notice: outputs come back in **input order** regardless of which finished first. Tune `max_concurrency` to respect rate limits (pair with the [rate limiter](./01-models-and-providers.md) from the previous lesson). Use `.abatch` in async code.*

### Token-usage metadata — track cost from day one

Every `AIMessage` carries usage info. Read it; don't guess your bill.

```python
reply = model.invoke("Explain TCP in two sentences.")

print(reply.usage_metadata)
# {'input_tokens': 13, 'output_tokens': 41, 'total_tokens': 54}

print(reply.response_metadata.get("model_name"))   # provider/model details
```

`usage_metadata` is **normalized across providers** (always `input_tokens` / `output_tokens` / `total_tokens`), so cost-tracking code is portable. `response_metadata` holds raw provider-specific fields (finish reason, model version, etc.).

> ✅ Log `usage_metadata` per call. Multiply by your provider's per-token price to get real-time spend. For org-wide cost/latency dashboards, route this through [LangSmith](../10-observability-and-evaluation/01-langsmith.md).

### Multimodal messages

A message's `content` can be a **list of typed blocks** instead of a string — mixing text with images (and, on some providers, audio/PDF). The structure mirrors the example in [Models & Providers](./01-models-and-providers.md):

```python
from langchain_core.messages import HumanMessage

msg = HumanMessage(content=[
    {"type": "text", "text": "Describe this chart in one sentence."},
    {"type": "image", "source_type": "url",
     "url": "https://example.com/chart.png"},
])
model.invoke([msg])
```

> 🐛 Block schemas and supported modalities vary by provider/version. Gate multimodal behind a capability check; don't assume every model accepts images.

### Trimming history with `trim_messages`

Context windows are finite. A long conversation eventually exceeds the model's token limit (or just gets needlessly expensive). `trim_messages` prunes a message list to fit a budget while keeping it **valid** — e.g. preserving the system message and not orphaning a tool result from its call.

```python
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, trim_messages,
)

conversation = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Hi, I'm researching Mars."),
    AIMessage(content="Great! What would you like to know?"),
    HumanMessage(content="How long is a day there?"),
    AIMessage(content="About 24 hours and 37 minutes."),
    HumanMessage(content="And a year?"),
]

trimmed = trim_messages(
    conversation,
    max_tokens=60,                 # budget
    strategy="last",               # keep the most RECENT messages
    token_counter=model,           # use the model's own tokenizer for accuracy
    include_system=True,           # always keep the SystemMessage
    start_on="human",              # ensure the trimmed list starts on a human turn
    allow_partial=False,           # don't cut a message in half
)
model.invoke(trimmed)
```

```mermaid
flowchart LR
    FULL["Full history<br/>(grows every turn)"] --> TRIM["trim_messages<br/>budget + strategy"]
    TRIM --> KEEP["System + most recent turns<br/>(valid, under budget)"]
    KEEP --> MODEL["ChatModel"]
    DROP["Older middle turns dropped"]
    TRIM -.-> DROP
    classDef keep fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef drop fill:#f8d7da,stroke:#c62828,color:#000
    class KEEP keep
    class DROP drop
```

*Notice: `strategy="last"` keeps recency (the usual choice for chat); `include_system=True` protects your instructions; `start_on="human"` keeps the list structurally valid. Trimming is **lossy** — for long-term recall, summarize or store history in [retrieval memory](../04-memory-and-context/05-retrieval-memory.md) instead of just dropping it.*

> ✅ `trim_messages` is itself a Runnable, so you can pipe it: `trimmer | prompt | model`. This is the standard way to bound context inside a chat chain or LangGraph node.

---

## 🌍 Real-World Connection

A customer-facing assistant streams every reply with `astream` so users see words appear within ~200 ms — the difference between "snappy" and "is it broken?". Each turn's full message list is reconstructed from stored history, passed through `trim_messages(strategy="last", include_system=True)` to stay under the model's window during long sessions, and the assistant's `usage_metadata` is logged per turn to a billing pipeline. For an overnight job that classifies 50,000 support tickets, the same team uses `.batch(max_concurrency=8)` paced by a rate limiter — one code path, two very different workloads.

---

## ✅ Best Practices
- **Lead with a clear `SystemMessage`** for persona, rules, and output format — keep it separate from user input.
- **Stream user-facing responses** (`stream`/`astream`) to slash perceived latency.
- **Batch** independent inputs with `max_concurrency` instead of looping `.invoke`.
- **Log `usage_metadata`** on every call for cost visibility.
- **Trim or summarize** long histories with `trim_messages` (keep system, keep recent, stay valid).
- **Append the model's `AIMessage` back** into history before the next turn — that's how the model "remembers."
- Use `ToolMessage` (not legacy `FunctionMessage`) for tool results.

## ❌ Anti-Patterns
- ❌ Cramming instructions, user input, and data into one giant `HumanMessage` string — destroys role separation and invites prompt injection.
- ❌ Blocking on `.invoke` for a chat UI when streaming would feel instant.
- ❌ Looping `.invoke` over a list when `.batch` would run them concurrently.
- ❌ Letting history grow unbounded until you hit context-limit errors.
- ❌ Forgetting to append the `AIMessage` reply, so the model loses the thread next turn.
- ❌ Assuming all providers accept the same multimodal content blocks.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model "forgets" earlier turns | You're not passing prior messages / not appending the `AIMessage` | Pass the full list each call; append every reply |
| `context_length_exceeded` error | History (+ prompt) exceeds the window | `trim_messages(strategy="last")`, summarize, or use a larger-context model |
| Streaming prints nothing until the end | Using `.invoke` not `.stream`; or output buffered | Use `.stream`/`astream`; `flush=True` when printing |
| `.batch` trips 429s | Concurrency too high for your rate limit | Lower `max_concurrency`; add a [rate limiter](./01-models-and-providers.md) |
| Wrong/empty `usage_metadata` | Some providers stream usage only in the final chunk | Read it from the final streamed chunk, or use `.invoke` for exact counts |
| Tool result ignored / errors | Used `FunctionMessage` or wrong `tool_call_id` | Use `ToolMessage` with the matching `tool_call_id` (see tool-calling lesson) |
| Trimmed history breaks the model | Cut off a tool call from its result, or dropped system msg | `include_system=True`, `start_on="human"`, `allow_partial=False` |

---

## 🛠️ Exercise / Mini-Challenge

1. **Manual multi-turn loop.** Build a `list` starting with a `SystemMessage`. In a `while` loop, read user input, append a `HumanMessage`, call `model.invoke`, print and append the `AIMessage`. Confirm the model remembers facts from earlier turns.
2. **Stream it.** Swap the `.invoke` for `.stream` and print chunks with `end="", flush=True`. Note how much sooner text appears.
3. **Budget the window.** Insert `trim_messages(max_tokens=80, strategy="last", token_counter=model, include_system=True)` before each call. Have a long chat and verify old middle turns get dropped while the system message and recent turns survive.
4. **Cost report.** After each turn, accumulate `reply.usage_metadata["total_tokens"]` and print a running total.

*Hint:* for (1)–(3), reuse one `model` object across the loop; recreating it each turn is wasteful.

## 🎯 Key Takeaways
- A conversation is an **ordered list of typed messages**; the chat model maps that list → the next `AIMessage`.
- **Roles** (`System`/`Human`/`AI`/`Tool`) separate instructions, input, replies, and tool results — the foundation for safe prompts and agents.
- **Streaming** (`stream`/`astream`) yields `AIMessageChunk`s for instant-feeling UIs; **batching** runs many inputs concurrently.
- **`usage_metadata`** gives normalized, portable token counts — log it for cost.
- **`trim_messages`** keeps long histories under the context budget *and* structurally valid.
- The model is **stateless**; carrying history is your job (or memory's / LangGraph's).

## 🔗 Related Topics
- Previous: [Models & Providers](./01-models-and-providers.md) — instantiation, params, fallbacks, caching.
- Next: [Prompts & Prompt Templates](./03-prompts-and-prompt-templates.md) — generate these message lists from variables.
- [Tool Calling & Function Calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md) — `tool_calls` on `AIMessage`, `ToolMessage` results.
- [Short-Term Memory](../04-memory-and-context/02-short-term-memory.md) · [Conversation Memory](../04-memory-and-context/04-conversation-memory.md) — persisting the list across turns.
- [Chains & LCEL](./06-chains-and-lcel.md) — streaming/batching through whole pipelines.

## 📚 Interview Notes / Further Reading
- **Q: Are chat models stateful?** No. They're a pure function of the message list you pass. Memory is external bookkeeping over that list.
- **Q: What does streaming actually improve?** Time-to-first-token / perceived latency, not total generation time.
- **Q: How do you stop a chat app from exceeding the context window?** Trim (`trim_messages`) or summarize history; optionally move long-term facts to retrieval memory.
- **Q: `ToolMessage` vs `FunctionMessage`?** `ToolMessage` is current (tool-calling API); `FunctionMessage` is the deprecated OpenAI functions precursor.
- Docs: [Messages](https://python.langchain.com/docs/concepts/messages/) · [Streaming](https://python.langchain.com/docs/concepts/streaming/) · [`trim_messages`](https://python.langchain.com/docs/how_to/trim_messages/)
