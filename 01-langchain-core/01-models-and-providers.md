# Models & Providers

> **Level:** 🟢 Beginner
> **Section:** 01-langchain-core · **Prerequisites:** [00 · Why LangChain Exists](../00-foundations/02-why-langchain-exists.md), [00 · Environment Setup](../00-foundations/06-environment-setup.md)
> **You'll be able to:** call any LLM provider through one uniform interface, tune the common parameters that matter, and make model calls resilient with retries, caching, and fallbacks.

## 📌 What You'll Learn
- The difference between a **text `LLM`** and a **`ChatModel`**, and why chat models won.
- The **provider-package ecosystem** (`langchain-openai`, `langchain-anthropic`, …) and why models live outside core.
- How to instantiate models directly *and* generically with **`init_chat_model`**.
- The parameters you'll actually tune: `temperature`, `max_tokens`, `timeout`, `max_retries`, `stop`.
- How to keep code **portable** across providers, and where portability leaks.
- **Multimodal** inputs, response **caching**, **rate limits**, and **fallbacks** (`.with_fallbacks`).

---

## 🧠 Intuition First (Why This Exists)

Imagine every electrical device shipped with a different plug, and every wall socket spoke a different voltage. You'd waste your life building adapters instead of using the devices. That's roughly what calling LLMs directly is like: OpenAI, Anthropic, Google, Mistral, AWS Bedrock, and a dozen others each expose a *different* SDK, *different* request shapes, *different* streaming formats, and *different* names for the same idea.

LangChain's **model abstraction is the universal adapter.** You write your application against one interface — `BaseChatModel` — and underneath, a provider-specific package translates to the real API. Swap `ChatAnthropic` for `ChatOpenAI` and the *rest of your code does not change*. That's the whole pitch, and for production teams who hedge across providers (for cost, reliability, or capability), it's enormous.

There's a second, subtler win. Because every model implements the same **`Runnable`** interface (`.invoke`, `.stream`, `.batch`, and async variants — see [Chains & LCEL](./06-chains-and-lcel.md)), a model composes with prompts, parsers, retrievers, and tools using the exact same `|` operator. The model isn't a special snowflake in your pipeline; it's just one more composable stage.

> 🧠 **Mental model:** A LangChain model object is a *typed function* `messages → AIMessage` that happens to call a remote API, retry on failure, emit tokens incrementally, and report its own token usage. You program against the function; the provider package handles the wire.

---

## 🏗️ Mental Model

```mermaid
flowchart TD
    APP["Your Application<br/>(prompts · chains · agents · graphs)"] --> IFACE["BaseChatModel interface<br/>.invoke / .stream / .batch / bind_tools / with_structured_output"]

    IFACE --> P1["langchain-openai<br/>ChatOpenAI"]
    IFACE --> P2["langchain-anthropic<br/>ChatAnthropic"]
    IFACE --> P3["langchain-google-genai<br/>ChatGoogleGenerativeAI"]
    IFACE --> P4["langchain-aws<br/>ChatBedrock"]
    IFACE --> P5["langchain-ollama<br/>ChatOllama (local)"]

    P1 --> API1["OpenAI API"]
    P2 --> API2["Anthropic API"]
    P3 --> API3["Google Gemini API"]
    P4 --> API4["AWS Bedrock"]
    P5 --> API5["Local runtime"]

    classDef app fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef iface fill:#fff3cd,stroke:#f57f17,color:#000
    classDef prov fill:#d4f4dd,stroke:#2e7d32,color:#000
    class APP app
    class IFACE iface
    class P1,P2,P3,P4,P5 prov
```

*Notice: your application code only ever touches the middle layer. The provider packages are interchangeable plugins. This is the **provider-abstraction** pattern, and it's the reason "swap the model" is usually a one-line change.*

Why are providers separate `pip` packages instead of one giant `langchain`? Because each provider's SDK has its own dependencies and release cadence. Bundling them all would make every install heavy and fragile. So LangChain split into:
- **`langchain-core`** — the interfaces and base classes (`BaseChatModel`, `Runnable`, message types). Stable, lightweight.
- **`langchain-<provider>`** — thin integration packages (`langchain-openai`, `langchain-anthropic`, …) maintained alongside the provider.
- **`langchain`** — higher-level chains/helpers built on core.
- **`langchain-community`** — community-maintained integrations not yet promoted to a dedicated package.

> 🐛 The classic beginner error is `from langchain.llms import OpenAI`. That path is **deprecated**. Modern code is `from langchain_openai import ChatOpenAI`.

---

## ⚙️ How It Works

### `LLM` vs `ChatModel`

There are two model base types in LangChain, and the distinction is historical but still shows up in code.

| | Text `LLM` (legacy) | `ChatModel` (modern, use this) |
|---|---|---|
| Input | a single `str` | a **list of messages** (`System`, `Human`, `AI`, `Tool`) |
| Output | a `str` | an **`AIMessage`** (content + metadata + tool calls) |
| Base class | `BaseLLM` | `BaseChatModel` |
| Maps to | the old "completions" endpoints | the "chat/messages" endpoints every modern provider uses |
| Tool calling / structured output | ❌ no | ✅ `bind_tools`, `with_structured_output` |

Every frontier model today (GPT-4o, Claude, Gemini, Llama-chat) is served as a **chat** model. The text-completion `LLM` interface is essentially legacy. **Rule: use `ChatModel` unless you have a specific reason not to.** Everything in this handbook does.

```mermaid
flowchart LR
    subgraph LLM["Text LLM (legacy)"]
        S1["'Translate: hello'"] --> O1["'bonjour'"]
    end
    subgraph CHAT["ChatModel (modern)"]
        S2["[System: You translate.<br/>Human: hello]"] --> O2["AIMessage(content='bonjour',<br/>usage_metadata=...)"]
    end
    classDef old fill:#f8d7da,stroke:#c62828,color:#000
    classDef new fill:#d4f4dd,stroke:#2e7d32,color:#000
    class S1,O1 old
    class S2,O2 new
```

*Notice: chat models carry **roles** (who said what) and return a rich `AIMessage`, not a bare string. Roles are how you separate instructions from data — covered in depth in [Chat Models](./02-chat-models.md).*

### The model-call lifecycle

When you call `.invoke()`, more happens than a single HTTP request:

```mermaid
sequenceDiagram
    participant App as Your code
    participant M as ChatModel
    participant Cache as Cache (optional)
    participant API as Provider API

    App->>M: model.invoke(messages)
    M->>Cache: lookup(prompt hash)
    alt cache hit
        Cache-->>M: cached AIMessage
        M-->>App: AIMessage (no API call, no cost)
    else cache miss
        loop up to max_retries
            M->>API: POST /chat (with timeout)
            alt success
                API-->>M: response + token usage
            else rate-limit / transient error
                API-->>M: 429 / 5xx
                Note over M: exponential backoff, retry
            end
        end
        M->>Cache: store(prompt → response)
        M-->>App: AIMessage(content, usage_metadata,<br/>response_metadata)
    end
```

*Notice: caching short-circuits before the network; retries wrap the network call; token usage comes back attached to the response. The model object is doing reliability work for you — you don't hand-roll backoff loops.*

---

## 💻 Code Examples

### 1. The minimal call (direct instantiation)

```python
from dotenv import load_dotenv
load_dotenv()  # loads ANTHROPIC_API_KEY / OPENAI_API_KEY from .env — never hard-code keys

from langchain_anthropic import ChatAnthropic

# Instantiate the model once; reuse it. temperature=0 → deterministic, good for tests.
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# .invoke accepts a plain string (auto-wrapped as a single HumanMessage)...
response = model.invoke("In one sentence, what is LangChain?")
print(response.content)
# -> "LangChain is a framework for building applications powered by large language models."

# ...but the response is a rich AIMessage, not a string:
print(type(response))          # <class 'langchain_core.messages.ai.AIMessage'>
print(response.usage_metadata) # {'input_tokens': 14, 'output_tokens': 22, 'total_tokens': 36}
```

The same code with OpenAI is a **two-line diff** — only the import and the class change:

```python
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4o", temperature=0)
# ...everything after this is identical.
```

> 🎯 *That* is the provider abstraction paying off. Your prompts, chains, and parsers don't care which class you used.

### 2. `init_chat_model` — pick the provider at runtime

Hard-coding `ChatAnthropic` couples your code to a provider. `init_chat_model` lets you choose by string, which is perfect for config-driven apps where the model is an environment variable.

```python
from langchain.chat_models import init_chat_model

# Form 1: provider inferred from a well-known model name
model = init_chat_model("claude-sonnet-4-6", temperature=0)

# Form 2: be explicit with "provider:model" (recommended — unambiguous)
model = init_chat_model("openai:gpt-4o", temperature=0)
model = init_chat_model("anthropic:claude-sonnet-4-6")
model = init_chat_model("google_genai:gemini-2.0-flash")

# Form 3: driven entirely by config / env — the production pattern
import os
model = init_chat_model(
    os.environ.get("LLM_MODEL", "anthropic:claude-sonnet-4-6"),
    temperature=0,
)
```

> ✅ Use `init_chat_model` when the model identity is **configuration**, not a hard dependency. Install the matching provider package (`pip install langchain-openai`) — `init_chat_model` dispatches to it but doesn't bundle it.

You can even **defer** the choice and bind it later — handy for libraries that accept a model name from the caller:

```python
# configurable model: decide the actual model at .invoke time
configurable = init_chat_model(temperature=0, configurable_fields=("model",))
configurable.invoke(
    "Say hi",
    config={"configurable": {"model": "openai:gpt-4o"}},
)
```

### 3. The parameters you'll actually tune

```python
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,        # 0 = focused/deterministic; ~0.7 = creative. Most production: 0–0.3
    max_tokens=1024,      # cap on the *output* length (controls cost & latency)
    timeout=30,           # seconds to wait per request before giving up
    max_retries=3,        # auto-retry transient errors (429/5xx) with backoff
    stop=["\n\nHuman:"],  # stop sequences: generation halts if any string appears
)
```

What each one is *for*:

| Parameter | What it controls | Practical guidance |
|---|---|---|
| `temperature` | Randomness of sampling | `0` for extraction/classification/tests; `0.2–0.4` for assistants; higher for brainstorming. **Pin to 0 in evals** so results are reproducible. |
| `max_tokens` | Max **output** tokens | Set it. Prevents runaway generations and bounds cost/latency. Doesn't affect input budget. |
| `timeout` | Per-request wall-clock limit | Always set in production so a hung request can't stall your whole service. |
| `max_retries` | Automatic retry count | LangChain retries transient errors with exponential backoff. `2–3` is sane. |
| `stop` | Sequences that end generation | Useful for custom formats or preventing the model from role-playing the user. Not all providers expose it identically. |

> 🐛 `temperature` and `max_tokens` have **provider-specific bounds**. Some reasoning models (e.g. OpenAI's `o`-series) ignore or restrict `temperature`; some providers use `max_completion_tokens` instead of `max_tokens`. LangChain normalizes the common cases, but read your provider's notes.

### 4. Multimodal inputs (images, etc.)

Modern chat models accept more than text. You pass a **list of content blocks** as the message content. Provider support varies, but the LangChain shape is consistent:

```python
import base64, httpx
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6")

# Fetch an image and base64-encode it
image_url = "https://upload.wikimedia.org/wikipedia/commons/a/a3/Eq_it-na_pizza-margherita_sep2005_sml.jpg"
image_b64 = base64.b64encode(httpx.get(image_url).content).decode("utf-8")

message = HumanMessage(content=[
    {"type": "text", "text": "What is in this image? Answer in one sentence."},
    {
        "type": "image",
        "source_type": "base64",
        "mime_type": "image/jpeg",
        "data": image_b64,
    },
])

print(model.invoke([message]).content)
# -> "The image shows a Margherita pizza with tomato, mozzarella, and basil."
```

> 🐛 Multimodal is the **least portable** area: the *content-block schema* differs across providers and LangChain versions, and not every model accepts images, audio, or PDFs. Check the specific integration's docs, and gate multimodal features behind a capability check rather than assuming.

### 5. Caching responses (cut cost & latency for repeats)

If your app re-asks identical prompts (dev loops, popular FAQs, deterministic pipelines), cache the responses. A cache **hit** returns instantly and costs nothing.

```python
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

set_llm_cache(InMemoryCache())  # process-local cache; great for notebooks/dev

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
model.invoke("What is 2+2?")  # MISS → calls the API
model.invoke("What is 2+2?")  # HIT  → returns cached result, no API call
```

For a cache that survives restarts, use a persistent backend:

```python
from langchain_community.cache import SQLiteCache
set_llm_cache(SQLiteCache(database_path=".langchain_cache.sqlite"))
```

> ✅ Caching only makes sense for **deterministic** calls — keep `temperature=0`. With `temperature>0` you *want* variety, so caching would defeat the purpose. Also: the cache key includes the full prompt, so any change (even whitespace) is a miss.

### 6. Rate limits — throttle yourself before the API does it for you

Providers enforce requests-per-minute / tokens-per-minute limits. Beyond reactive `max_retries`, you can **proactively** pace requests with a built-in rate limiter so you don't hammer into 429s during `.batch()` or high-concurrency workloads:

```python
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI

rate_limiter = InMemoryRateLimiter(
    requests_per_second=2,     # max sustained request rate
    check_every_n_seconds=0.1, # how often to wake and check the bucket
    max_bucket_size=5,         # allow short bursts up to this many requests
)

model = ChatOpenAI(model="gpt-4o", rate_limiter=rate_limiter)
# Now every .invoke/.batch call is paced to <= 2 req/s automatically.
```

> 🧠 Retries handle the *errors* you hit; a rate limiter prevents *hitting them*. Production systems use both. (The in-memory limiter is per-process — for multi-replica deployments coordinate via a shared limiter; see [Scaling](../11-production/02-scaling-considerations.md).)

### 7. Fallbacks — survive a provider outage

`.with_fallbacks([...])` returns a new Runnable that tries the primary model and, on error, transparently falls through to alternates. This is the single highest-leverage reliability pattern for production LLM apps.

```python
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

primary = ChatAnthropic(model="claude-sonnet-4-6", max_retries=2, timeout=20)
backup_1 = ChatOpenAI(model="gpt-4o", max_retries=2, timeout=20)
backup_2 = ChatOpenAI(model="gpt-4o-mini")  # cheaper last resort

# Try primary; if it errors after its own retries, try backup_1, then backup_2.
resilient_model = primary.with_fallbacks([backup_1, backup_2])

print(resilient_model.invoke("Summarize the theory of relativity in one line.").content)
```

```mermaid
flowchart LR
    REQ["invoke()"] --> P["Primary:<br/>ChatAnthropic"]
    P -->|success| OK["AIMessage ✅"]
    P -->|"error after retries"| B1["Fallback 1:<br/>ChatOpenAI gpt-4o"]
    B1 -->|success| OK
    B1 -->|error| B2["Fallback 2:<br/>gpt-4o-mini"]
    B2 -->|success| OK
    B2 -->|"all failed"| ERR["raise last error ❌"]

    classDef primary fill:#fff3cd,stroke:#f57f17,color:#000
    classDef fb fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef ok fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef err fill:#f8d7da,stroke:#c62828,color:#000
    class P primary
    class B1,B2 fb
    class OK ok
    class ERR err
```

*Notice: each fallback can be a **different provider** — so an Anthropic outage fails over to OpenAI. Because `resilient_model` is itself a Runnable, you can drop it straight into any chain in place of a plain model. Retries and fallbacks compose: retries handle blips, fallbacks handle outages.*

> ⚠️ Fallbacks trigger on **exceptions**, not on "bad" answers. A model that returns a confidently wrong answer is a *success* to the fallback logic. For quality-based routing you need [evaluation](../10-observability-and-evaluation/04-evaluation-frameworks.md) or a [reflection loop](../05-reasoning-patterns/03-reflection.md), not fallbacks.

---

## 🌍 Real-World Connection

A production support-bot team runs Claude as the primary model for its strong instruction-following, with GPT-4o as a fallback. When Anthropic had a regional incident, `.with_fallbacks` failed traffic over to OpenAI automatically — users never noticed, and the on-call engineer saw a metrics blip instead of an outage. They cache deterministic classification calls (intent detection at `temperature=0`) in Redis, cutting both latency and spend, and they pace bulk back-office jobs with a rate limiter so nightly batch processing doesn't trip 429s and starve the live chat traffic sharing the same key. None of this required custom HTTP code — it's all the model abstraction plus three composable wrappers.

---

## ✅ Best Practices
- **Use `ChatModel`, not the legacy text `LLM`.** Import from provider packages (`langchain_openai`, `langchain_anthropic`), never `langchain.llms`.
- **Instantiate once, reuse.** Model objects are cheap to reuse and expensive to recreate per request.
- **Set `temperature`, `max_tokens`, `timeout`, and `max_retries` explicitly** in production. Defaults are convenient, not safe.
- **Wrap critical calls in `.with_fallbacks`** across providers for resilience.
- **Cache deterministic calls** (`temperature=0`) and **rate-limit bulk workloads.**
- **Keep model identity in config** via `init_chat_model("provider:model")` so swapping is a config change, not a code change.
- **Read `usage_metadata`** on responses to track cost from day one.

## ❌ Anti-Patterns
- ❌ `from langchain.llms import OpenAI` — deprecated. Use `from langchain_openai import ChatOpenAI`.
- ❌ Hard-coding the provider class throughout the codebase when the model should be configurable.
- ❌ Recreating the model object inside a hot loop or per web request.
- ❌ No `timeout` → one hung upstream request stalls your service.
- ❌ Caching with `temperature>0` (you'll cache one random sample and serve it forever).
- ❌ Treating multimodal/parameter behavior as identical across providers — it isn't.
- ❌ Hard-coding API keys in source instead of using env vars / `.env`.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'OpenAI' from 'langchain.llms'` | Using the deprecated import path | `pip install langchain-openai`; `from langchain_openai import ChatOpenAI` |
| `AuthenticationError` / 401 | Key missing or not loaded | Call `load_dotenv()` *before* instantiating; verify `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` in env |
| `RateLimitError` / HTTP 429 | Exceeding RPM/TPM, esp. in `.batch()` | Add `InMemoryRateLimiter`; raise `max_retries`; reduce concurrency |
| Requests hang forever | No `timeout` set | Set `timeout=30` (or lower); pair with `max_retries` |
| `model_not_found` / 404 | Model ID not in *your* account/region | Use a model you have access to; verify exact ID with the provider |
| Caching "does nothing" | Prompt differs by whitespace; or `temperature>0` | Normalize prompts; cache only deterministic calls |
| Fallback never triggers on bad answers | Fallbacks fire on exceptions, not quality | Use evals/guardrails for quality routing |
| `max_tokens` ignored or errors | Provider uses a different param name/limit | Check provider docs (e.g. `max_completion_tokens`); some models cap it |

---

## 🛠️ Exercise / Mini-Challenge

1. **Provider swap drill.** Write a function `ask(model_name: str, question: str) -> str` that uses `init_chat_model(model_name, temperature=0)` and returns `.content`. Call it with `"anthropic:claude-sonnet-4-6"` and `"openai:gpt-4o"` and confirm only the argument changes.
2. **Resilience wrapper.** Build a `resilient` model: primary Anthropic with `max_retries=2, timeout=15`, falling back to `gpt-4o` then `gpt-4o-mini`. Temporarily set the primary's model ID to a bogus string to force an error and prove the fallback fires.
3. **Cost log.** After each `.invoke`, print `response.usage_metadata`. Enable `InMemoryCache`, call the same prompt twice at `temperature=0`, and observe that the second call adds **zero** tokens.

*Hint:* for (2), you can also raise an error on purpose by setting an obviously invalid model name on the primary; the fallback should still answer.

## 🎯 Key Takeaways
- LangChain's **model abstraction** is a universal adapter: write to `BaseChatModel`, swap providers freely.
- **Models live in provider packages** (`langchain-openai`, `langchain-anthropic`, …) on top of lightweight `langchain-core`.
- Prefer **`ChatModel`** over the legacy text `LLM`; use **`init_chat_model("provider:model")`** to keep the model in config.
- Tune **`temperature`, `max_tokens`, `timeout`, `max_retries`, `stop`** — and know they're partly provider-specific.
- **Caching** cuts cost on deterministic calls; **rate limiters** prevent 429s; **`.with_fallbacks`** survives provider outages.
- Every model is a **Runnable**, so it composes with the rest of the pipeline via `|`.

## 🔗 Related Topics
- Next: [Chat Models](./02-chat-models.md) — messages, roles, streaming, batching, token usage, trimming.
- [Prompts & Prompt Templates](./03-prompts-and-prompt-templates.md) — what you feed the model.
- [Chains & LCEL](./06-chains-and-lcel.md) — `.with_fallbacks` / `.with_retry` in the broader Runnable context.
- [Cost Optimization](../11-production/04-cost-optimization.md) · [Scaling Considerations](../11-production/02-scaling-considerations.md)
- [Environment Setup](../00-foundations/06-environment-setup.md) for keys and installs.

## 📚 Interview Notes / Further Reading
- **Q: Why are model integrations separate packages?** Independent dependencies and release cadences; keeps core lightweight and lets each integration track its provider's SDK.
- **Q: `LLM` vs `ChatModel`?** `LLM` is string→string (legacy completions); `ChatModel` is messages→`AIMessage` (modern chat endpoints) and is required for tool calling and structured output.
- **Q: How do you make LLM calls resilient?** `max_retries` + `timeout` for transient errors, `InMemoryRateLimiter` to avoid 429s proactively, and `.with_fallbacks` across providers for outages. Caching for deterministic repeats.
- **Q: When do fallbacks *not* help?** They fire on exceptions, not on low-quality-but-successful responses — those need evals/guardrails.
- Docs: [Chat models](https://python.langchain.com/docs/concepts/chat_models/) · [`init_chat_model`](https://python.langchain.com/docs/how_to/chat_models_universal_init/) · [Fallbacks](https://python.langchain.com/docs/how_to/fallbacks/)
