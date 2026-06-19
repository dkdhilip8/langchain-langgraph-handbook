# 🔗 LCEL Cheatsheet (Runnables)

> **Level:** 🟡 Intermediate
> **Section:** cheatsheets · **Prerequisites:** [06-chains-and-lcel](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** compose, parallelize, branch, retry, fall back, and stream chains using the Runnable interface.

LCEL = **LangChain Expression Language**. Everything composable (models, prompts, parsers, retrievers, functions) implements the **Runnable** interface, so you can wire them with `|`. You get streaming, async, batch, retries, and fallbacks **for free**.

---

## 🧩 The Runnable Interface

```python
chain = prompt | model | StrOutputParser()
```

| Method | Sync | Async | Returns |
|---|---|---|---|
| Invoke | `.invoke(x)` | `.ainvoke(x)` | one output |
| Stream | `.stream(x)` | `.astream(x)` | iterator of chunks |
| Batch | `.batch([x1,x2])` | `.abatch([...])` | list of outputs |
| Stream events | — | `.astream_events(x, version="v2")` | rich event stream |

```python
chain.invoke({"text": "hi"})
list(chain.stream({"text": "hi"}))
chain.batch([{"text": "a"}, {"text": "b"}], config={"max_concurrency": 5})
```

> 💡 Compose once, get all execution modes. Don't hand-roll loops over `.invoke`; use `.batch` (parallel) or `.stream` (incremental).

---

## ➡️ The Pipe (`|`)

```python
from langchain_core.runnables import RunnableLambda

# `|` chains Runnables; output of left → input of right
chain = prompt | model | StrOutputParser()

# Plain functions are auto-coerced to RunnableLambda inside a pipe:
chain = (lambda x: x.upper()) | RunnableLambda(lambda x: x[::-1])
```

```mermaid
flowchart LR
    A["input"] --> P["prompt"] --> M["model"] --> O["parser"] --> R["output"]
```
*Notice: each stage's output type must match the next stage's input type.*

---

## 🧰 Core Runnable Primitives

```python
from langchain_core.runnables import (
    RunnablePassthrough, RunnableParallel, RunnableLambda, RunnableBranch,
)
```

### `RunnableParallel` — run branches concurrently, return a dict

```python
from langchain_core.runnables import RunnableParallel

parallel = RunnableParallel(
    joke=joke_chain,
    poem=poem_chain,
)
parallel.invoke({"topic": "cats"})   # {"joke": ..., "poem": ...}

# Dict literal in a pipe is auto-coerced to RunnableParallel:
chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | model
```

### `RunnablePassthrough` — forward input, optionally add keys

```python
from langchain_core.runnables import RunnablePassthrough

# Pass input through unchanged:
RunnablePassthrough().invoke({"q": "hi"})            # {"q": "hi"}

# Add computed keys while keeping the original (the RAG idiom):
chain = RunnablePassthrough.assign(
    context=lambda x: retriever.invoke(x["question"]),
) | prompt | model
```

### `RunnableLambda` — wrap any function

```python
from langchain_core.runnables import RunnableLambda
upper = RunnableLambda(lambda x: x.upper())
upper.invoke("hi")   # "HI"
```

### `RunnableBranch` — if/elif/else routing

```python
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: "math" in x["q"], math_chain),     # (condition, runnable)
    (lambda x: "code" in x["q"], code_chain),
    default_chain,                                 # else
)
```

| Primitive | Job |
|---|---|
| `RunnableParallel` (or `{...}`) | fan out into a dict of concurrent results |
| `RunnablePassthrough` | pass input forward unchanged |
| `RunnablePassthrough.assign(k=fn)` | add keys, keep the rest |
| `RunnableLambda` (or bare `fn`) | wrap a function |
| `RunnableBranch` | conditional routing |

---

## 🛡️ Resilience: fallbacks, retry, config

```python
# Fall back to another model/chain on error:
robust = primary_model.with_fallbacks([backup_model])

# Auto-retry with backoff:
resilient = model.with_retry(
    retry_if_exception_type=(Exception,),
    stop_after_attempt=3,
    wait_exponential_jitter=True,
)

# Bind runtime config (tags, metadata, callbacks, run_name):
tagged = chain.with_config({"tags": ["prod"], "run_name": "summarizer"})

# Bind model kwargs (e.g. stop sequences, tools):
m = model.bind(stop=["\n\n"])
m = model.bind_tools([my_tool])
```

| Method | Use |
|---|---|
| `.with_fallbacks([...])` | try alternates when the primary raises |
| `.with_retry(...)` | retry transient failures (rate limits, timeouts) |
| `.with_config({...})` | attach tags/metadata/callbacks/concurrency |
| `.bind(**kwargs)` | freeze runtime kwargs (stop, temperature, tools) |

> 💡 Combine: `model.with_retry().with_fallbacks([cheaper_model])` — retry transient errors, then degrade gracefully. See [05-retry-loops](../07-langgraph-advanced/05-retry-loops.md).

---

## ⚙️ Configurable Fields (swap params at runtime)

```python
from langchain_core.runnables import ConfigurableField

model = ChatOpenAI(temperature=0).configurable_fields(
    temperature=ConfigurableField(id="temp", name="Temperature"),
)
model.invoke("hi", config={"configurable": {"temp": 0.9}})

# Swap entire alternatives:
model = primary.configurable_alternatives(
    ConfigurableField(id="llm"),
    default_key="anthropic",
    openai=backup,
)
model.invoke("hi", config={"configurable": {"llm": "openai"}})
```

---

## 🌊 Streaming & Events

```python
# Token streaming (StrOutputParser passes chunks through):
for token in (prompt | model | StrOutputParser()).stream({"text": "story"}):
    print(token, end="", flush=True)

# JsonOutputParser streams partial dicts too:
for partial in (prompt | model | JsonOutputParser()).stream(inp):
    print(partial)
```

```python
# astream_events: inspect every step (which model ran, tokens, tool calls)
async for ev in chain.astream_events({"text": "hi"}, version="v2"):
    if ev["event"] == "on_chat_model_stream":
        print(ev["data"]["chunk"].content, end="")
```

> 🐛 Streaming breaks if a step in the chain is **not streamable** (e.g. a function that consumes the whole input). Keep parsers like `StrOutputParser`/`JsonOutputParser` at the end. See [common-pitfalls](../troubleshooting/common-pitfalls.md).

---

## 🧪 Async & Batch

```python
import asyncio

async def main():
    out = await chain.ainvoke({"text": "hi"})
    outs = await chain.abatch([{"text": "a"}, {"text": "b"}])
    async for tok in chain.astream({"text": "hi"}):
        print(tok, end="")

asyncio.run(main())
```

`.batch` runs inputs **in parallel** (bounded by `max_concurrency`); use it instead of a Python loop over `.invoke`.

---

## 🔬 Inspecting Chains

```python
chain.get_graph().print_ascii()          # visualize the wiring
chain.input_schema.model_json_schema()   # expected input
chain.output_schema.model_json_schema()  # produced output
chain.steps                              # for RunnableSequence
```

---

## 🧠 RAG Idiom (the canonical LCEL pattern)

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
rag.invoke("What is LangGraph?")
```

```mermaid
flowchart LR
    Q["question (str)"] --> R["retriever | format_docs"]
    Q --> PT["passthrough"]
    R --> D["{context, question}"]
    PT --> D
    D --> P["prompt"] --> M["model"] --> O["parser"]
```
*Notice: `RunnableParallel` (the dict) builds both keys concurrently before the prompt.*

---

## 🐛 Common Pitfalls (quick)

| Symptom | Cause | Fix |
|---|---|---|
| Streaming yields one big chunk | non-streamable step in middle | move parser to the end; avoid blocking fns |
| `TypeError` between steps | output type ≠ next input type | add a `RunnableLambda` adapter |
| Dict not running in parallel | passed a plain dict outside a pipe | use `RunnableParallel(...)` explicitly |
| Retry never triggers | wrong exception type | set `retry_if_exception_type` |
| Fallback ignored | error not raised (caught upstream) | let the exception propagate |

---

## 🎯 Key Takeaways
- **Everything is a Runnable** → `|` to compose, get stream/async/batch free.
- `RunnableParallel`/`{...}` fan out; `RunnablePassthrough.assign` adds keys; `RunnableBranch` routes.
- `.with_retry().with_fallbacks([...])` for resilience; `.with_config`/`.bind` for runtime params.
- Keep parsers at the **end** to preserve streaming.

## 🔗 Related Topics
- [langchain-cheatsheet](./langchain-cheatsheet.md) · [rag-cheatsheet](./rag-cheatsheet.md)
- [06-chains-and-lcel](../01-langchain-core/06-chains-and-lcel.md)
