# Tracing

> **Level:** 🟡 Intermediate
> **Section:** 10-observability-and-evaluation · **Prerequisites:** [01-langsmith](./01-langsmith.md), [02-observability](./02-observability.md)
> **You'll be able to:** read and produce rich, nested traces — instrument arbitrary functions with `@traceable`, attach metadata/tags, debug agents from their trace, sample high-traffic traffic, and redact sensitive data before it leaves your process.

## 📌 What You'll Learn
- What **spans/runs** are and how they nest into a trace tree for chains, agents, and tools.
- How to trace **non-LangChain code** with the `@traceable` decorator.
- How to attach **metadata, tags, and run names** to make traces searchable.
- How to **debug a misbehaving agent** purely from its trace.
- **Sampling** strategies for high-traffic apps and **sensitive-data redaction**.

## 🧠 Intuition First (Why This Exists)

A single LLM request is rarely a single call. A RAG agent answering "what's our refund policy for EU customers?" might: embed the query → search a vector store → call a `lookup_policy` tool → call the LLM to reason → call the LLM again to format. That's five+ operations, some nested inside others. When the answer is wrong, "the LLM gave a bad answer" is useless. You need to see **the tree of operations**, with the **exact input and output of each node**, in the order they happened.

A **trace** is that tree. Each node is a **span** (LangSmith calls them **runs**). Tracing is the practice of recording this tree automatically. It's the same idea as distributed tracing in microservices (think OpenTelemetry spans) — but the "services" here are prompts, retrievers, tools, and model calls, and the payloads are text we can actually read and judge.

> Analogy: a stack trace shows you the *call stack* when code crashes. A trace shows you the *call tree* of an entire LLM request — including the data flowing through it — whether or not it crashed.

## 🏗️ Mental Model — The Span Hierarchy

```mermaid
flowchart TD
    Root["Run: agent (root span)<br/>run_type=chain"]
    Root --> P["Run: prompt<br/>run_type=prompt"]
    Root --> L1["Run: ChatModel #1<br/>run_type=llm<br/>→ decides to call tool"]
    Root --> T["Run: search_policy<br/>run_type=tool"]
    T --> Ret["Run: vector_search<br/>run_type=retriever"]
    Root --> L2["Run: ChatModel #2<br/>run_type=llm<br/>→ final answer"]

    classDef chain fill:#fff3cd,stroke:#f57f17,color:#000
    classDef llm fill:#f8d7da,stroke:#c62828,color:#000
    classDef tool fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef other fill:#e3f2fd,stroke:#1565c0,color:#000
    class Root chain
    class L1,L2 llm
    class T tool
    class P,Ret other
```
*Notice the **parent-child** relationships: the tool span contains the retriever span; both live under the root agent span. The tree, not the flat log, is what makes LLM debugging tractable.*

Every run carries:
- **run_type** — `chain | llm | tool | retriever | prompt | parser | embedding`.
- **inputs / outputs** — the actual payloads (redact these if sensitive).
- **start/end time, latency, tokens, cost, error**.
- **metadata** (arbitrary key/values) and **tags** (flat labels for filtering).
- **trace_id** (shared by all runs in the request) and **parent_run_id**.

## ⚙️ How It Works

### From request to trace (the sequence)

```mermaid
sequenceDiagram
    participant U as User
    participant App as App (Runnable/Graph)
    participant CB as LangChainTracer (callback)
    participant LS as LangSmith

    U->>App: invoke(question)
    App->>CB: on_chain_start  (creates root run, trace_id)
    App->>CB: on_llm_start    (child run #1)
    App->>CB: on_llm_end      (tokens, latency)
    App->>CB: on_tool_start   (child run)
    App->>CB: on_tool_end
    App->>CB: on_chain_end    (root run closes)
    CB-->>LS: batched POST of runs (async, off the hot path)
    App-->>U: answer
    Note over CB,LS: User never waits on LangSmith I/O
```
*Notice spans open on `*_start` and close on `*_end`; the tracer buffers them and ships asynchronously, so tracing doesn't add user-facing latency.*

### Tracing your own code with `@traceable`

Auto-instrumentation covers LangChain/LangGraph. For **plain Python** (a custom retriever, a business-logic helper, a raw provider-SDK call), wrap it with `@traceable`. It creates a span and nests it under whatever trace is active.

```python
from langsmith import traceable
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o", temperature=0)

@traceable(run_type="retriever", name="keyword_search")
def keyword_search(query: str) -> list[str]:
    # Pretend this hits Elasticsearch. The return value is captured as outputs.
    return [f"doc about {query}", "refund policy v3"]

@traceable(run_type="chain", name="answer_question",
           tags=["rag", "v2"], metadata={"pipeline": "policy-bot"})
def answer_question(question: str) -> str:
    docs = keyword_search(question)          # nested span, auto-linked as child
    context = "\n".join(docs)
    # The LangChain model call also auto-traces and nests under this span.
    msg = model.invoke(
        f"Answer using only this context:\n{context}\n\nQ: {question}"
    )
    return msg.content

# One call -> one trace: answer_question > keyword_search + ChatOpenAI
print(answer_question("How long do refunds take?"))
```

> 🔑 `@traceable` works with sync, async, generator, and async-generator functions. The function's args become the run's `inputs`; its return value becomes `outputs`.

### Adding metadata, tags, and run names at call time

For LangChain Runnables you don't decorate, attach context via `config`:

```python
chain.invoke(
    {"question": "refund policy?"},
    config={
        "run_name": "policy-bot-prod",        # readable name in the UI
        "tags": ["prod", "eu-region"],        # flat labels for filtering
        "metadata": {                          # arbitrary structured context
            "user_id": "u-42",
            "tenant": "acme",
            "app_version": "1.4.0",
        },
    },
)
```

You can also set context dynamically *inside* a traced function:

```python
from langsmith import get_current_run_tree

@traceable
def handle(req):
    rt = get_current_run_tree()
    if rt:
        rt.metadata["request_id"] = req["id"]
        rt.tags.append("authenticated")
    ...
```

> 💡 **Tags vs metadata:** tags are flat strings you filter/group by (`prod`, `experiment-A`); metadata is structured key/values you slice and join on (`user_id`, `version`). Use both — they're how you turn a pile of traces into a queryable dataset later.

### Debugging an agent from its trace

This is the daily payoff. A ReAct agent (see [03-tools-and-agents/06-react-agents](../03-tools-and-agents/06-react-agents.md)) returns a wrong answer. The trace tree shows each Thought→Action→Observation cycle as nested runs:

```mermaid
flowchart TD
    A["agent (root)"] --> L1["llm: Thought 1<br/>'I should search'"]
    A --> T1["tool: search('refund EU')<br/>→ EMPTY result ⚠️"]
    A --> L2["llm: Thought 2<br/>'No data, I'll guess'"]
    A --> Ans["final answer<br/>(hallucinated) ❌"]

    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    class T1,L2,Ans bad
```
*Notice the root cause is visible: the **tool returned empty**, so the model guessed. The fix isn't the prompt — it's the tool/retriever. You'd never see that from the final output alone.*

Trace-driven debugging checklist:
1. **Did the right tool fire?** Wrong tool → tool description/binding issue.
2. **What did the tool actually return?** Empty/error → retriever or API problem (often the real culprit).
3. **What context did the LLM actually see?** Open the `llm` run's inputs — was the answer even present?
4. **Did the agent loop?** Many repeated cycles → missing stop condition / step limit.

### Sampling for high-traffic apps

At 10k req/s you may not want (or need) to trace every request — it's cost and noise. **Sampling** keeps a representative subset.

```python
import os, random

# Head-based sampling: decide at the start of the request.
def should_trace() -> bool:
    return random.random() < float(os.getenv("TRACE_SAMPLE_RATE", "0.1"))  # 10%

# Apply per call by toggling tracing in context:
from langsmith.run_helpers import tracing_context

with tracing_context(enabled=should_trace()):
    result = chain.invoke({"question": q})
```

```mermaid
flowchart LR
    R["Incoming requests"] --> D{"Sample?"}
    D -->|always| Err["Errors & slow (>p99)"]
    D -->|10%| Norm["Normal traffic"]
    D -->|skip| Drop["Not traced"]
    Err --> LS["LangSmith"]
    Norm --> LS

    classDef keep fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef drop fill:#f8d7da,stroke:#c62828,color:#000
    class Err,Norm keep
    class Drop drop
```
*Notice the smart policy: **always** keep errors and tail-latency requests, **sample** the boring happy path. You never want to drop the trace you most need to debug.*

> 🔑 Prefer **tail-based** sampling (decide *after* you know the outcome) when infra allows it, so you can guarantee all errors are kept. Head-based (decide upfront) is simpler but may drop a request that later errors.

### Sensitive-data redaction

Traces capture **real inputs and outputs** — which may contain PII, secrets, or regulated data. Before that leaves your process, redact it.

```python
import re
from langsmith import Client

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
SSN   = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

def scrub(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = SSN.sub("[SSN]", text)
    return text

# Option A: redact inputs/outputs before they're sent.
client = Client(
    hide_inputs=lambda inputs: {k: scrub(str(v)) for k, v in inputs.items()},
    hide_outputs=lambda outputs: {"output": scrub(str(outputs))},
)

# Option B: don't send payloads at all — keep only metadata/metrics.
# client = Client(hide_inputs=True, hide_outputs=True)
```

```mermaid
flowchart LR
    In["Raw input<br/>(may contain PII)"] --> Scrub["Redaction hook<br/>hide_inputs / hide_outputs"]
    Scrub --> Span["Span payload<br/>'[EMAIL] asked...'"]
    Span --> LS["LangSmith"]

    classDef risk fill:#f8d7da,stroke:#c62828,color:#000
    classDef safe fill:#d4f4dd,stroke:#2e7d32,color:#000
    class In risk
    class Scrub,Span,LS safe
```
*Notice redaction happens **client-side, before** any network call — PII never leaves your boundary. For strict regimes, self-host LangSmith and/or disable payload capture entirely.*

## 🌍 Real-World Connection

A healthcare triage assistant must never ship PHI to a third party. The team enables tracing (they need it to debug clinical edge cases) but configures `hide_inputs`/`hide_outputs` to strip names, MRNs, and dates of birth, keeping only structured metadata (`symptom_category`, `urgency_score`) and metrics. They sample 100% of `urgency=high` traces and 5% of routine ones. When a triage decision is questioned, the redacted trace still shows which tools fired and what categories the model reasoned over — enough to debug, without ever exposing a patient's identity.

## ✅ Best Practices
- **Decorate custom code with `@traceable`** so plain-Python steps appear in the tree, not as black boxes.
- **Always tag environment + version**; you'll thank yourself during incident triage.
- **Always trace errors and tail-latency**, sample the happy path.
- **Redact at the client** for any PII/PHI/secret; treat trace payloads as exfiltration surface.
- **Use `run_type` accurately** (`retriever`, `tool`, …) so the UI and evaluators interpret runs correctly.

## ❌ Anti-Patterns
- Wrapping a whole request in one giant span with no children — you lose the tree's diagnostic value.
- Shipping raw PII into traces "we'll clean it later" — there is no later; it's already stored.
- 100% tracing at massive scale with no sampling — cost and noise with little marginal insight.
- Generic run names (`RunnableSequence`) everywhere — set `run_name` so traces are scannable.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `@traceable` span not nested under parent | Called outside an active trace / new thread without context | Ensure it runs within the parent call; propagate `tracing_context` across threads |
| Custom function not traced at all | Missing decorator, or tracing disabled | Add `@traceable`; verify `LANGSMITH_TRACING=true` |
| PII visible in UI | No redaction hook | Set `hide_inputs`/`hide_outputs` on the `Client` |
| Async generator only shows final value | Streaming not captured | Use `@traceable` (supports async gens); read chunk outputs |
| Errors missing from sampled traffic | Head-based sampling dropped them | Force-trace on error path / use tail-based sampling |
| Tokens 0 on streamed LLM run | Usage not emitted in chunks | Enable `stream_usage=True` or read aggregated usage |

## 🛠️ Exercise / Mini-Challenge
1. Write a `@traceable(run_type="tool")` function that calls a real LLM, then a second `@traceable(run_type="chain")` that calls the first. Confirm in LangSmith that you get a 2-level (plus nested `llm`) tree.
2. Add `tags=["exercise"]` and `metadata={"user_id": "u-1"}`; filter the project by the tag.
3. Add a `scrub()` redaction hook and verify an email in the input shows as `[EMAIL]` in the trace. *(Hint: pass `hide_inputs` to `Client(...)`.)*

## 🎯 Key Takeaways
- A **trace is a tree of spans (runs)**; the tree — with each step's real I/O — is what makes LLM debugging possible.
- **`@traceable`** brings arbitrary Python into the trace; **`config` tags/metadata** make traces queryable.
- Debug agents by **reading the trace**: which tool fired, what it returned, what the LLM actually saw.
- **Sample smartly** (always keep errors/tail) and **redact client-side** to protect sensitive data.

## 🔗 Related Topics
- [01-langsmith](./01-langsmith.md) — the platform that stores and displays these traces.
- [02-observability](./02-observability.md) — turning span data into metrics and alerts.
- [04-evaluation-frameworks](./04-evaluation-frameworks.md) — **agent trajectory eval** reads the very trace structure described here.
- [03-tools-and-agents/06-react-agents](../03-tools-and-agents/06-react-agents.md) — the agent loops you'll be tracing.

## 📚 Interview Notes / Further Reading
- *"Span vs trace?"* — A span/run is one operation; a trace is the whole tree for one request (shared `trace_id`).
- *"How do you trace code that isn't LangChain?"* — `@traceable` decorator; args→inputs, return→outputs, auto-nested.
- *"How do you keep PII out of traces?"* — Client-side `hide_inputs`/`hide_outputs` redaction, or self-host and disable payloads.
- Docs: [LangSmith tracing](https://docs.smith.langchain.com/observability), [`@traceable` reference](https://docs.smith.langchain.com/reference/python).
