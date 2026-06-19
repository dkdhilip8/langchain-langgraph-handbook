# LangSmith

> **Level:** 🟡 Intermediate
> **Section:** 10-observability-and-evaluation · **Prerequisites:** [01-langchain-core/06-chains-and-lcel](../01-langchain-core/06-chains-and-lcel.md), [06-langgraph-fundamentals/06-building-your-first-graph](../06-langgraph-fundamentals/06-building-your-first-graph.md)
> **You'll be able to:** instrument any LangChain/LangGraph app so every request is captured as a trace, then use LangSmith's datasets, annotation queues, and prompt hub to debug and improve it.

## 📌 What You'll Learn
- What LangSmith *is* and which problems it solves that logging alone cannot.
- The core vocabulary: **projects → traces → runs (spans)**.
- How to enable tracing in one line of config (no code changes).
- How to read the dashboard: latency, tokens, cost, errors, feedback.
- How **datasets**, **annotation queues**, and the **prompt hub** fit together.

## 🧠 Intuition First (Why This Exists)

Imagine debugging a web service with *no* logs, *no* request IDs, and *no* dashboard — just a vague "it's slow and sometimes wrong." That's what debugging an LLM app feels like by default. Worse: LLM apps are **non-deterministic**, **multi-step** (prompt → retriever → tool → model → parser), and **expensive per call**. A single user question might fan out into a dozen model and tool calls. When the answer is wrong, *where* did it go wrong? The retriever pulled bad context? The prompt was malformed? The agent looped? A tool errored and the model hallucinated around it?

**LangSmith** is the observability and evaluation platform built by the LangChain team specifically for this. Think of it as **"Datadog + a test harness, purpose-built for LLM apps."** It captures every step of every request as a structured, nested trace you can click through, measures latency/tokens/cost automatically, lets you collect human feedback, and turns real production traffic into **evaluation datasets** so you can prove your changes are improvements, not regressions.

Crucially, it is **framework-agnostic underneath** — it works with raw LLM SDK calls via `@traceable`, but it has zero-config auto-instrumentation for LangChain and LangGraph. Turn on one env var and your existing app starts emitting rich traces.

> Analogy: a **flight recorder** for your AI. After any incident you can replay exactly what the system saw, decided, and said — step by step.

## 🏗️ Mental Model

LangSmith organizes everything into a simple hierarchy. Internalize this vocabulary; the rest of the section depends on it.

```mermaid
flowchart TD
    Org["Organization / Workspace"] --> P1["Project: my-app-prod"]
    Org --> P2["Project: my-app-staging"]
    P1 --> Tr1["Trace<br/>(one top-level request)"]
    P1 --> Tr2["Trace"]
    Tr1 --> R1["Run: AgentExecutor (chain)"]
    R1 --> R2["Run: Retriever"]
    R1 --> R3["Run: ChatModel (llm)"]
    R3 --> R4["Run: ToolNode (tool)"]

    classDef proj fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef trace fill:#fff3cd,stroke:#f57f17,color:#000
    classDef run fill:#e3f2fd,stroke:#1565c0,color:#000
    class Org,P1,P2 proj
    class Tr1,Tr2 trace
    class R1,R2,R3,R4 run
```
*Notice: a **project** is a bucket of traces (usually one per environment). A **trace** is one end-to-end request. A **run** is a single step (also called a span); runs nest to form a tree.*

Key terms:
- **Project** — a named container for traces. Convention: one per app *and* environment (`my-app-prod`, `my-app-dev`). Set via `LANGSMITH_PROJECT`.
- **Trace** — the full tree of work for one top-level invocation. Has a `trace_id`.
- **Run (span)** — one unit of work. Has a **run type**: `chain`, `llm`, `tool`, `retriever`, `prompt`, `parser`, or `embedding`. Records inputs, outputs, start/end time, tokens, cost, errors, metadata, and tags.
- **Feedback** — scores attached to a run (👍/👎, a 1–5 rating, an eval score), from humans or automated evaluators.
- **Dataset** — a collection of `{inputs, (optional) reference_outputs}` examples used for evaluation.

## ⚙️ How It Works

### The architecture

```mermaid
flowchart LR
    subgraph Client["Your process"]
      App["LangChain / LangGraph<br/>or @traceable functions"]
      CB["LangChain callback handler<br/>(LangChainTracer)"]
      App --> CB
    end
    CB -->|batched, async HTTP| Ingest["LangSmith ingest API"]
    Ingest --> Store[("Run store")]
    Store --> UI["Web UI<br/>traces · dashboards · datasets"]
    Store --> EvalAPI["evaluate() API"]
    UI -->|human feedback| Store
    EvalAPI -->|scores as feedback| Store

    classDef c fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef s fill:#fff3cd,stroke:#f57f17,color:#000
    class App,CB c
    class Ingest,Store,UI,EvalAPI s
```
*Notice: tracing is **non-blocking** — runs are buffered and shipped to LangSmith on a background thread, so instrumentation adds negligible latency to the user's request.*

When `LANGSMITH_TRACING=true`, LangChain attaches a callback handler (`LangChainTracer`) to every Runnable invocation. Each `.invoke`/`.stream`/`.ainvoke` on a chain, model, retriever, or tool fires `on_*_start` / `on_*_end` callbacks; the tracer turns those into runs and posts them in batches. You wrote no tracing code — the framework's callback system does it for you. (See [03-tracing](./03-tracing.md) for the span mechanics and [02-observability](./02-observability.md) for the callback system in depth.)

### Enabling tracing (the one-line setup)

```python
# .env  — load with python-dotenv; never hard-code keys
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=lsv2_pt_...      # from smith.langchain.com → Settings → API Keys
# LANGSMITH_PROJECT=my-app-dev       # optional; defaults to "default"
# LANGSMITH_ENDPOINT=...             # optional; for EU region or self-hosted

from dotenv import load_dotenv
load_dotenv()  # reads the env vars above

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise assistant."),
    ("human", "{question}"),
])
chain = prompt | ChatOpenAI(model="gpt-4o", temperature=0) | StrOutputParser()

# No tracing code here. Because LANGSMITH_TRACING=true, this single invoke
# produces a full trace in LangSmith: prompt run -> llm run -> parser run.
print(chain.invoke({"question": "What is observability in one sentence?"}))
```

> 🔑 The legacy env vars `LANGCHAIN_TRACING_V2` / `LANGCHAIN_API_KEY` still work and are honored for backward compatibility, but prefer the `LANGSMITH_*` names in new code.

### Reading the dashboard

Once traces flow in, the project view gives you, per run and aggregated:

- **Latency** — total and per-step; spot the slow retriever or the model that's the bottleneck.
- **Token counts & cost** — input/output tokens and a dollar estimate, rolled up per trace and per project.
- **Errors** — runs that threw, with the exception and stack.
- **Trace tree** — click any trace to expand the nested runs and inspect exact inputs/outputs at every step.
- **Feedback** — 👍/👎 and scores, filterable so you can find every low-rated answer.

### The trace tree (what you'll stare at most)

```mermaid
flowchart TD
    A["▼ rag_chain · chain · 1.84s · $0.004"] --> B["▼ retrieve · retriever · 0.31s"]
    B --> B1["query: 'refund policy?'<br/>→ 4 docs"]
    A --> C["▼ format_prompt · prompt · 1ms"]
    A --> D["▼ ChatOpenAI · llm · 1.49s · 612 tok"]
    D --> D1["system + context + question<br/>→ answer"]
    A --> E["parse · parser · 1ms"]

    classDef chain fill:#fff3cd,stroke:#f57f17,color:#000
    classDef llm fill:#f8d7da,stroke:#c62828,color:#000
    classDef other fill:#e3f2fd,stroke:#1565c0,color:#000
    class A chain
    class D,D1 llm
    class B,B1,C,E other
```
*Notice you can see at a glance that the LLM (1.49s) dominates latency and that the retriever returned 4 docs — if the answer is wrong, you click `retrieve` first to check whether the context even contained the answer.*

### Datasets — turning traffic into tests

A **dataset** is a versioned collection of examples. Each example has `inputs` (what your app receives) and optional `outputs` (reference / ground-truth answers). You build datasets three ways:

1. **From production traces** — find a good (or bad) trace in the UI and click *"Add to dataset."* This is the highest-signal source: real inputs your users actually sent.
2. **Programmatically** — create from a curated list.
3. **Upload** — CSV/JSON of QA pairs.

```python
from langsmith import Client

client = Client()  # reads LANGSMITH_API_KEY

dataset = client.create_dataset(
    dataset_name="refund-qa",
    description="Golden Q&A for the refund assistant",
)

client.create_examples(
    dataset_id=dataset.id,
    examples=[
        {"inputs": {"question": "How long do refunds take?"},
         "outputs": {"answer": "5–7 business days."}},
        {"inputs": {"question": "Can I refund a gift card?"},
         "outputs": {"answer": "Gift cards are non-refundable."}},
    ],
)
```

Datasets are the input to the `evaluate()` API — see [04-evaluation-frameworks](./04-evaluation-frameworks.md) for the full loop.

### Annotation queues — human-in-the-loop labeling

An **annotation queue** is a review inbox. You route runs (e.g., all low-confidence or randomly sampled production traces) into a queue, and human reviewers (SMEs, support agents) score them and add notes through a focused UI — no SQL, no spreadsheet wrangling. Those annotations become **feedback** on the runs and can be promoted into datasets.

```mermaid
flowchart LR
    Prod["Production runs"] -->|sample / filter| Q["Annotation queue"]
    Q --> Rev["Human reviewer<br/>(👍/👎 · rating · notes)"]
    Rev -->|feedback| Runs[("Runs + scores")]
    Rev -->|promote good/bad cases| DS["Dataset"]
    DS --> Eval["evaluate()"]

    classDef a fill:#fff3cd,stroke:#f57f17,color:#000
    class Prod,Q,Rev,Runs,DS,Eval a
```
*Notice the flywheel: production → human review → dataset → automated eval. Today's hand-labeled tricky cases become tomorrow's regression suite.*

### Prompt hub — version control for prompts

The **prompt hub** is a registry for prompts: push a prompt, get a versioned, named artifact you can pull at runtime, compare versions, and share across a team — instead of prompts being string literals buried in code.

```python
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate

client = Client()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a refund-policy assistant. Be precise and cite the policy."),
    ("human", "{question}"),
])

# Push (private to your workspace). Returns a versioned URL.
client.push_prompt("refund-assistant", object=prompt)

# Pull at runtime — decouples prompt iteration from code deploys.
pulled = client.pull_prompt("refund-assistant")
chain = pulled | ChatOpenAI(model="gpt-4o")
```

> 💡 Pulling prompts at runtime lets non-engineers tune wording in the hub while engineers ship code on a separate cadence. Pin to a specific version (`name:commit_hash`) in production so a prompt edit can't silently change behavior.

## 🌍 Real-World Connection

A support-bot team ships a new retriever. Customers start complaining answers feel "off." With LangSmith: they filter the prod project for 👎 feedback, open three bad traces, and immediately see the new retriever returns *fewer, less relevant* chunks for policy questions. They click "Add to dataset" on the failing cases, build a 40-example `refund-qa` dataset, then run `evaluate()` against both the old and new retriever. The numbers confirm the regression, they revert, and the failing examples stay in the dataset forever as a guard against repeating the mistake. Total time: an afternoon, not a week of guesswork.

## ✅ Best Practices
- **One project per environment** (`-prod`, `-staging`, `-dev`) so prod metrics aren't polluted by tests.
- **Turn tracing on everywhere, sample in high-traffic prod** (see [03-tracing](./03-tracing.md)).
- **Add metadata & tags** (`user_id`, `version`, `tenant`) so you can slice traces later.
- **Build datasets from real traces**, not synthetic ones — real inputs expose real failure modes.
- **Pin prompt versions in production**; iterate freely in dev.

## ❌ Anti-Patterns
- Treating LangSmith as a replacement for unit tests — it complements them, it isn't a substitute.
- Logging full PII into traces with no redaction (covered in [03-tracing](./03-tracing.md)).
- Using one shared `default` project for all apps and environments — metrics become meaningless.
- Eyeballing a handful of traces and calling it "evaluation." That's a vibe check, not a measurement.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| No traces appear | `LANGSMITH_TRACING` unset/`false`, or `.env` not loaded | Set `LANGSMITH_TRACING=true`; call `load_dotenv()` *before* importing chains |
| `401 / 403` on ingest | Bad or missing `LANGSMITH_API_KEY` | Regenerate key in Settings; ensure correct workspace |
| Traces in wrong/`default` project | `LANGSMITH_PROJECT` not set | Set it, or pass `config={"run_name":..., "metadata":...}` / project per call |
| Process exits before traces send | Background batch not flushed | In short scripts call `client.flush()` or use `tracing_context`; in serverless flush before return |
| Wrong region / data residency | Default US endpoint | Set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` |
| Costs look wrong | Custom/unknown model pricing | Configure model pricing in workspace settings |

## 🛠️ Exercise / Mini-Challenge
1. Set the four `LANGSMITH_*` env vars and run the LCEL chain above. Open the trace and find which run consumed the most tokens.
2. Add `config={"tags": ["exercise"], "metadata": {"user_id": "u-42"}}` to the `.invoke` call and confirm you can filter by tag in the UI. *(Hint: `chain.invoke({...}, config={...})`.)*
3. Create a 3-example `refund-qa` dataset programmatically, then add one *real* trace from step 1 to it via the UI.

*Solution sketch:* the `llm` run dominates tokens; tags/metadata appear in the trace's metadata panel and the project filter bar.

## 🎯 Key Takeaways
- LangSmith = **observability + evaluation** purpose-built for LLM apps; it's a flight recorder, not just a logger.
- Vocabulary: **project → trace → run(span)**, with **run types** (`llm`, `tool`, `retriever`, …).
- Enable with **one env var** (`LANGSMITH_TRACING=true`) — auto-instrumented for LangChain/LangGraph.
- **Datasets, annotation queues, and the prompt hub** turn production traffic into a continuous improvement flywheel.

## 🔗 Related Topics
- [03-tracing](./03-tracing.md) — the span/run mechanics behind the trace tree.
- [02-observability](./02-observability.md) — metrics, logs, and alerting on top of traces.
- [04-evaluation-frameworks](./04-evaluation-frameworks.md) — the `evaluate()` API that consumes datasets.
- [11-production/04-cost-optimization](../11-production/04-cost-optimization.md) — using token/cost data to cut spend.

## 📚 Interview Notes / Further Reading
- *"What's the difference between a trace and a run?"* — A trace is the whole tree for one request; a run is one node (span) in it.
- *"How do you debug a wrong RAG answer in production?"* — Open the trace, inspect the retriever run's returned docs first, then the prompt the LLM actually saw.
- *"Does tracing slow down requests?"* — Negligibly; runs are buffered and shipped async via callbacks.
- Docs: [LangSmith docs](https://docs.smith.langchain.com/).
