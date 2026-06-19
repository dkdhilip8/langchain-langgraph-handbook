# Chains & LCEL

> **Level:** 🟡 Intermediate
> **Section:** 01-langchain-core · **Prerequisites:** [01 · Models](./01-models-and-providers.md), [03 · Prompts](./03-prompts-and-prompt-templates.md), [04 · Output Parsers](./04-output-parsers.md)
> **You'll be able to:** compose any LLM workflow with the `|` operator, run steps in parallel, inject custom logic, branch, and make chains stream/retry/fallback — and explain why LCEL replaced legacy chains.

## 📌 What You'll Learn
- The **Runnable** interface — the uniform contract behind everything.
- The **pipe operator** (`|`) and how data flows through a chain.
- `RunnablePassthrough`, `RunnableParallel`, `RunnableLambda`, `RunnableBranch`.
- `.with_config`, `.with_fallbacks`, `.with_retry` — composable cross-cutting behavior.
- **Streaming** and **batching** through a whole chain.
- **Legacy chains (`LLMChain`/`SequentialChain`) vs LCEL** — what changed and why.

---

## 🧠 Intuition First (Why This Exists)

You've now met the primitives — [models](./01-models-and-providers.md), [prompts](./03-prompts-and-prompt-templates.md), [parsers](./04-output-parsers.md), [structured output](./05-structured-outputs.md). Real applications **chain** them: format a prompt → call a model → parse the result → maybe feed that into another prompt. The question is *how do you connect them?*

The old answer (LangChain ≤ 0.1) was bespoke classes: `LLMChain`, `SimpleSequentialChain`, `SequentialChain`, `RetrievalQA`, dozens more. Each had its own constructor, its own `.run()` quirks, its own input/output keys. Composing them was awkward; streaming and async were inconsistent; customizing a step meant subclassing.

**LCEL — the LangChain Expression Language — replaced all of that with one idea: everything is a `Runnable`, and Runnables compose with `|`.** A model is a Runnable. A prompt is a Runnable. A parser is a Runnable. A plain Python function can be a Runnable. And `a | b` means "run `a`, feed its output into `b`" — exactly like a Unix pipe (`cat file | grep x | wc -l`).

The payoff is huge and uniform: **any** composition you build automatically supports `.invoke`, `.stream`, `.batch`, their async twins (`.ainvoke`/`.astream`/`.abatch`), retries, fallbacks, config, and observability — *for free*, because the interface guarantees them. You stop writing glue and start declaring pipelines.

> 🧠 **Mental model:** LCEL is function composition for LLM apps. `chain = prompt | model | parser` defines a function; `chain.invoke(x)` runs it. Because each stage shares one interface, the whole thing behaves like a single, well-behaved component — streamable, batchable, retryable, swappable.

---

## 🏗️ Mental Model: The Runnable Interface

Every composable object in LangChain implements **`Runnable`**, which guarantees these methods:

| Method | Does | When to use |
|---|---|---|
| `.invoke(input)` | Run once, return output | Single request |
| `.batch(inputs)` | Run many concurrently | Bulk processing |
| `.stream(input)` | Yield output chunks | Live UIs |
| `.ainvoke` / `.abatch` / `.astream` | Async variants | Async servers (FastAPI) |
| `.with_config(...)` | Attach runtime config (tags, concurrency, callbacks) | Tracing, tuning |
| `.with_retry(...)` | Wrap with retry-on-error | Flaky steps |
| `.with_fallbacks([...])` | Wrap with fallbacks | Resilience |

```mermaid
flowchart LR
    subgraph R["Anything that is a Runnable"]
        direction TB
        I[".invoke / .ainvoke"]
        B[".batch / .abatch"]
        S[".stream / .astream"]
        C[".with_config / .with_retry / .with_fallbacks"]
    end
    PROMPT["Prompt"] -.implements.-> R
    MODEL["Model"] -.implements.-> R
    PARSER["Parser"] -.implements.-> R
    FUNC["Python fn (RunnableLambda)"] -.implements.-> R
    RETR["Retriever"] -.implements.-> R
    CHAIN["a | b | c (also a Runnable!)"] -.implements.-> R

    classDef iface fill:#fff3cd,stroke:#f57f17,color:#000
    classDef impl fill:#e3f2fd,stroke:#1565c0,color:#000
    class I,B,S,C iface
    class PROMPT,MODEL,PARSER,FUNC,RETR,CHAIN impl
```

*Notice the key recursion: a composed chain `a | b | c` is **itself a Runnable**, so it has all the same methods and can be nested inside a bigger chain. Uniformity all the way down — that's what makes LCEL feel like LEGO.*

---

## ⚙️ How It Works

### The pipe operator

`|` chains Runnables left-to-right. The output type of each stage must match the input type of the next — a **contract** you'll learn to read at a glance.

```python
from dotenv import load_dotenv; load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_anthropic import ChatAnthropic

prompt = ChatPromptTemplate.from_messages([("human", "Explain {topic} in one sentence.")])
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

chain = prompt | model | StrOutputParser()
#        dict   → PromptValue → AIMessage → str

print(chain.invoke({"topic": "entropy"}))   # -> "Entropy measures disorder..." (a str)
```

```mermaid
flowchart LR
    IN["{topic: 'entropy'}"] --> P["prompt"]
    P -->|"PromptValue"| M["model"]
    M -->|"AIMessage"| O["StrOutputParser"]
    O --> OUT["'Entropy measures...' (str)"]
    classDef io fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef stage fill:#d4f4dd,stroke:#2e7d32,color:#000
    class IN,OUT io
    class P,M,O stage
```

*Notice the type at each arrow. When a chain breaks, it's almost always a **type mismatch** at one of these joints — read the arrows to find it.*

### `RunnablePassthrough` — carry input forward (and add to it)

Often a later step needs the *original* input, not just the previous step's output. `RunnablePassthrough` passes input through unchanged; `.assign()` adds computed keys while keeping the rest — the backbone of RAG-style chains.

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# Build a dict where `question` passes through and `context` is computed from it.
def fake_retriever(q: str) -> str:
    return "LangChain is a framework for LLM apps."   # stand-in for a real retriever

setup = RunnableParallel(
    context=lambda x: fake_retriever(x["question"]),
    question=RunnablePassthrough(),                   # but we want just the string here...
)
# More commonly with .assign(): keep input, ADD a derived field.
setup = RunnablePassthrough.assign(
    context=lambda x: fake_retriever(x["question"])
)
setup.invoke({"question": "What is LangChain?"})
# -> {'question': 'What is LangChain?', 'context': 'LangChain is a framework for LLM apps.'}
```

> 🧠 `RunnablePassthrough.assign(...)` is "spread the input, add these keys." It's how a RAG chain produces a `{context, question}` dict to feed a prompt that expects both — see [RAG Fundamentals](../02-rag/06-rag-fundamentals.md).

### `RunnableParallel` — fan-out / fan-in

Run several Runnables on the **same input concurrently** and collect results into a dict. (A bare `{}` dict literal in a chain is auto-coerced to `RunnableParallel`.)

```python
from langchain_core.runnables import RunnableParallel
from langchain_core.prompts import ChatPromptTemplate

summary = ChatPromptTemplate.from_messages([("human", "Summarize: {text}")]) | model | StrOutputParser()
keywords = ChatPromptTemplate.from_messages([("human", "3 keywords for: {text}")]) | model | StrOutputParser()
sentiment = ChatPromptTemplate.from_messages([("human", "Sentiment of: {text}")]) | model | StrOutputParser()

analyze = RunnableParallel(summary=summary, keywords=keywords, sentiment=sentiment)
# Or simply: analyze = {"summary": summary, "keywords": keywords, "sentiment": sentiment}

result = analyze.invoke({"text": "I love this product, but shipping was slow."})
# {'summary': '...', 'keywords': '...', 'sentiment': '...'}  — three model calls IN PARALLEL
```

```mermaid
flowchart TD
    IN["{text: ...}"] --> FORK(("fan-out"))
    FORK --> A["summary chain"]
    FORK --> B["keywords chain"]
    FORK --> C["sentiment chain"]
    A --> JOIN(("fan-in"))
    B --> JOIN
    C --> JOIN
    JOIN --> OUT["{summary, keywords, sentiment}"]
    classDef io fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef work fill:#d4f4dd,stroke:#2e7d32,color:#000
    class IN,OUT io
    class A,B,C work
```

*Notice: the three branches run **concurrently**, so total latency ≈ the slowest branch, not the sum. `RunnableParallel` is how you cut wall-clock time when sub-tasks are independent. The output dict's keys are exactly the keys you supplied.*

### `RunnableLambda` — drop any Python function into the pipeline

Wrap an arbitrary function so it becomes a Runnable. Use it for glue, post-processing, custom parsing, or calling non-LangChain code. (Plain functions used in a `|` are auto-wrapped, but `RunnableLambda` is explicit.)

```python
from langchain_core.runnables import RunnableLambda

def shout(text: str) -> str:
    return text.upper() + "!"

chain = prompt | model | StrOutputParser() | RunnableLambda(shout)
# chain = ... | shout    # also works — auto-wrapped

chain.invoke({"topic": "the ocean"})   # -> "THE OCEAN IS A VAST BODY OF SALTWATER!"
```

> 🐛 A `RunnableLambda` should be (mostly) a **pure, single-argument** function: it receives one input and returns one output. Need streaming through your function? Implement it as a generator and wrap with `RunnableGenerator`. For side-effecting logging that shouldn't alter data, see `RunnablePassthrough(func=...)`.

### `RunnableBranch` — conditional routing

Pick a sub-chain based on the input — e.g. route by detected language or intent. Each branch is `(condition, runnable)`, with a default last.

```python
from langchain_core.runnables import RunnableBranch

billing_chain   = ChatPromptTemplate.from_messages([("system","You handle billing."),("human","{query}")]) | model | StrOutputParser()
technical_chain = ChatPromptTemplate.from_messages([("system","You handle tech support."),("human","{query}")]) | model | StrOutputParser()
general_chain   = ChatPromptTemplate.from_messages([("human","{query}")]) | model | StrOutputParser()

router = RunnableBranch(
    (lambda x: "refund" in x["query"].lower() or "charge" in x["query"].lower(), billing_chain),
    (lambda x: "error" in x["query"].lower() or "bug" in x["query"].lower(), technical_chain),
    general_chain,   # default
)
router.invoke({"query": "I want a refund for a double charge"})   # -> routed to billing_chain
```

```mermaid
flowchart TD
    IN["{query}"] --> B{"RunnableBranch"}
    B -->|"'refund'/'charge'"| BILL["billing_chain"]
    B -->|"'error'/'bug'"| TECH["technical_chain"]
    B -->|"default"| GEN["general_chain"]
    classDef route fill:#fff3cd,stroke:#f57f17,color:#000
    classDef chain fill:#d4f4dd,stroke:#2e7d32,color:#000
    class B route
    class BILL,TECH,GEN chain
```

*Notice: conditions are evaluated top-to-bottom; the first match wins, else the default. For LLM-driven routing (let the model classify the intent), combine [structured output](./05-structured-outputs.md) to get a label, then branch on it. For complex, stateful routing, graduate to [LangGraph](../06-langgraph-fundamentals/04-conditional-edges.md).*

### Cross-cutting behavior: `.with_config`, `.with_retry`, `.with_fallbacks`

Because they're all Runnables, you bolt on behavior **uniformly** — on a single step or a whole chain:

```python
# Tag + set concurrency + name a run (great for LangSmith tracing):
chain.with_config({"tags": ["prod", "summarizer"], "max_concurrency": 5, "run_name": "summarize"})

# Retry a flaky step with exponential backoff:
robust_step = model.with_retry(stop_after_attempt=3, wait_exponential_jitter=True)

# Fall back to another provider on error (from lesson 01):
resilient = model.with_fallbacks([backup_model])

# Compose them — order matters: retry inner, then fallback, etc.
production_chain = prompt | resilient.with_retry(stop_after_attempt=2) | StrOutputParser()
```

> 🧠 `with_retry` handles *transient* failures (timeouts, 429s) on the same Runnable; `with_fallbacks` swaps to a *different* Runnable when one fails entirely. They compose: retry the primary a couple times, then fall back. See [Models & Providers](./01-models-and-providers.md) for the fallback diagram.

### Streaming & batching through a chain

The whole chain inherits the [Runnable interface](#-mental-model-the-runnable-interface):

```python
# Stream the FINAL parsed output, token by token:
for chunk in (prompt | model | StrOutputParser()).stream({"topic": "the moon"}):
    print(chunk, end="", flush=True)

# Batch many inputs concurrently:
(prompt | model | StrOutputParser()).batch(
    [{"topic": " rust"}, {"topic": "go"}, {"topic": "python"}],
    config={"max_concurrency": 3},
)

# Async server? Same chain, async methods:
# await chain.ainvoke({...});  async for c in chain.astream({...}): ...
```

> ✅ Streaming propagates through compatible stages. `StrOutputParser` streams string chunks; `JsonOutputParser` streams partial dicts ([lesson 04](./04-output-parsers.md)). A blocking `RunnableLambda` in the middle can break streaming — keep transforms streaming-friendly when live output matters. For fine-grained events (tokens + tool calls + step boundaries), use `astream_events`.

---

## 🏭 A Multi-Step LCEL Pipeline (production-flavored)

Generate a topic outline, then expand it — chaining two model calls with passthrough plumbing:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.3)

outline_prompt = ChatPromptTemplate.from_messages([
    ("human", "Create a 3-bullet outline for a blog post about {topic}."),
])
draft_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise technical writer."),
    ("human", "Topic: {topic}\nOutline:\n{outline}\n\nWrite a 120-word intro from this outline."),
])

# Step 1 produces `outline`; step 2 needs BOTH `topic` and `outline`.
chain = (
    RunnablePassthrough.assign(                       # input: {topic}
        outline=outline_prompt | model | StrOutputParser()
    )                                                 # now: {topic, outline}
    | draft_prompt                                    # uses both keys
    | model
    | StrOutputParser()
)

print(chain.invoke({"topic": "vector databases"}))
```

```mermaid
flowchart LR
    IN["{topic}"] --> ASSIGN["RunnablePassthrough.assign(outline=...)"]
    ASSIGN -->|"outline = model(outline_prompt)"| MID["{topic, outline}"]
    MID --> DP["draft_prompt"]
    DP --> M2["model"]
    M2 --> P["StrOutputParser"]
    P --> OUT["intro (str)"]
    classDef io fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef stage fill:#d4f4dd,stroke:#2e7d32,color:#000
    class IN,MID,OUT io
    class ASSIGN,DP,M2,P stage
```

*Notice how `.assign` threads the original `topic` alongside the newly produced `outline` so the second prompt has everything it needs. This "carry input + add derived data" pattern recurs constantly — in RAG, in agents, in multi-step reasoning.*

---

## 🆚 Legacy Chains vs LCEL

You'll encounter old code and tutorials using `LLMChain`, `SimpleSequentialChain`, `SequentialChain`. Know how to read them — and why **LCEL is the modern way**.

```python
# ❌ LEGACY (pre-0.1 style) — deprecated
from langchain.chains import LLMChain          # avoid in new code
legacy = LLMChain(llm=model, prompt=prompt)
legacy.run(topic="entropy")                    # .run / .predict, string-key juggling

# ✅ MODERN — LCEL
modern = prompt | model | StrOutputParser()
modern.invoke({"topic": "entropy"})
```

```mermaid
flowchart TD
    subgraph OLD["Legacy chains"]
        L1["LLMChain"] --> L2["SimpleSequentialChain"] --> L3["SequentialChain<br/>(named input/output keys)"]
    end
    subgraph NEW["LCEL"]
        N1["prompt | model | parser"] --> N2["| RunnableParallel | RunnableLambda | ..."]
    end
    OLD -.replaced by.-> NEW
    classDef old fill:#f8d7da,stroke:#c62828,color:#000
    classDef new fill:#d4f4dd,stroke:#2e7d32,color:#000
    class L1,L2,L3 old
    class N1,N2 new
```

| Aspect | Legacy chains (`LLMChain`, `SequentialChain`) | **LCEL** |
|---|---|---|
| Composition | Special classes, manual input/output keys | `|` operator; uniform Runnables |
| Execution API | `.run()` / `.predict()` (inconsistent) | `.invoke/.stream/.batch` (+ async) everywhere |
| Streaming | Patchy / unsupported | First-class, propagates through the chain |
| Async | Inconsistent | Built-in (`a*` variants) |
| Parallelism | Manual | `RunnableParallel` |
| Retry / fallback / config | Bespoke | `.with_retry` / `.with_fallbacks` / `.with_config` |
| Observability | Limited | Native [LangSmith](../10-observability-and-evaluation/01-langsmith.md) tracing of every step |
| Status | **Deprecated** | **Recommended** |

> 🎯 **Takeaway:** if you see `LLMChain(...).run(...)`, mentally translate it to `(prompt | model | StrOutputParser()).invoke(...)`. LCEL gives you streaming, async, parallelism, retries, fallbacks, and tracing without extra code. When workflows get *stateful, cyclic, or multi-actor* (loops, human approval, branching that revisits steps), graduate from LCEL to [LangGraph](../06-langgraph-fundamentals/01-state-graphs.md) — LCEL is for **DAGs** (one-way pipelines), LangGraph for **graphs with cycles and state**.

---

## 🌍 Real-World Connection

A document-QA service is one LCEL chain: `RunnablePassthrough.assign(context=retriever | format_docs)` fans out retrieval, the prompt fuses `{context, question}`, the model answers, and `StrOutputParser` streams tokens to the browser. The model step is wrapped `model.with_fallbacks([backup]).with_retry(stop_after_attempt=2)` for resilience, the whole chain carries `.with_config(tags=["qa-prod"])` so every step shows up in [LangSmith](../10-observability-and-evaluation/01-langsmith.md), and a nightly eval job calls the *same chain* via `.batch(max_concurrency=8)` over a test set. One declarative pipeline serves live streaming, resilience, observability, and batch evaluation — no rewrites. When the team later needed a self-correcting answer loop (answer → critique → revise), they lifted that node into [LangGraph](../06-langgraph-fundamentals/) and kept the LCEL chain as a single graph node.

---

## ✅ Best Practices
- **Default to LCEL** (`prompt | model | parser`); end text chains with `StrOutputParser`.
- **Use `RunnableParallel`** for independent sub-tasks to cut latency; **`RunnablePassthrough.assign`** to thread input + derived data.
- **Keep `RunnableLambda`s small, pure, single-argument**; use generators/`RunnableGenerator` if they must stream.
- **Attach resilience at the right granularity** — `with_retry`/`with_fallbacks` on the risky step, `with_config(tags=...)` on the whole chain for tracing.
- **Prefer `.batch`/async** over Python loops for throughput.
- **Graduate to [LangGraph](../06-langgraph-fundamentals/01-state-graphs.md)** when you need cycles, persistent state, or human-in-the-loop — LCEL is for acyclic pipelines.

## ❌ Anti-Patterns
- ❌ Writing new code with `LLMChain` / `SequentialChain` / `.run()` — deprecated; use LCEL.
- ❌ A `for` loop of `.invoke` when `RunnableParallel` or `.batch` would run concurrently.
- ❌ A heavy, blocking `RunnableLambda` mid-chain that silently kills streaming.
- ❌ Forgetting a parser, so the chain returns an `AIMessage` instead of the type the next stage expects (type-mismatch break).
- ❌ Cramming cyclic/stateful logic into LCEL with hacks instead of using LangGraph.
- ❌ Adding `with_retry` to a deterministic non-network step (pointless overhead).

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `TypeError` mid-chain | Output type of one stage ≠ input of next | Read the arrows; insert a parser or `RunnableLambda` to bridge types |
| Chain returns `AIMessage`, not `str`/`dict` | Missing parser at the end | Append `| StrOutputParser()` (or a structured step) |
| Parallel steps seem sequential/slow | Used a `for` loop, not `RunnableParallel`/`.batch` | Use `RunnableParallel`; set `max_concurrency` |
| Streaming stops working | A blocking `RunnableLambda`/aggregating step in the path | Make transforms streaming-friendly; or stream up to that point |
| `KeyError` in a prompt step | Upstream didn't produce the expected key | Use `RunnablePassthrough.assign` to add the missing key; inspect intermediate dict |
| Retry/fallback never fires | Wrapped the wrong (non-failing) Runnable | Wrap the step that actually errors; verify with a forced failure |
| Can't model a loop | Trying to express cycles in LCEL | Move to [LangGraph](../06-langgraph-fundamentals/) — it's built for cyclic, stateful flows |

---

## 🛠️ Exercise / Mini-Challenge

1. **First chain.** Build `prompt | model | StrOutputParser()` and `.invoke` it. Then `.stream` it and `.batch` three inputs. Confirm all three methods exist without writing extra code.
2. **Fan-out.** Use `RunnableParallel` to get `summary`, `sentiment`, and `keywords` for one input in a single call. Time it vs. three sequential `.invoke`s and observe the parallel speedup.
3. **Thread the input.** Use `RunnablePassthrough.assign(context=...)` to add a `context` field, then feed a prompt that needs both `question` and `context` (mini-RAG without a real vector store).
4. **Route it.** Build a `RunnableBranch` that sends "translate ..." queries to a translation chain and everything else to a general chain.
5. **Translate legacy.** Take this and rewrite it in LCEL: `LLMChain(llm=model, prompt=prompt).run(topic="x")`. Then add `.with_fallbacks([backup_model])` and `.with_config(tags=["demo"])`.

*Hint:* for (2), wrap the parallel block as `{"summary": s, "sentiment": se, "keywords": k}` — the dict literal becomes a `RunnableParallel` automatically.

## 🎯 Key Takeaways
- **Everything is a `Runnable`**, and Runnables compose with `|` — LCEL is function composition for LLM apps.
- A composed chain is **itself a Runnable**, so it inherits `.invoke/.stream/.batch` (+ async) and `with_retry/with_fallbacks/with_config` for free.
- **`RunnablePassthrough(.assign)`** threads input + derived data; **`RunnableParallel`** fans out concurrently; **`RunnableLambda`** injects Python; **`RunnableBranch`** routes.
- **Streaming and batching propagate through the chain** — keep mid-chain transforms streaming-friendly.
- **LCEL replaced legacy chains** (`LLMChain`/`SequentialChain`): translate `.run()` calls to `.invoke()` on a piped chain.
- LCEL is for **acyclic** pipelines; for **cyclic, stateful, human-in-the-loop** flows, graduate to [LangGraph](../06-langgraph-fundamentals/01-state-graphs.md).

## 🔗 Related Topics
- Builds on: [Models](./01-models-and-providers.md), [Prompts](./03-prompts-and-prompt-templates.md), [Output Parsers](./04-output-parsers.md), [Structured Outputs](./05-structured-outputs.md).
- Next section: [RAG](../02-rag/06-rag-fundamentals.md) — the canonical multi-step LCEL pipeline.
- [Tools & Agents](../03-tools-and-agents/04-agents.md) — agents wrap a model+tools loop; LCEL composes the pieces.
- [LangGraph Fundamentals](../06-langgraph-fundamentals/01-state-graphs.md) — when to move beyond LCEL to stateful graphs.
- [LCEL Cheatsheet](../cheatsheets/lcel-cheatsheet.md) · [LangChain Cheatsheet](../cheatsheets/langchain-cheatsheet.md)

## 📚 Interview Notes / Further Reading
- **Q: What is LCEL and why does it exist?** A declarative way to compose `Runnable`s with `|`; it replaced bespoke chain classes and gives every composition uniform invoke/stream/batch/async + retry/fallback/config/tracing.
- **Q: `RunnableParallel` vs `RunnableSequence`?** Parallel runs branches concurrently on the same input and merges to a dict; sequence (what `|` builds) pipes output→input. Parallel cuts latency for independent work.
- **Q: When LCEL vs LangGraph?** LCEL for acyclic pipelines (DAGs); LangGraph for cycles, persistent state, branching that revisits nodes, and human-in-the-loop.
- **Q: How do you add resilience to a chain?** `with_retry` for transient errors and `with_fallbacks` for hard failures, applied to the specific failing Runnable; `with_config` for tags/concurrency/tracing.
- **Q: Why is `LLMChain` discouraged?** Inconsistent `.run()` API, weak streaming/async, manual key juggling — superseded by LCEL.
- Docs: [LCEL](https://python.langchain.com/docs/concepts/lcel/) · [Runnable interface](https://python.langchain.com/docs/concepts/runnables/) · [How-to: LCEL](https://python.langchain.com/docs/how_to/#langchain-expression-language-lcel)
