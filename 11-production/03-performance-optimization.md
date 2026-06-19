# Performance Optimization

> **Level:** 🔴 Advanced
> **Section:** 11-production · **Prerequisites:** [Scaling Considerations](./02-scaling-considerations.md), [Chains and LCEL](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** systematically cut latency in a LangChain/LangGraph app by attacking each contributor to the latency budget — streaming, trimming, routing, parallelization, caching, and retrieval speedups.

## 📌 What You'll Learn

- How to think in **latency budgets**: TTFT vs total, and the p50/p95/p99 distribution.
- Why **streaming** is the single cheapest perceived-latency win.
- Trimming and summarizing context with `trim_messages` so the model reads less.
- **Model selection & routing** — sending easy queries to a small/fast model and hard ones to a large model.
- **Parallelization** with `RunnableParallel` and LangGraph `Send` (map-reduce fan-out).
- **Caching** at three layers: exact, semantic, and provider-side prompt caching.
- Batching with `.batch` / `.abatch`, and retrieval speedups (ANN/HNSW, batched embeddings, rerank top-k only, smaller embedding models, async retrieval).

## 🧠 Intuition First (Why This Exists)

A user does not experience "tokens per second." They experience two things: **how long until something appears** (time-to-first-token, TTFT) and **how long until it's done** (total latency). A chatbot that streams its first word in 300ms feels fast even if the full answer takes 8 seconds; a chatbot that stares blankly for 4 seconds and then dumps the whole answer feels broken — even though the *second* one might be faster end-to-end.

So "make it faster" is not one problem. It is a budget you allocate across a pipeline. Every LLM app request spends time in roughly the same buckets:

1. **Network** — round trips to your API, to the model provider, to your vector store.
2. **Retrieval** — embedding the query, the ANN search, optional reranking.
3. **Prompt build** — assembling system prompt + history + retrieved docs.
4. **TTFT** — the provider's prefill of your (often large) prompt before the first output token.
5. **Generation** — streaming the remaining output tokens.

Optimization is the discipline of measuring where the milliseconds actually go, then attacking the biggest bucket — not the one that's easiest to tweak. The classic trap: spending a week shaving 20ms off prompt assembly when 2 seconds is sitting in a rerank step that runs on every query.

## 🏗️ Mental Model

Think of a request as water flowing through a series of pipes of different widths. The narrowest pipe sets your latency. Below is where the time goes for a typical RAG turn.

```mermaid
flowchart LR
    A[User<br/>request] --> B[Network<br/>~50ms]
    B --> C[Embed<br/>query<br/>~80ms]
    C --> D[ANN<br/>search<br/>~30ms]
    D --> E[Rerank<br/>top-k<br/>~250ms]
    E --> F[Prompt<br/>build<br/>~10ms]
    F --> G[TTFT<br/>prefill<br/>~700ms]
    G --> H[Generation<br/>stream<br/>~3000ms]
    H --> I[Done]
    classDef cheap fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef costly fill:#ffd9d9,stroke:#c62828,color:#000
    class B,C,D,F cheap
    class E,G,H costly
```

*Notice: the green buckets are small and rarely worth optimizing; the red ones — rerank, TTFT, and generation — dominate. Streaming converts the big generation bucket from "wait" into "perceived progress."*

The three levers that move the red buckets:

- **TTFT** ← shrink the prompt (trimming, summarization), use prompt caching, pick a faster model.
- **Generation** ← stream it (perceived), or cap output / route to a faster model (real).
- **Rerank/retrieval** ← only rerank top-k, batch embeddings, use HNSW, go async.

## ⚙️ How It Works

**Latency percentiles.** Never report a single average. Report p50 (median — the typical user), p95, and p99 (your unhappiest users). A p50 of 1.2s with a p99 of 14s means 1% of requests are catastrophic — usually a cold cache, a retry storm, or a rerank fallback. Tail latency is what makes a product feel unreliable, so the p99 budget matters as much as the median.

**TTFT vs total.** TTFT is dominated by **prefill** — the model reading your entire prompt before emitting token one. A 50K-token prompt has a slow TTFT no matter how short the answer is. This is why context trimming and prompt caching attack TTFT specifically. Total latency adds the per-output-token generation time on top.

**Streaming** doesn't reduce total latency at all — it relocates the wait. The user sees tokens as they're generated, so perceived latency collapses to roughly TTFT. In LangChain you use `.astream()` / `.astream_events()`; in LangGraph, `graph.astream(..., stream_mode="messages")`.

**Routing** exploits the fact that most queries are easy. A cheap classifier (a small model, or even a heuristic) decides: simple → `gpt-4o-mini` or `claude-haiku-4-5`; complex → `gpt-4o` or `claude-sonnet-4-6`. You pay big-model latency only when you need big-model quality.

**Parallelization** removes sequential waits. If three retrieval sources are independent, run them concurrently with `RunnableParallel` instead of one after another. For dynamic fan-out (N sub-questions decided at runtime), LangGraph's `Send` API dispatches N parallel node executions and gathers the results — a map-reduce.

**Caching** has layers, checked cheapest-first:

```mermaid
flowchart LR
    Q[Request] --> EX{Exact<br/>cache?}
    EX -->|hit| R[Return<br/>instantly]
    EX -->|miss| SEM{Semantic<br/>cache?}
    SEM -->|hit| R
    SEM -->|miss| PC[Build prompt with<br/>prompt-cache<br/>breakpoints]
    PC --> M[Model<br/>call]
    M --> W[Write exact +<br/>semantic cache]
    W --> R
    classDef hit fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef miss fill:#fff3cd,stroke:#f9a825,color:#000
    class R hit
    class PC,M,W miss
```

*Notice: exact and semantic caches live in your infrastructure and short-circuit the model entirely; provider prompt caching (the PC step) only helps on a miss, by making the prefill of a stable prefix cheaper and faster.*

These are complementary. Exact cache catches identical strings. Semantic cache catches paraphrases ("reset my password" vs "how do I change my password") via embedding similarity. **Prompt caching** is provider-side: Anthropic and OpenAI cache the *prefill* of a stable prompt prefix (a large system prompt, few-shot examples), so repeated calls with that prefix get faster TTFT and lower cost — it does not skip generation.

## 💻 Code Examples

### 1. Streaming for perceived latency (`.astream`)

```python
import asyncio
from langchain_openai import ChatOpenAI

# gpt-4o-mini is small and fast — good default for streaming chat
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

async def stream_answer(question: str) -> None:
    # .astream yields chunks as soon as the provider emits them.
    # The user sees the first token at ~TTFT, not at total latency.
    async for chunk in llm.astream(question):
        print(chunk.content, end="", flush=True)
    print()

asyncio.run(stream_answer("Explain HNSW indexes in two sentences."))
```

### 2. Trimming context with `trim_messages`

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages import trim_messages
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=1024)

history = [
    SystemMessage("You are a concise support agent."),
    HumanMessage("My order is late."),
    AIMessage("Sorry! What's the order number?"),
    HumanMessage("It's #4821."),
    # ... imagine 50 more turns here ...
]

# Keep only the most recent ~800 tokens, but always keep the system
# message and never start on an AI turn. Smaller prompt => faster TTFT.
trimmed = trim_messages(
    history,
    max_tokens=800,
    strategy="last",          # keep the most recent messages
    token_counter=llm,        # use the model's tokenizer for accuracy
    include_system=True,      # never drop the system prompt
    start_on="human",         # a valid turn boundary
)

response = llm.invoke(trimmed)
print(response.content)
```

For very long histories, prefer **summarization** over hard truncation: collapse old turns into a running summary so you keep the *information* while shedding the *tokens*. A common pattern is to summarize everything older than the last N turns:

```python
def summarize_old_turns(history, llm, keep_last=6):
    if len(history) <= keep_last:
        return history
    old, recent = history[:-keep_last], history[-keep_last:]
    summary = llm.invoke(
        [HumanMessage(f"Summarize this conversation in 3 bullets:\n{old}")]
    ).content
    return [SystemMessage(f"Earlier context: {summary}"), *recent]
```

### 3. Fast/slow model routing

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# A tiny, fast model just to classify difficulty.
router_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
fast_llm = ChatOpenAI(model="gpt-4o-mini")          # easy queries
slow_llm = ChatOpenAI(model="gpt-4o")               # hard queries

classify = (
    ChatPromptTemplate.from_template(
        "Classify this query as 'simple' or 'complex'. "
        "Reply with one word only.\n\nQuery: {q}"
    )
    | router_llm
    | StrOutputParser()
)

def route(inputs: dict):
    label = classify.invoke({"q": inputs["q"]}).strip().lower()
    chosen = slow_llm if "complex" in label else fast_llm
    return chosen.invoke(inputs["q"])

router_chain = RunnableLambda(route)
print(router_chain.invoke({"q": "What's 2+2?"}))              # -> fast model
print(router_chain.invoke({"q": "Prove the CAP theorem."}))   # -> slow model
```

```mermaid
flowchart LR
    Q[Query] --> C[Router<br/>gpt-4o-mini<br/>classify]
    C -->|simple| S[Small model<br/>gpt-4o-mini<br/>fast/cheap]
    C -->|complex| L[Large model<br/>gpt-4o<br/>slow/smart]
    S --> O[Answer]
    L --> O
    classDef router fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef small fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef large fill:#ffd9d9,stroke:#c62828,color:#000
    class C router
    class S small
    class L large
```

*Notice: the router itself adds one cheap call's latency, so routing only pays off when the small model handles a meaningful share of traffic — measure your simple/complex split before adopting it.*

### 4. Parallelization with `RunnableParallel`

```python
from langchain_core.runnables import RunnableParallel

# Three independent lookups run concurrently instead of sequentially.
# Total time ~= the slowest branch, not the sum.
gather = RunnableParallel(
    docs=retriever_chain,        # vector retrieval
    profile=user_profile_chain,  # DB lookup
    policy=policy_lookup_chain,  # another source
)

bundle = gather.invoke({"q": "Can I return this item?"})
# bundle == {"docs": ..., "profile": ..., "policy": ...}
```

### 5. Dynamic fan-out with LangGraph `Send` (map-reduce)

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send
from langchain_anthropic import ChatAnthropic

worker = ChatAnthropic(model="claude-haiku-4-5", max_tokens=512)

class State(TypedDict):
    subquestions: list[str]
    # operator.add lets parallel workers append into one list.
    answers: Annotated[list[str], operator.add]

def fan_out(state: State):
    # Emit one Send per subquestion -> N parallel "answer" node runs.
    return [Send("answer", {"q": q}) for q in state["subquestions"]]

def answer(state: dict):
    resp = worker.invoke(state["q"])
    return {"answers": [resp.content]}

def reduce(state: State):
    return {"answers": state["answers"]}  # already gathered

g = StateGraph(State)
g.add_node("answer", answer)
g.add_node("reduce", reduce)
g.add_conditional_edges(START, fan_out, ["answer"])
g.add_edge("answer", "reduce")
g.add_edge("reduce", END)
app = g.compile()

out = app.invoke({"subquestions": ["What is HNSW?", "What is IVF?", "What is PQ?"],
                  "answers": []})
print(out["answers"])  # three answers, produced in parallel
```

```mermaid
flowchart LR
    START[START] --> FO[fan_out<br/>map]
    FO -->|Send| A1[answer<br/>worker 1]
    FO -->|Send| A2[answer<br/>worker 2]
    FO -->|Send| A3[answer<br/>worker 3]
    A1 --> RD[reduce<br/>gather]
    A2 --> RD
    A3 --> RD
    RD --> END[END]
    classDef map fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef work fill:#d4f4dd,stroke:#2e7d32,color:#000
    class FO,RD map
    class A1,A2,A3 work
```

*Notice: `Send` decides the number of parallel branches at runtime from state — you don't have to wire a fixed number of edges, which is what makes true map-reduce possible in a graph.*

### 6. Exact and semantic caching

```python
from langchain_core.globals import set_llm_cache
from langchain_community.cache import InMemoryCache, RedisSemanticCache
from langchain_openai import OpenAIEmbeddings

# (a) Exact-match cache: identical prompt strings return instantly.
set_llm_cache(InMemoryCache())

# (b) Semantic cache: paraphrases hit too, via embedding similarity.
set_llm_cache(
    RedisSemanticCache(
        redis_url="redis://localhost:6379",
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        score_threshold=0.2,   # lower = stricter match
    )
)
# Now llm.invoke("reset my password") and "how do I change my password"
# can resolve to the same cached answer — no model call.
```

### 7. Provider prompt caching (Anthropic `cache_control`)

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=1024)

# Mark a large, STABLE prefix as cacheable. Anthropic caches its prefill,
# so subsequent calls with the same prefix get faster TTFT and ~90% cheaper
# input tokens on the cached span. Keep volatile content AFTER this block.
LARGE_SYSTEM = "You are an expert on our 40-page returns policy...\n" * 200

messages = [
    SystemMessage(
        content=[
            {
                "type": "text",
                "text": LARGE_SYSTEM,
                "cache_control": {"type": "ephemeral"},  # cache breakpoint
            }
        ]
    ),
    HumanMessage("Can I return an opened item after 20 days?"),  # varies per request
]

resp = llm.invoke(messages)
# Inspect cache activity:
print(resp.usage_metadata)  # cache_creation / cache_read input token counts
```

Caching is a **prefix match**: any byte change before the breakpoint invalidates the cache. Put the frozen system prompt and few-shot examples first; put the user's varying question last.

### 8. Batching with `.abatch`

```python
import asyncio
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")

questions = ["Define ANN.", "Define HNSW.", "Define reranking.", "Define TTFT."]

async def run():
    # .abatch issues the calls concurrently (bounded by max_concurrency)
    # instead of awaiting each one sequentially.
    results = await llm.abatch(questions, config={"max_concurrency": 4})
    for q, r in zip(questions, results):
        print(q, "->", r.content[:40])

asyncio.run(run())
```

### 9. Retrieval speedups

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereRerank
from langchain.retrievers import ContextualCompressionRetriever

# Smaller embedding model: text-embedding-3-small is faster & cheaper than
# -large, with a small recall tradeoff you should measure on your data.
emb = OpenAIEmbeddings(model="text-embedding-3-small")

# FAISS uses an ANN index (HNSW available) — sublinear search vs brute force.
store = FAISS.from_texts(corpus, emb)

# Over-fetch cheaply with ANN, then rerank ONLY the top-k with the
# expensive cross-encoder. Reranking all candidates would dominate latency.
base = store.as_retriever(search_kwargs={"k": 25})
compressor = CohereRerank(model="rerank-english-v3.0", top_n=4)
retriever = ContextualCompressionRetriever(
    base_compressor=compressor, base_retriever=base
)

# Use async retrieval so it overlaps with other concurrent work.
docs = await retriever.ainvoke("How long is the return window?")
```

Key retrieval levers: **batch your embeddings** (`emb.embed_documents([...])` in one call, not a loop), use an **ANN/HNSW** index instead of brute-force search, **rerank only the top-k** ANN candidates, choose a **smaller embedding model** when recall allows, and call retrieval **async** so it overlaps the rest of the pipeline.

## 🌍 Real-World Connection

A production support assistant typically layers all of this: an exact + semantic cache catches the ~40% of repeat questions for free; remaining queries hit a router that sends FAQ-style questions to `gpt-4o-mini` and escalations to `gpt-4o`; retrieval over-fetches 25 candidates from an HNSW index and reranks only the top 4 with Cohere; the chosen model streams its answer so the user sees text in under a second. Each layer was added because a dashboard showed where the p95 was sitting — never speculatively.

## ✅ Best Practices

- **Measure first.** Instrument TTFT and total at p50/p95/p99 (LangSmith traces are ideal) before optimizing anything.
- **Stream by default** for any user-facing chat — it's the highest perceived-latency ROI for the least effort.
- **Trim and summarize** to keep prompts small; small prompts mean fast prefill.
- **Route** easy traffic to small models (`gpt-4o-mini`, `claude-haiku-4-5`); reserve large models for hard queries.
- **Parallelize independent work** with `RunnableParallel`; use `Send` for runtime fan-out.
- **Cache cheapest-first**: exact → semantic → prompt caching.
- **Rerank only the top-k**, batch embeddings, and prefer async retrieval.

## ❌ Anti-Patterns

- **Optimizing the average.** A great p50 hides a terrible p99 that defines the user's trust.
- **Reranking everything.** Running a cross-encoder over 100 candidates per query is a latency sink — rerank the top ~20–25 only.
- **One giant model for all traffic.** Paying `gpt-4o` latency for "what's your refund policy" is waste.
- **Volatile content before a prompt-cache breakpoint** (a timestamp, a UUID) — it silently invalidates the cache every request.
- **Sequential `await` in a loop** where `.abatch` / `RunnableParallel` would run concurrently.
- **Re-embedding documents one at a time** instead of one batched `embed_documents` call.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| Good total latency, app "feels" slow | Not streaming — user waits for the whole answer | Switch to `.astream` / `stream_mode="messages"` |
| p99 spikes to 10×+ p50 | Cold caches, retry storms, or rerank fallback | Pre-warm caches; cap retries; bound rerank candidates |
| Prompt cache never hits (`cache_read` is 0) | Volatile bytes (timestamp, UUID) before the breakpoint | Move volatile content after the last `cache_control` block |
| TTFT high even on short answers | Huge prompt → slow prefill | `trim_messages` / summarize; enable prompt caching |
| Retrieval dominates the trace | Reranking too many candidates, or sync embedding loop | Rerank top-k only; batch embeddings; go async |
| `Send` fan-out results are empty/overwrite | Reducer not set on the collected field | Annotate the field with `operator.add` |
| Semantic cache returns wrong answers | `score_threshold` too loose | Lower the threshold (stricter match); evaluate on real queries |

## 🛠️ Exercise / Mini-Challenge

Take a single-model RAG chain you've built and:

1. Add LangSmith tracing and record TTFT and total at p50/p95/p99 over 50 real queries.
2. Add a fast/slow router (`gpt-4o-mini` vs `gpt-4o`) and re-measure — what % of traffic went fast?
3. Change retrieval to over-fetch `k=25` from an HNSW index and rerank `top_n=4` with `CohereRerank`. Compare retrieval latency before/after.
4. Add an Anthropic prompt-cache breakpoint on your system prompt and confirm `cache_read_input_tokens > 0` on the second call.
5. Switch the user-facing response to `.astream`. Note the perceived-latency change even though total is unchanged.

**Stretch:** convert a fixed three-source retrieval into a LangGraph `Send` fan-out that dispatches one worker per sub-question generated at runtime.

## 🎯 Key Takeaways

- Latency is a **budget** split across network, retrieval, prompt build, TTFT, and generation — attack the biggest bucket.
- Report **p50/p95/p99**, not averages; the tail defines reliability.
- **Streaming** fixes perceived latency for free; **trimming/summarization** and **prompt caching** fix TTFT.
- **Routing** matches model cost to query difficulty; **parallelization** (`RunnableParallel`, `Send`) removes sequential waits.
- **Cache cheapest-first**: exact → semantic → provider prompt caching.
- Retrieval wins come from **HNSW/ANN**, **batched embeddings**, **rerank-top-k-only**, **smaller embedding models**, and **async**.

## 🔗 Related Topics

- [Scaling Considerations](./02-scaling-considerations.md) — throughput, concurrency, and horizontal scaling.
- [Cost Optimization](./04-cost-optimization.md) — the other side of the coin; caching and routing cut cost too.
- [Production Deployments](./01-production-deployments.md) — where you wire up tracing and monitoring.
- [Chains and LCEL](../01-langchain-core/06-chains-and-lcel.md) — `RunnableParallel`, `.batch`, `.astream`.
- [Advanced RAG](../02-rag/07-advanced-rag.md) — reranking, HNSW, and retrieval architecture in depth.
- [Context Engineering](../04-memory-and-context/06-context-engineering.md) — trimming and summarization strategies.

## 📚 Interview Notes / Further Reading

- Be ready to explain **TTFT vs total latency** and why streaming changes one but not the other.
- Know why you'd report **p99** alongside p50 — interviewers probe for tail-latency awareness.
- Explain the **three cache layers** and how prompt caching (prefix-match prefill reuse) differs from a response cache.
- Understand **HNSW**: a navigable small-world graph giving sublinear ANN search, the tradeoff being approximate (not exact) nearest neighbors.
- Articulate the **rerank-top-k** pattern: cheap ANN over-fetch + expensive cross-encoder (Cohere Rerank) on a small candidate set.
- Further reading: LangChain `trim_messages` and caching docs; LangGraph `Send` / map-reduce guide; Anthropic prompt caching docs; the FAISS/HNSW index documentation.
