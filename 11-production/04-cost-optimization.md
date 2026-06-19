# Cost Optimization

> **Level:** 🟡 Intermediate
> **Section:** 11-production · **Prerequisites:** [Performance Optimization](./03-performance-optimization.md), [Observability](../10-observability-and-evaluation/02-observability.md)
> **You'll be able to:** Drive down the dollar cost of an LLM application without sacrificing quality, using token economics, model tiering, caching, and budget guards.

## 📌 What You'll Learn

- Why **output tokens cost more than input tokens**, and what that means for prompt design
- The four big **cost drivers**: long context, retries, agent loops, and bloated histories
- **Model tiering / cascades** — try a cheap model first, escalate only when needed
- **Prompt caching** (Anthropic `cache_control`, OpenAI automatic caching) and answer caching (exact + semantic)
- **Batching** and **retrieval-instead-of-stuffing** as structural savings
- How to **monitor spend** (LangSmith cost tracking, per-tenant attribution) and enforce **budget guards** (hard caps, quotas, circuit breakers)
- A full **worked cost example** showing where the dollars go and how caching + tiering cut the bill

---

## 🧠 Intuition First (Why This Exists)

Imagine you run a busy restaurant kitchen. Every dish (request) costs you ingredients (input tokens) and chef time to plate it (output tokens). Plating is the slow, expensive part — a chef hand-finishing each plate costs far more than the raw ingredients. If a customer orders the same prep base every time (a shared sauce), you'd be foolish to re-make it from scratch on every ticket; you keep it warm on the line and ladle from it (prompt caching). And you wouldn't send your three-Michelin-star chef to slice a lemon — you'd hand the simple jobs to a line cook (model tiering) and only escalate the truly hard plates upstairs.

LLM cost works the same way. **The model charges you per token, and generation (output) is priced 4–5× higher than reading (input)** because generating each token is an autoregressive forward pass, while reading the prompt is a single parallelizable pass. A naive app pays full price for every token on every call: it re-sends a 20K-token system prompt 10,000 times a day, lets agents loop seven times when two would do, and asks the flagship model to classify "is this spam: yes/no." Cost optimization is the discipline of *not paying for work you've already done or didn't need to do*.

The stakes are real: at scale, the difference between a tiered+cached pipeline and a naive one is often **5–10× on the monthly bill** — the gap between a viable product and one that bleeds money.

---

## 🏗️ Mental Model

Think of every dollar leaving your account as flowing through four taps. Most teams obsess over the model choice (one tap) and ignore the other three.

```mermaid
pie showData
    title Where the dollars go (typical naive agent)
    "Output tokens (generation)" : 42
    "Long context re-sent each turn" : 28
    "Retries & failed calls" : 12
    "Agent loop / tool round-trips" : 18
```

*Notice: output tokens and re-sent context dominate — together ~70% of spend. You attack those first, not the per-token model price.*

The core levers, in order of usual impact:

```mermaid
flowchart LR
    A[Incoming<br/>request] --> B{Answer<br/>cached?}
    B -->|hit| Z[Return<br/>cached]
    B -->|miss| C{Context<br/>stable?}
    C -->|yes| D[Prompt<br/>cache prefix]
    C -->|no| E[Retrieve<br/>not stuff]
    D --> F[Cheap<br/>model first]
    E --> F
    F --> G{Confident?}
    G -->|yes| Z
    G -->|no| H[Escalate to<br/>strong model]
    H --> Z

    classDef cheap fill:#d4f4dd,stroke:#2d8a4e,color:#000
    classDef pricey fill:#f9d6d5,stroke:#c0392b,color:#000
    classDef cache fill:#d6e4f9,stroke:#2d5f8a,color:#000
    class Z,D,F,B cheap
    class H pricey
    class E cache
```

*Notice: the expensive model (red) is the last resort, reached only after caching, retrieval, and the cheap model all fail to satisfy the request.*

---

## ⚙️ How It Works

### 1. Token economics: input vs output

You are billed separately for **input tokens** (everything you send: system prompt, history, RAG context, user message) and **output tokens** (what the model generates). Output is pricier because each generated token requires a full forward pass; input is processed in parallel.

Illustrative example rates (prices change — always check the provider's pricing page):

| Model | Input $/1M | Output $/1M | Notes |
|---|---|---|---|
| Claude Haiku 4.5 | $1.00 | $5.00 | cheap tier |
| Claude Sonnet 4.6 | $3.00 | $15.00 | mid tier |
| Claude Opus 4.8 | $5.00 | $25.00 | strong tier |
| GPT-4o-mini (illustrative) | $0.15 | $0.60 | cheap tier |
| GPT-4o (illustrative) | $2.50 | $10.00 | strong tier |

> ⚠️ These are **illustrative example rates** for teaching. Output is consistently ~4–5× the input rate across providers — design around that ratio, not the absolute numbers.

**Implication:** asking for a 2,000-token essay costs far more than feeding in a 2,000-token document. Capping `max_tokens`, requesting terse output, and using structured outputs are the cheapest wins.

### 2. The cost drivers

- **Context length** — re-sending a long system prompt and full history on every turn. Input tokens are cheap *per token* but you pay them *every call*.
- **Retries** — a failed parse, a tool error, or a rate-limit retry doubles (or worse) the cost of that turn.
- **Agent loops** — each ReAct iteration is a full LLM call carrying the entire growing scratchpad. A 7-step loop can cost 7× a single answer.
- **Long histories** — a chat that's run for 50 turns re-sends all 50 turns of context every new message unless you trim or summarize.
- **Large RAG context** — stuffing 20 retrieved chunks "to be safe" when 3 would answer the question.

### 3. Model tiering & cascades

Run the **cheap model first**. If it answers confidently, you're done at ~1/5 the cost. If its confidence is low (low logprobs, an explicit "I'm not sure," a failed validation, or a router classification), **escalate** to the strong model. Real workloads are heavily skewed toward easy requests, so a cascade often serves 70–90% of traffic on the cheap tier.

### 4. Prompt caching

Providers can cache a **prefix** of your prompt so repeated calls reuse it at a steep discount:

- **Anthropic** — explicit `cache_control: {"type": "ephemeral"}` on the last stable block. Cache **reads cost ~0.1× input** (a ~90% discount); cache **writes cost ~1.25×** (5-min TTL) or **~2×** (1-hour TTL). Break-even is ~2 requests on the 5-min TTL.
- **OpenAI** — **automatic** prompt caching for prompts over ~1024 tokens; cached input tokens are discounted (commonly ~50%) with no code change.

Caching is a **prefix match**: any byte change anywhere in the prefix invalidates everything after it. Keep stable content (frozen system prompt, deterministic tool list) first; put volatile content (timestamps, the user's question) last.

### 5. Answer caching (exact + semantic)

Cache the *final answer*, not just the prompt prefix:

- **Exact cache** — hash the normalized request; identical requests return instantly at $0.
- **Semantic cache** — embed the query and return a previous answer if a prior query is within a similarity threshold. Catches paraphrases ("reset my password" ≈ "how do I change my password") but risks false hits — tune the threshold and scope per tenant.

### 6. Batching

Latency-tolerant work (nightly summarization, bulk classification, evals) can go through a **Batch API** at a **~50% discount**. You submit many requests, poll, and collect results within (typically) an hour.

### 7. Retrieval instead of stuffing

Don't paste a 100-page manual into the prompt. **Retrieve** the 3 relevant chunks. This cuts input tokens by orders of magnitude and usually *improves* answer quality (less distraction). See [Context Engineering](../04-memory-and-context/06-context-engineering.md).

### 8. Monitoring & budget guards

You can't optimize what you can't measure. **LangSmith** tracks token counts and cost per run; `usage_metadata` on every response gives you per-call counts. Attribute spend **per tenant** so one heavy user doesn't silently sink the budget. Then enforce: **hard caps** (refuse past a daily ceiling), **per-user quotas**, and **circuit breakers** (trip the whole pipeline to a degraded/cached mode when spend spikes).

---

## 💻 Code Examples

### Tracking usage and cost (LangChain v0.3+)

`response.usage_metadata` carries token counts on every AIMessage. For aggregate tracking, use the callback handler.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import UsageMetadataCallbackHandler

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=512)

# Per-call: usage_metadata is attached to the response
resp = llm.invoke("Summarize the theory of relativity in two sentences.")
print(resp.usage_metadata)
# {'input_tokens': 14, 'output_tokens': 48, 'total_tokens': 62,
#  'input_token_details': {'cache_read': 0, 'cache_creation': 0}}

# Aggregate across many calls with a callback handler
callback = UsageMetadataCallbackHandler()
llm.invoke("First question", config={"callbacks": [callback]})
llm.invoke("Second question", config={"callbacks": [callback]})
print(callback.usage_metadata)   # totals grouped by model name
```

```python
# Convert tokens to dollars with your (illustrative) rate card
RATES = {  # ($/token input, $/token output) — EXAMPLE RATES, prices change
    "claude-sonnet-4-6": (3.00 / 1e6, 15.00 / 1e6),
    "claude-haiku-4-5":  (1.00 / 1e6,  5.00 / 1e6),
    "claude-opus-4-8":   (5.00 / 1e6, 25.00 / 1e6),
}

def cost_usd(model: str, usage: dict) -> float:
    in_rate, out_rate = RATES[model]
    return usage["input_tokens"] * in_rate + usage["output_tokens"] * out_rate

print(f"${cost_usd('claude-sonnet-4-6', resp.usage_metadata):.6f}")
```

### A model cascade (cheap first, escalate on low confidence)

```python
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

cheap  = ChatOpenAI(model="gpt-4o-mini", max_tokens=400)
strong = ChatOpenAI(model="gpt-4o", max_tokens=800)
# could equally escalate to ChatAnthropic(model="claude-opus-4-8")

def confident(answer: str) -> bool:
    """Cheap, deterministic confidence check. Replace with a validator,
    JSON-schema parse, logprob threshold, or a tiny router classifier."""
    low_signals = ("i'm not sure", "i don't know", "cannot determine", "unclear")
    return len(answer) > 0 and not any(s in answer.lower() for s in low_signals)

def answer_with_cascade(question: str) -> tuple[str, str]:
    first = cheap.invoke([HumanMessage(question)])
    if confident(first.content):
        return first.content, "gpt-4o-mini"          # ~1/15th the cost
    # escalate only when the cheap model wasn't trusted
    second = strong.invoke([HumanMessage(question)])
    return second.content, "gpt-4o"

text, served_by = answer_with_cascade("What is 2+2?")
print(served_by, "->", text)
```

> Tip: a *router* (a tiny classifier or a Haiku-class model deciding "easy/hard") can pick the tier up front, avoiding even the cheap-model call on obviously hard requests.

### Prompt caching with `cache_control` (Anthropic)

Cache a large, stable system prompt so repeated calls read it at ~0.1× cost.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage

LARGE_POLICY = open("support_policy.md").read()  # e.g. 20K tokens, rarely changes

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=512)

system = SystemMessage(content=[
    {
        "type": "text",
        "text": LARGE_POLICY,
        "cache_control": {"type": "ephemeral"},   # cache this stable prefix
    }
])

def ask(question: str):
    resp = llm.invoke([system, HumanMessage(question)])  # volatile part LAST
    u = resp.usage_metadata
    # First call writes the cache (~1.25x); later calls read it (~0.1x)
    print("cache_creation:", u["input_token_details"].get("cache_creation"))
    print("cache_read:",     u["input_token_details"].get("cache_read"))
    return resp.content

ask("Can a customer return an opened item?")   # writes cache
ask("What is the refund window for electronics?")  # reads cache — ~90% cheaper input
```

> OpenAI requires **no code change** — prompts over ~1024 tokens are cached automatically and the discount shows up in billing. Keep your stable prefix byte-identical to get hits.

### Answer caching with `set_llm_cache` (exact)

```python
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from langchain_openai import ChatOpenAI

set_llm_cache(SQLiteCache(database_path=".llm_cache.db"))  # process-wide

llm = ChatOpenAI(model="gpt-4o-mini")
llm.invoke("What is the capital of France?")   # hits the API, caches result
llm.invoke("What is the capital of France?")   # served from cache — $0, instant
```

For paraphrase matching, swap in a semantic cache:

```python
from langchain_community.cache import RedisSemanticCache
from langchain_openai import OpenAIEmbeddings

set_llm_cache(RedisSemanticCache(
    redis_url="redis://localhost:6379",
    embedding=OpenAIEmbeddings(),
    score_threshold=0.05,   # tighter = fewer false hits; tune carefully
))
```

> ⚠️ Semantic-cache false hits return a *wrong* answer cheaply. Scope caches per tenant, never cache personalized or time-sensitive answers, and keep the threshold conservative.

### A simple per-tenant budget guard

```python
import time, threading

class BudgetGuard:
    """Hard cap + per-tenant daily quota + a crude circuit breaker."""
    def __init__(self, global_daily_cap=500.0, per_tenant_cap=5.0):
        self.global_daily_cap = global_daily_cap
        self.per_tenant_cap = per_tenant_cap
        self._spend = {}              # tenant -> usd today
        self._global = 0.0
        self._tripped = False
        self._lock = threading.Lock()

    def check(self, tenant: str):
        with self._lock:
            if self._tripped:
                raise RuntimeError("Circuit breaker open: spend spike detected.")
            if self._global >= self.global_daily_cap:
                raise RuntimeError("Global daily budget exhausted.")
            if self._spend.get(tenant, 0.0) >= self.per_tenant_cap:
                raise RuntimeError(f"Tenant {tenant} quota exhausted.")

    def record(self, tenant: str, usd: float):
        with self._lock:
            self._spend[tenant] = self._spend.get(tenant, 0.0) + usd
            self._global += usd
            # trip if a single tenant blows 2x its cap in one burst
            if self._spend[tenant] > 2 * self.per_tenant_cap:
                self._tripped = True

guard = BudgetGuard()

def guarded_call(tenant: str, question: str):
    guard.check(tenant)                                  # refuse before spending
    answer, model = answer_with_cascade(question)
    # estimate cost from usage_metadata in real code; constant here for brevity
    guard.record(tenant, usd=0.0008)
    return answer
```

> In production, back this with Redis (atomic counters + TTL for daily reset) instead of in-process dicts, and feed `record()` the real `cost_usd(...)` computed from `usage_metadata`.

---

## 🌍 Real-World Connection

- A customer-support bot answers 90% of tickets from a **semantic answer cache** + Haiku-class model, escalating only the 10% novel/complex tickets to Opus. The bill is dominated by the 10%, not the 90%.
- A document-Q&A product caches its 30K-token policy manual via `cache_control`; every user question after the first pays ~0.1× for that prefix. With thousands of daily questions, prompt caching alone cuts the monthly bill by more than half.
- An overnight enrichment job (classify 200K records) runs through the **Batch API** at 50% off, because no one is waiting on the result in real time.
- A SaaS platform attributes spend **per tenant** in LangSmith and bills usage-based pricing on top — turning the cost line into a revenue line.

---

## ✅ Best Practices

- **Measure first.** Wire up `usage_metadata` / LangSmith cost tracking before optimizing — guesses are usually wrong about where the money goes.
- **Cut output tokens.** Cap `max_tokens`, ask for terse/structured output. Output is the priciest token type.
- **Cache the stable prefix.** Freeze your system prompt and tool list; put volatile content last so caches actually hit.
- **Tier aggressively.** Default to the cheap model; escalate only on a concrete low-confidence signal.
- **Retrieve, don't stuff.** Pull 3 relevant chunks, not 30 "just in case."
- **Batch the patient work.** Anything not user-facing-realtime goes through the Batch API.
- **Attribute per tenant.** Cost without ownership is cost you can't control.
- **Guard the budget.** Hard caps + per-user quotas + a circuit breaker prevent a runaway loop or abusive user from a surprise five-figure bill.

---

## ❌ Anti-Patterns

- **Using the flagship model for everything**, including yes/no classification.
- **Re-sending the full history every turn** with no trimming, summarization, or caching.
- **Letting agents loop unbounded** — no max-iteration cap, no early-exit on success.
- **Stuffing massive RAG context** "to be safe," paying for tokens the model ignores.
- **Caching personalized or time-sensitive answers** — fast, cheap, and *wrong*.
- **Breaking prompt caches accidentally** — interpolating `datetime.now()` or a request UUID into the system prompt invalidates the cached prefix every call.
- **Optimizing blind** — tuning prompts for cost with no measurement of actual spend.

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| Bill far higher than token math suggests | Paying full output rate on long generations; agent loops re-sending scratchpad | Cap `max_tokens`; bound agent iterations; check loop counts in LangSmith |
| Prompt cache never hits (`cache_read` always 0) | A silent invalidator in the prefix (timestamp, UUID, unsorted JSON, varying tool order) | Freeze the prefix; move volatile content after the cache breakpoint; serialize tools deterministically |
| Semantic cache returns wrong answers | Similarity threshold too loose; cross-tenant leakage | Tighten threshold; scope cache keys per tenant; never cache personalized content |
| Cascade escalates almost every request | Confidence check too strict, or cheap model genuinely too weak for the task mix | Loosen the check; add a router; or accept that this workload needs the stronger tier |
| One tenant blows the whole budget | No per-tenant attribution or quota | Track spend per tenant; enforce per-user quotas + a circuit breaker |
| Cache write cost exceeds savings | Caching a prefix used only once, or 1-hour TTL with too few reads | Only cache prefixes reused ≥2× (5-min) or ≥3× (1-hour); don't cache one-shot prompts |

---

## 🛠️ Exercise / Mini-Challenge

You run a Q&A bot serving **50,000 requests/day**. Each request currently sends a **15,000-token** system prompt + context and generates a **300-token** answer, all on Sonnet 4.6 (illustrative: $3/1M input, $15/1M output).

1. Compute the current daily cost.
2. You add `cache_control` to the 15K-token prefix (which is identical across requests). Assume cache reads cost 0.1× input. Estimate the new input cost (ignore the one-time write).
3. You add a cascade: 80% of requests are answered by Haiku 4.5 ($1/1M in, $5/1M out) and only 20% reach Sonnet. Combine with caching. What's the new daily cost?

<details>
<summary>Show solution</summary>

**Step 1 — baseline (Sonnet, no caching):**
- Input: 15,000 × $3/1M = $0.045/req → ×50,000 = **$2,250/day**
- Output: 300 × $15/1M = $0.0045/req → ×50,000 = **$225/day**
- **Total ≈ $2,475/day**

**Step 2 — prompt caching the 15K prefix (reads at 0.1×):**
- Input now ≈ 15,000 × ($3/1M × 0.1) = $0.0045/req → ×50,000 = **$225/day**
- Output unchanged = $225/day
- **Total ≈ $450/day** (an ~82% cut — caching attacks the dominant input cost)

**Step 3 — add the cascade on top of caching:**
- 80% on Haiku: input 15,000 × ($1/1M × 0.1) = $0.0015 + output 300 × $5/1M = $0.0015 → $0.003/req × 40,000 = **$120/day**
- 20% on Sonnet (cached): $0.0045 + $0.0045 = $0.009/req × 10,000 = **$90/day**
- **Total ≈ $210/day**

From **$2,475 → $210/day** — roughly a **12× reduction** — by combining prompt caching and tiering, without touching the quality of answers on hard requests.

</details>

---

## 🎯 Key Takeaways

- **Output tokens cost ~4–5× input tokens** — design to generate less.
- The biggest dollars hide in **re-sent context, retries, and agent loops**, not the per-token model price.
- **Model cascades** serve most traffic cheaply and escalate only the hard cases.
- **Prompt caching** discounts cached input ~90% (Anthropic) or ~50% (OpenAI auto); keep the prefix byte-stable.
- **Answer caching, batching, and retrieval** are structural savings — they remove work entirely.
- **You can't optimize blind**: track `usage_metadata` / LangSmith cost per tenant, then enforce caps, quotas, and circuit breakers.

---

## 🔗 Related Topics

- [Performance Optimization](./03-performance-optimization.md) — latency and throughput, the sibling concern to cost
- [Scaling Considerations](./02-scaling-considerations.md) — cost behavior under load
- [Security Best Practices](./05-security-best-practices.md) — abuse prevention ties into budget guards
- [LangSmith](../10-observability-and-evaluation/01-langsmith.md) — cost dashboards and per-run token tracking
- [Observability](../10-observability-and-evaluation/02-observability.md) — instrumenting spend
- [Context Engineering](../04-memory-and-context/06-context-engineering.md) — retrieval-instead-of-stuffing and history trimming

---

## 📚 Interview Notes / Further Reading

**Common interview questions:**
- *Why are output tokens more expensive than input tokens?* → Generation is autoregressive (one forward pass per token); input is processed in parallel in a single pass.
- *How does prompt caching save money, and how do you break it accidentally?* → It discounts a reused prefix (~0.1× read on Anthropic); any byte change in the prefix (timestamp, UUID, reordered JSON) invalidates the cache.
- *Design a cost-efficient pipeline for a support bot.* → Answer cache (exact + semantic) → retrieval over RAG → cheap-model cascade with confidence-gated escalation → prompt caching on the stable prefix → per-tenant budget guards.
- *Exact vs semantic cache trade-off?* → Exact is safe but only catches identical requests; semantic catches paraphrases but can return wrong answers — tune threshold, scope per tenant, never cache personalized data.
- *How do you stop one user from blowing the budget?* → Per-tenant attribution + per-user quotas + a circuit breaker on spend spikes.

**Further reading:**
- Anthropic prompt caching docs (`cache_control`, ephemeral cache, TTLs and read/write pricing)
- OpenAI automatic prompt caching and Batch API documentation
- LangChain caching guide (`set_llm_cache`, `SQLiteCache`, semantic caches)
- LangSmith cost & token usage tracking docs
- Provider pricing pages (always verify current rates — the numbers in this lesson are illustrative)
