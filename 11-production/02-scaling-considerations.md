# Scaling Considerations

> **Level:** 🔴 Advanced
> **Section:** 11-production · **Prerequisites:** [Production Deployments](./01-production-deployments.md), [Persistence](../07-langgraph-advanced/02-persistence.md)
> **You'll be able to:** Architect a LangGraph application that serves thousands of concurrent agent runs by going async, staying stateless, and pushing state, queues, and rate limits into shared infrastructure.

---

## 📌 What You'll Learn

- Why **async I/O** (asyncio + `.ainvoke`/`astream`) is the single biggest lever for LLM-bound workloads
- How to make replicas **stateless** so a load balancer can scale them horizontally (externalize state to Redis/Postgres checkpointers)
- When to push long agent runs onto **queues and background workers** (Celery / arq / Redis / LangGraph Server task queue)
- How to protect upstream APIs and tenants with **rate limiting** (token-bucket, per-tenant fairness)
- How to size **connection pools** for Postgres and vector stores so you don't exhaust them under load
- Where **caching** (in-memory, Redis, semantic) buys you the most
- How to handle **multi-tenancy** (isolation, fairness, noisy-neighbor) and **load balancing** (round-robin vs sticky vs stateless)

---

## 🧠 Intuition First (Why This Exists)

A single LLM call spends 95%+ of its wall-clock time *waiting* — for the model provider to think and stream tokens back. Your CPU is almost entirely idle during that wait. If you write synchronous code, one Python process can only babysit **one** request at a time: it blocks on the socket, doing nothing useful, while 200 ms to 30 s tick by.

That's the whole scaling story in one sentence: **LLM apps are I/O-bound, not CPU-bound.** Scaling them is about *overlapping waits*, not buying faster CPUs.

There are two ways to overlap waits:

1. **Concurrency inside one process** — `asyncio` lets one process keep hundreds of in-flight requests alive, switching to whichever one has data ready. Nearly free, but capped by one event loop.
2. **More processes/machines** — horizontal scaling. Cheap and unbounded *if* each replica is stateless and shares its state through external infrastructure.

Everything else in this lesson — checkpointers, queues, pools, rate limits, caches — exists to make those two strategies safe under real concurrency. The moment two replicas (or two coroutines) touch the same conversation, the same DB connection, or the same provider quota, you need a shared, coordinated place to put that state. Local memory is the enemy of scale.

> **Mantra:** *Go async first, stay stateless always, externalize everything shared, and queue anything slow.*

---

## 🏗️ Mental Model

Picture three layers. The **edge** terminates traffic and spreads it. The **compute** layer is a herd of identical, disposable replicas that hold *no* durable state. The **state** layer is the only place that remembers anything — and it's shared.

```mermaid
flowchart TD
    C[Clients<br/>web / API] --> LB[Load Balancer<br/>nginx / k8s Svc]
    LB --> R1[Replica 1<br/>stateless]
    LB --> R2[Replica 2<br/>stateless]
    LB --> R3[Replica N<br/>stateless]
    R1 --> RED[(Redis<br/>cache + queue)]
    R2 --> RED
    R3 --> RED
    R1 --> PG[(Postgres<br/>checkpointer)]
    R2 --> PG
    R3 --> PG
    R1 --> VEC[(Vector store<br/>pgvector / Qdrant)]
    R2 --> VEC
    R3 --> VEC
    classDef edge fill:#e3f2fd,stroke:#1565c0;
    classDef compute fill:#fff3e0,stroke:#e65100;
    classDef state fill:#e8f5e9,stroke:#2e7d32;
    class C,LB edge;
    class R1,R2,R3 compute;
    class RED,PG,VEC state;
```
*Notice: every replica is interchangeable. Kill any one and the LB reroutes — because all memory lives in the green shared layer, not in the orange replicas. That is what makes Kubernetes HPA autoscaling work.*

The key boundary is the line between orange and green. If a conversation, a counter, or a cache lives *inside* a replica, you cannot add a second replica without bugs. Push it green, and you can scale to N.

---

## ⚙️ How It Works

### 1. Async concurrency

`asyncio` runs a single-threaded **event loop**. When a coroutine awaits a network call, it yields control; the loop runs other ready coroutines. With LangChain, you flip to async simply by calling `.ainvoke()`, `.astream()`, `.abatch()` instead of their sync counterparts. The whole graph — nodes, tools, model calls, checkpointer writes — must be async end-to-end, or one blocking call stalls the entire loop.

### 2. Statelessness via external checkpointers

LangGraph stores conversation/graph state in a **checkpointer**. `MemorySaver` keeps it in process RAM — fine for a notebook, fatal for >1 replica (each replica sees a different history). Swap in `AsyncPostgresSaver` or a Redis-backed saver and *every* replica reads/writes the same `thread_id` state. Now a request for thread `abc` can land on any replica.

### 3. Queues for long runs

HTTP requests should be short. A 4-minute multi-tool agent run will time out at the LB and tie up a worker. Instead: the API **enqueues** a job (returns a `run_id` immediately), a **worker pool** pulls jobs from a broker (Redis/RabbitMQ) and executes the graph, writing results to a store. The client **polls** or receives a **webhook**.

### 4. Rate limiting & pooling

Providers enforce **RPM/TPM** quotas; databases have a hard `max_connections`. Both are finite shared resources. A **token-bucket** rate limiter smooths bursts to a sustainable rate; a **connection pool** caps and reuses DB/vector connections so 500 concurrent coroutines share, say, 20 connections instead of opening 500.

```mermaid
flowchart LR
    API[API<br/>enqueue job] -->|run_id| CL[Client]
    API --> BR[(Broker<br/>Redis / RabbitMQ)]
    BR --> W1[Worker 1]
    BR --> W2[Worker 2]
    BR --> W3[Worker N]
    W1 --> RS[(Result store<br/>Postgres / Redis)]
    W2 --> RS
    W3 --> RS
    CL -.poll / webhook.-> RS
    classDef api fill:#e3f2fd,stroke:#1565c0;
    classDef work fill:#fff3e0,stroke:#e65100;
    classDef store fill:#e8f5e9,stroke:#2e7d32;
    class API,CL api;
    class W1,W2,W3 work;
    class BR,RS store;
```
*Notice: the API never blocks on the agent. It hands off to the broker and returns instantly, so the request thread is freed in milliseconds while workers grind for minutes.*

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant Q as Broker (Redis)
    participant W as Worker
    participant S as Result Store
    C->>A: POST /runs (prompt)
    A->>Q: enqueue(job)
    A-->>C: 202 Accepted {run_id}
    Q->>W: deliver job
    W->>W: graph.ainvoke (minutes)
    W->>S: write result(run_id)
    loop until done
        C->>A: GET /runs/{run_id}
        A->>S: lookup(run_id)
        S-->>A: status / result
        A-->>C: pending → done
    end
    Note over W,C: or push a webhook instead of polling
```
*Notice: the slow work (the self-loop on W) happens entirely off the request path. The client's connection is never held open for the full run — it polls cheaply or waits for a webhook.*

---

## 💻 Code Examples

> All examples target **LangChain v0.3+ / LangGraph**. Secrets come from env vars — never hardcode keys.

### Example 1 — Async, concurrent agent runs

```python
# pip install langgraph langchain-anthropic
import asyncio
import os

from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

# Key read from ANTHROPIC_API_KEY env var by the SDK.
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


def get_time(_: str) -> str:
    """A trivial tool."""
    return "12:00 UTC"


agent = create_react_agent(model, tools=[get_time])


async def run_one(question: str) -> str:
    # .ainvoke yields the event loop while waiting on the model socket.
    result = await agent.ainvoke({"messages": [("user", question)]})
    return result["messages"][-1].content


async def main():
    questions = [f"What is {i} + {i}?" for i in range(50)]
    # 50 runs overlap their I/O waits — total time ~= ONE slow call,
    # not 50x. Synchronous code would take 50x longer.
    answers = await asyncio.gather(*(run_one(q) for q in questions))
    print(f"Completed {len(answers)} concurrent runs")


asyncio.run(main())
```

### Example 2 — Streaming asynchronously (`.astream`)

```python
async def stream_answer(question: str):
    # Stream tokens as they arrive; the loop stays free between chunks.
    async for chunk in agent.astream(
        {"messages": [("user", question)]},
        stream_mode="values",
    ):
        last = chunk["messages"][-1]
        print(last.content, end="", flush=True)
```

### Example 3 — Stateless replicas with `AsyncPostgresSaver`

```python
# pip install langgraph-checkpoint-postgres psycopg[binary,pool]
import os

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.prebuilt import create_react_agent
from langchain_anthropic import ChatAnthropic

DB_URI = os.environ["DATABASE_URL"]  # e.g. postgresql://user:pw@host:5432/app


async def build_app():
    # Async context-managed pool: shared across all requests on this replica.
    # ANY replica reading the same thread_id sees the same history.
    saver_cm = AsyncPostgresSaver.from_conn_string(DB_URI)
    checkpointer = await saver_cm.__aenter__()
    await checkpointer.setup()  # one-time: create checkpoint tables

    model = ChatAnthropic(model="claude-sonnet-4-6")
    agent = create_react_agent(model, tools=[], checkpointer=checkpointer)
    return agent


async def handle_request(agent, thread_id: str, text: str):
    # thread_id is the ONLY routing key needed. No local session state.
    config = {"configurable": {"thread_id": thread_id}}
    out = await agent.ainvoke({"messages": [("user", text)]}, config=config)
    return out["messages"][-1].content
```

> Swap `AsyncPostgresSaver` for a Redis checkpointer (`langgraph-checkpoint-redis`, `AsyncRedisSaver`) when you want lower-latency state and already run Redis. Postgres wins on durability and queryability; Redis wins on speed. See [Checkpointing](../07-langgraph-advanced/01-checkpointing.md).

### Example 4 — Rate limiting the model (token-bucket)

```python
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_anthropic import ChatAnthropic

# Classic token-bucket: refill 10 request-tokens/sec, burst up to 20.
# Every model call must acquire a token first, smoothing bursts.
rate_limiter = InMemoryRateLimiter(
    requests_per_second=10,
    check_every_n_seconds=0.1,
    max_bucket_size=20,
)

model = ChatAnthropic(
    model="claude-sonnet-4-6",
    rate_limiter=rate_limiter,  # applied to every .invoke/.ainvoke
)
```

> `InMemoryRateLimiter` is **per-process**. With N replicas your effective rate is N × the limit. For a *global* or *per-tenant* cap, back the bucket with Redis so all replicas share one counter:

```python
import time
import redis.asyncio as redis

r = redis.from_url(os.environ["REDIS_URL"])


async def allow(tenant_id: str, rate: int, burst: int) -> bool:
    """Distributed token-bucket via Redis. One bucket per tenant ->
    fairness: a noisy tenant can't drain another tenant's quota."""
    key = f"rl:{tenant_id}"
    now = time.time()
    # Lua-in-pipeline omitted for brevity; production code should run this
    # as an atomic Lua script to avoid races between read and write.
    bucket = await r.hgetall(key)
    tokens = float(bucket.get(b"tokens", burst))
    last = float(bucket.get(b"ts", now))
    tokens = min(burst, tokens + (now - last) * rate)  # refill
    if tokens < 1:
        return False
    await r.hset(key, mapping={"tokens": tokens - 1, "ts": now})
    await r.expire(key, 3600)
    return True
```

### Example 5 — Connection pooling (asyncpg)

```python
# pip install asyncpg
import os
import asyncpg

# ONE pool per replica, created at startup, reused by every coroutine.
# 500 concurrent requests share <=20 connections instead of opening 500
# (which would blow past Postgres max_connections instantly).
pool: asyncpg.Pool | None = None


async def init_pool():
    global pool
    pool = await asyncpg.create_pool(
        dsn=os.environ["DATABASE_URL"],
        min_size=5,
        max_size=20,        # cap! sum across replicas must stay < max_connections
        max_inactive_connection_lifetime=300,
    )


async def fetch_user(user_id: str):
    async with pool.acquire() as conn:   # borrow, auto-return to pool
        return await conn.fetchrow("SELECT * FROM users WHERE id = $1", user_id)
```

> When replica count × `max_size` approaches Postgres `max_connections`, put **pgbouncer** (transaction pooling mode) in front. It multiplexes thousands of client connections onto a handful of real ones.

### Example 6 — Caching layers

```python
# Tier 1: exact-match LLM cache (in-memory or Redis-backed)
from langchain_core.globals import set_llm_cache
from langchain_community.cache import RedisCache
import redis

set_llm_cache(RedisCache(redis.Redis.from_url(os.environ["REDIS_URL"])))
# Identical prompt+params -> served from Redis, zero provider cost/latency.

# Tier 2: semantic cache — hits "similar" prompts, not just identical.
from langchain_community.cache import RedisSemanticCache
from langchain_openai import OpenAIEmbeddings

set_llm_cache(
    RedisSemanticCache(
        redis_url=os.environ["REDIS_URL"],
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        score_threshold=0.1,  # how close counts as a hit (tune carefully!)
    )
)
```

> Caching trade-off: in-memory is fastest but per-replica (low hit rate, lost on restart); Redis is shared (high hit rate across replicas) at a network hop; semantic cache maximizes hits but risks returning a *wrong-but-similar* answer — never use it for personalized or stateful responses.

### Example 7 — Background-worker enqueue (arq)

```python
# pip install arq
# arq is asyncio-native, perfect for async LangGraph nodes.
from arq import create_pool
from arq.connections import RedisSettings

# --- worker.py ---
async def run_agent_job(ctx, thread_id: str, prompt: str):
    agent = ctx["agent"]  # built once in worker startup
    config = {"configurable": {"thread_id": thread_id}}
    out = await agent.ainvoke({"messages": [("user", prompt)]}, config=config)
    return out["messages"][-1].content


class WorkerSettings:
    functions = [run_agent_job]
    redis_settings = RedisSettings.from_dsn(os.environ["REDIS_URL"])
    max_jobs = 20  # concurrency cap per worker process

    @staticmethod
    async def on_startup(ctx):
        ctx["agent"] = await build_app()  # reuse pooled checkpointer


# --- api.py (FastAPI handler) ---
async def submit(thread_id: str, prompt: str):
    redis_pool = await create_pool(RedisSettings.from_dsn(os.environ["REDIS_URL"]))
    job = await redis_pool.enqueue_job("run_agent_job", thread_id, prompt)
    return {"run_id": job.job_id}  # 202 Accepted, returns immediately


async def status(run_id: str):
    redis_pool = await create_pool(RedisSettings.from_dsn(os.environ["REDIS_URL"]))
    from arq.jobs import Job
    job = Job(run_id, redis_pool)
    return {"status": (await job.status()).value, "result": await job.result_info()}
```

> Prefer **arq** for asyncio-native LangGraph; **Celery** is the battle-tested default (huge ecosystem, but built around sync workers — wrap async with care). **LangGraph Server** ships its own task queue and `/runs` API that does all of this for you — use it if you're not rolling your own. See [Long-Running Workflows](../07-langgraph-advanced/11-long-running-workflows.md).

---

## 🌍 Real-World Connection

A B2B "AI support agent" SaaS serves 300 enterprise tenants. Each agent run takes 8-40 s (RAG + multiple tool calls). The production shape:

- **nginx → Kubernetes Service** load-balances to 12 stateless FastAPI replicas; **HPA** scales 4→30 pods on p95 latency and queue depth.
- All conversation state lives in **AsyncPostgresSaver**; **pgbouncer** fronts Postgres so 30 pods × 20 pool connections don't exhaust `max_connections`.
- Synchronous chat (<10 s) runs inline with `.astream`; anything longer (batch report generation) is **enqueued to arq workers** backed by Redis, with results polled at `/runs/{id}`.
- A **Redis token-bucket keyed by `tenant_id`** enforces per-tenant TPM, so one tenant's bulk-import job can't starve everyone else (noisy-neighbor control).
- A **Redis exact-match cache** absorbs repeated FAQ-style prompts; semantic cache is deliberately *off* for personalized answers.

Net effect: a single tenant hammering the system degrades only their own quota, replicas restart with zero session loss, and the request path stays sub-second even while 40-second jobs churn in the background.

---

## ✅ Best Practices

- **Async end-to-end.** One sync DB driver or `time.sleep` in a node blocks the whole event loop. Audit for it.
- **Externalize all state day one.** Use `AsyncPostgresSaver`/Redis even in staging; never `MemorySaver` beyond a notebook.
- **One pool per replica, created at startup, capped.** Ensure `replicas × max_size < db max_connections`; add pgbouncer when it's close.
- **Rate-limit per tenant, not just globally** — and make distributed limits share one Redis counter.
- **Queue anything over ~10 s.** Keep the HTTP path short; return a `run_id` and poll/webhook.
- **Cache the cheap, identical, non-personalized stuff** in Redis so the hit is shared across replicas.
- **Make replicas disposable.** Graceful shutdown should drain in-flight requests; readiness probes gate traffic.
- **Set concurrency caps** (`max_jobs`, semaphores) so a replica fails predictably under overload instead of OOMing.

---

## ❌ Anti-Patterns

- **`MemorySaver` with >1 replica.** Each replica has a different history; users get amnesia at random. (See pitfalls table.)
- **Mixing sync and async** — calling a blocking `requests.get()` or `psycopg2` inside an async node. It silently serializes everything.
- **A new connection per request.** Exhausts the DB and adds TCP+TLS handshake latency to every call.
- **Sticky sessions to fake statefulness.** Pinning a user to a replica "so memory works" defeats horizontal scaling and breaks on redeploy.
- **One global rate limit for all tenants.** A single abusive tenant consumes the shared bucket and starves everyone (noisy neighbor).
- **Holding the HTTP connection open for a 5-minute run.** It times out at the LB, wastes a worker slot, and gives no retry path.
- **Semantic cache on personalized answers.** Returns a confidently wrong "close enough" response from another user/context.

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Conversation history "resets" randomly | `MemorySaver` across multiple replicas; LB sends thread to a different pod | Move to `AsyncPostgresSaver` / Redis checkpointer; route only by `thread_id` |
| Throughput doesn't improve with async | A blocking sync call (`requests`, `psycopg2`, `time.sleep`) inside a node stalls the loop | Replace with async equivalents (`httpx`, `asyncpg`, `asyncio.sleep`); profile with `asyncio` debug mode |
| `FATAL: too many connections` on Postgres | `replicas × pool max_size > max_connections` | Lower `max_size`, add **pgbouncer** (transaction mode), raise DB limit |
| 429 / rate-limit errors from provider | No limiter, or per-process limiter × N replicas exceeds quota | Add `InMemoryRateLimiter`; for global cap use a Redis token-bucket |
| One tenant slows everyone | Single global rate limit / shared queue, no fairness | Per-tenant token-bucket keyed by `tenant_id`; per-tenant queues or weighted fair scheduling |
| 504 Gateway Timeout on long runs | Agent run exceeds LB/proxy timeout on the request path | Enqueue to worker, return `run_id`, poll/webhook for result |
| Memory climbs then OOM under load | Unbounded concurrency; every request opens resources | Cap with `max_jobs`/`asyncio.Semaphore`; bound the pool; backpressure via queue |
| Cache returns stale/wrong answers | Semantic cache threshold too loose, or caching personalized output | Tighten `score_threshold`; cache only deterministic, non-personalized prompts |
| Latency spikes right after deploy | New pods cold (no warm pool/agent), or in-flight requests dropped | Warm pools/agent on startup; readiness probes + graceful drain |

---

## 🛠️ Exercise / Mini-Challenge

**Goal:** Turn a single-process toy into a horizontally scalable service.

1. **Async-ify:** Start from Example 1. Fire 100 concurrent runs with `asyncio.gather` and time it. Now insert a `time.sleep(2)` (blocking) into a tool and re-time — observe the collapse. Replace it with `await asyncio.sleep(2)` and confirm recovery. *Explain why.*
2. **Go stateless:** Wire in `AsyncPostgresSaver` (Example 3). Run **two** copies of your app on different ports behind a tiny nginx round-robin config. Send 5 messages on the same `thread_id` and confirm context survives across replicas.
3. **Queue it:** Add an arq worker (Example 7). Make `/submit` return a `run_id` instantly and `/status/{id}` report progress. Inject a 30-second sleep in the job and verify the API stays responsive.
4. **Be fair:** Add the Redis per-tenant token-bucket (Example 4). Hammer tenant A and confirm tenant B is unaffected.
5. **Stretch:** Add a Redis exact-match cache; measure hit-rate and latency on repeated prompts. Then try the semantic cache and find a `score_threshold` that doesn't return wrong answers.

**Success criteria:** killing one replica mid-conversation loses nothing; one tenant's load doesn't degrade another; a 30 s job never times out the API.

---

## 🎯 Key Takeaways

- LLM apps are **I/O-bound** — async concurrency is the cheapest, biggest win. Go async end-to-end or not at all.
- **Statelessness is the prerequisite for horizontal scaling.** Push state to a shared checkpointer (Postgres/Redis); keep replicas disposable.
- **Queue long runs.** Short request path, background workers (arq/Celery/LangGraph Server), poll or webhook for results.
- **Finite shared resources need governors:** token-bucket rate limits (per-tenant for fairness) and capped connection pools (pgbouncer at scale).
- **Cache the shared, identical, non-personalized** work in Redis; use semantic cache cautiously.
- Prefer **stateless + round-robin** over sticky sessions; let the state layer, not the LB, remember things.

---

## 🔗 Related Topics

- [Production Deployments](./01-production-deployments.md) — packaging, containers, deploy targets
- [Performance Optimization](./03-performance-optimization.md) — latency, streaming, batching
- [Cost Optimization](./04-cost-optimization.md) — token spend, model routing, caching economics
- [Enterprise Architectures](./06-enterprise-architectures.md) — multi-tenant reference designs
- [Persistence](../07-langgraph-advanced/02-persistence.md) — checkpointer internals
- [Checkpointing](../07-langgraph-advanced/01-checkpointing.md) — Postgres/Redis savers
- [Long-Running Workflows](../07-langgraph-advanced/11-long-running-workflows.md) — durable, resumable runs

---

## 📚 Interview Notes / Further Reading

**Interview-ready answers:**

- *"Why does async matter for LLM apps?"* They're I/O-bound — the process sits idle waiting on the provider. Async overlaps those waits so one process serves hundreds of concurrent requests; sync serves one.
- *"How do you scale a LangGraph app horizontally?"* Make replicas stateless by externalizing graph state to an `AsyncPostgresSaver`/Redis checkpointer, then put them behind a round-robin LB with HPA. Route by `thread_id`, never by replica.
- *"Sticky sessions or stateless?"* Stateless. Sticky sessions break on redeploy/scale-down and cap scaling; the shared state layer holds memory instead.
- *"How do you prevent noisy neighbors?"* Per-tenant token-bucket rate limits (shared via Redis) and per-tenant or weighted-fair queues so one tenant can't drain shared quota.
- *"Provider 429s under load — fix?"* Add a token-bucket rate limiter; make it global/per-tenant via Redis since per-process limiters multiply by replica count.
- *"DB connection exhaustion — fix?"* Cap pool `max_size`, ensure `replicas × max_size < max_connections`, front with pgbouncer in transaction mode.

**Further reading:** LangGraph persistence & checkpointer docs; LangGraph Server `/runs` task-queue API; `langchain_core.rate_limiters.InMemoryRateLimiter`; asyncpg & SQLAlchemy async pooling; pgbouncer transaction pooling; arq and Celery docs; Kubernetes HPA and readiness/liveness probes; Redis token-bucket (Lua) patterns.
