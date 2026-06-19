# 🚀 11 · Production

> **Section:** 11-production
> **Goal:** Take a working LangChain/LangGraph prototype and turn it into a **deployed, scalable, fast, affordable, secure, and enterprise-ready** service.

You've built chains, RAG pipelines, agents, and graphs. They work in your notebook. This section is about the gap between *"works on my machine"* and *"serves 10,000 users at 2 a.m. without paging you."*

Production LLM systems fail in ways notebooks never reveal: cold starts, timeouts on a 90-second agent run, a single tenant draining your token budget, a prompt-injection that exfiltrates another user's data, a latency p99 that makes the product feel broken. Each lesson here attacks one of those failure classes.

---

## 🗺️ The Deployment Journey

```mermaid
flowchart TD
    NB["📓 Notebook prototype<br/>(works for me)"] --> PKG["📦 Package & serve<br/>FastAPI · LangServe · Docker"]
    PKG --> SCALE["📈 Scale out<br/>stateless replicas · queues · pooling"]
    SCALE --> PERF["⚡ Performance<br/>streaming · routing · caching"]
    PERF --> COST["💰 Cost control<br/>tiering · cascades · budget guards"]
    COST --> SEC["🔒 Security<br/>injection · isolation · sandboxing"]
    SEC --> ENT["🏢 Enterprise architecture<br/>gateway · RBAC · governance · HA/DR"]

    classDef start fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef mid fill:#fff3cd,stroke:#f57f17,color:#000
    classDef end1 fill:#f8d7da,stroke:#c62828,color:#000
    class NB start
    class PKG,SCALE,PERF mid
    class COST,SEC,ENT end1
```
*Notice: each stage assumes the previous one. You cannot meaningfully optimize cost before you can deploy, and you cannot secure a system you cannot scale or observe.*

---

## 📂 Files in This Section

| # | File | What it covers | Level |
|---|------|----------------|-------|
| 01 | [Production Deployments](./01-production-deployments.md) | Packaging, FastAPI + LangServe endpoints, SSE streaming, Docker, secrets/config, health checks, CI/CD, LangGraph Platform | 🟡 |
| 02 | [Scaling Considerations](./02-scaling-considerations.md) | Async & concurrency, stateless horizontal scaling, queues & workers, rate limiting, connection pooling, caching, multi-tenancy, load balancing | 🔴 |
| 03 | [Performance Optimization](./03-performance-optimization.md) | Latency budgets, streaming, context trimming, model routing, parallelization, semantic/prompt caching, retrieval speedups | 🔴 |
| 04 | [Cost Optimization](./04-cost-optimization.md) | Token economics, cost drivers, model tiering & cascades, prompt caching, compression, batching, spend monitoring, budget guards | 🟡 |
| 05 | [Security Best Practices](./05-security-best-practices.md) | OWASP LLM Top 10, prompt injection, exfiltration, insecure tool use, excessive agency, sandboxing, authz, output handling | 🔴 |
| 06 | [Enterprise Architectures](./06-enterprise-architectures.md) | Reference architecture: gateway, RBAC, orchestration, model gateway, RAG layer, memory, observability, governance, HA/DR | 🔴 |

---

## 🧭 Recommended Reading Order

1. **Start with [01 · Deployments](./01-production-deployments.md)** — you need a deployable service before anything else matters.
2. **[02 · Scaling](./02-scaling-considerations.md)** — make that service survive concurrent load.
3. **[03 · Performance](./03-performance-optimization.md)** and **[04 · Cost](./04-cost-optimization.md)** are a pair — latency and dollars are the two axes you tune together. Read them back-to-back.
4. **[05 · Security](./05-security-best-practices.md)** — bolt this on *before* you expose tools and per-user data, not after an incident.
5. **[06 · Enterprise Architectures](./06-enterprise-architectures.md)** — synthesizes everything above into one annotated reference design.

```mermaid
flowchart LR
    L1["01 Deploy"] --> L2["02 Scale"]
    L2 --> L3["03 Perf"]
    L2 --> L4["04 Cost"]
    L3 --> L5["05 Security"]
    L4 --> L5
    L5 --> L6["06 Enterprise"]
```
*Notice: 03 and 04 branch from scaling and re-converge before security — they are siblings, not a sequence.*

---

## 🔗 Related Sections

- [10 · Observability & Evaluation](../10-observability-and-evaluation/) — you cannot operate what you cannot see; production assumes tracing & eval are already in place.
- [07 · LangGraph Advanced](../07-langgraph-advanced/) — durable execution and [production graph architectures](../07-langgraph-advanced/12-production-graph-architectures.md) underpin long-running deployments.
- [12 · Projects](../12-projects/) — apply this section in the [Enterprise Copilot](../12-projects/07-enterprise-copilot.md) and [Production RAG System](../12-projects/01-production-rag-system.md) builds.

---

*Previous: [10 · Observability & Evaluation](../10-observability-and-evaluation/) · Next: [12 · Projects](../12-projects/)*
