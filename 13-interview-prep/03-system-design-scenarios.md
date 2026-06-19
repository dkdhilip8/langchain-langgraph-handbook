# System Design Scenarios — Model Answers

> **Level:** 🔴 Advanced
> **Section:** 13-interview-prep · **Prerequisites:** [11-production](../11-production/), [12-projects](../12-projects/), [10-observability-and-evaluation](../10-observability-and-evaluation/)
> **You'll be able to:** structure and deliver an LLM-system-design interview — requirements, architecture, trade-offs, scaling/cost/security, and evaluation.

---

## 🧭 How to Attack Any LLM Design Question

Use this 6-step skeleton out loud; it signals seniority more than any single technical detail.

```mermaid
flowchart LR
    R["1. Clarify<br/>requirements & scale"] --> A["2. High-level<br/>architecture"]
    A --> D["3. Key decisions<br/>& trade-offs"]
    D --> S["4. Scale / cost /<br/>latency"]
    S --> Sec["5. Security &<br/>safety"]
    Sec --> E["6. Eval &<br/>monitoring"]
```
*Notice: always end on evaluation — "how do you know it works?" is the question behind the question.*

**Clarifying questions to always ask:** How many docs / QPS / users? Latency SLA? Accuracy bar and tolerance for hallucination? Budget? Data freshness/update frequency? Multi-tenant / data isolation? Languages? Online vs batch?

---

## Scenario 1 — Production RAG Chatbot over 10M Documents

**Requirements.** Answer questions over 10M enterprise docs, cite sources, p95 < 3s, fresh within minutes of doc updates, minimize hallucination.

**Architecture.**
```mermaid
flowchart TB
    subgraph Ingest[Ingestion - async/batch]
        SRC["Sources (S3, Confluence, DBs)"] --> CDC["Change capture / queue"]
        CDC --> CHK["Structure-aware chunking"] --> EMB1["Embed (batch)"]
        EMB1 --> VDB[("Vector DB + metadata<br/>HNSW, sharded")]
        CHK --> BM[("BM25 / keyword index")]
    end
    subgraph Serve[Query - online]
        U["User"] --> GW["API gateway / auth"]
        GW --> CACHE{"Semantic cache hit?"}
        CACHE -- yes --> ANS
        CACHE -- no --> RW["Query rewrite / expand"]
        RW --> HYB["Hybrid retrieve (dense+BM25)"]
        VDB --> HYB
        BM --> HYB
        HYB --> RR["Cross-encoder rerank top-50→5"]
        RR --> CTX["Build context + filters (tenant, ACL)"]
        CTX --> LLM["LLM (stream)"]
        LLM --> ANS["Answer + citations"]
    end
```
*Notice: ingestion is decoupled and async; the query path adds hybrid retrieval, reranking, and a semantic cache.*

**Key decisions & trade-offs.**
- **Chunking:** structure-aware (headings/sections) + parent-document retrieval — embed small chunks for precision, return parents for context.
- **Hybrid + rerank:** dense alone misses IDs/exact terms; BM25 catches them; a cross-encoder reranker is the single highest-ROI quality lever.
- **Citations & faithfulness:** require the model to cite chunk ids; post-check groundedness to suppress unsupported claims.
- **Freshness:** event-driven incremental indexing (CDC) instead of nightly rebuilds.

**Scale / cost / latency.** 10M chunks → sharded HNSW (Qdrant/Pinecone/Milvus); batch embeddings; **semantic cache** for repeated queries (huge cost win); stream tokens for low TTFT; route simple queries to a cheaper model. Pre-compute/cache embeddings; reranker only on the top-50 candidates.

**Security.** Per-tenant/ACL metadata filters applied *at retrieval* (never rely on the prompt for isolation); PII handling; prompt-injection defenses on retrieved content; audit logs.

**Eval.** Golden Q→relevant-doc set for recall@k/MRR; RAGAS-style faithfulness/answer-relevance (LLM-judge) in CI; online thumbs + deflection rate; trace everything in LangSmith.
🔗 [12-projects/01-production-rag-system.md](../12-projects/01-production-rag-system.md) · [02-rag/07-advanced-rag.md](../02-rag/07-advanced-rag.md)

---

## Scenario 2 — Autonomous Research Agent

**Requirements.** Given a question, search the web/internal sources, synthesize a cited report, run minutes, handle dead ends, stay within a budget.

**Architecture (LangGraph).**
```mermaid
stateDiagram-v2
    [*] --> Plan
    Plan --> Search: subqueries
    Search --> Read
    Read --> Reflect
    Reflect --> Search: gaps remain
    Reflect --> Write: enough evidence
    Write --> Critique
    Critique --> Search: weak/uncited
    Critique --> [*]: report ready
```
*Notice: plan → gather → reflect loop with a critique gate; loops are why this is a graph, not a chain.*

**Key decisions & trade-offs.** Plan-and-execute (decompose into subquestions) for breadth; **reflection loop** to find gaps; **bounded iterations + token budget** to prevent runaway cost; checkpointing so a long run survives crashes; consider supervisor multi-agent (planner / searcher / writer / critic) if a single agent's context gets unwieldy — at the cost of more calls and harder eval.

**Scale / cost / latency.** Parallelize independent subqueries (fan-out via `Send`); cache search/tool results; cheap model for search/triage, strong model for synthesis (model tiering); cap recursion.

**Security.** Sandbox tools, allow-list domains, treat fetched web content as untrusted (injection), rate-limit external APIs.

**Eval.** Report-level rubric (coverage, correctness, citation accuracy) via LLM-judge; trajectory eval (did it take sensible steps?); track tool-call counts and cost per run.
🔗 [12-projects/04-research-agent.md](../12-projects/04-research-agent.md) · [08-multi-agent-systems/06-research-agents.md](../08-multi-agent-systems/06-research-agents.md)

---

## Scenario 3 — Multi-Tenant Enterprise Copilot

**Requirements.** One copilot serving many companies; strict data isolation; per-tenant knowledge + tools/permissions; SSO; auditability; SLAs.

**Architecture.**
```mermaid
flowchart TB
    U["User (SSO)"] --> GW["Gateway: authn/z, tenant resolve"]
    GW --> RBAC["Per-tenant config: tools, models, ACLs"]
    RBAC --> AG["Agent graph (LangGraph)"]
    AG --> RET["Tenant-scoped retrieval (namespace filter)"]
    AG --> TOOLS["Permissioned tools (per-role)"]
    RET --> VDB[("Vector DB: per-tenant namespace/index")]
    AG --> CKPT[("Postgres checkpointer: thread per user")]
    AG --> AUDIT["Audit log / LangSmith trace (tenant tag)"]
```
*Notice: tenant identity is resolved at the gateway and enforced at every data/tool boundary — defense in depth.*

**Key decisions & trade-offs.** **Isolation model:** namespace-per-tenant (cheaper, shared infra) vs index/DB-per-tenant (stronger isolation, more ops) — choose by compliance needs. Enforce ACLs at the **retrieval and tool layer**, never via prompt. Per-tenant prompts/tools/model tier via config. Postgres checkpointer for durable, multi-replica sessions.

**Scale / cost / latency.** Stateless app replicas behind a load balancer + shared Postgres/vector store; per-tenant rate limits and quotas; model tiering and caching; noisy-neighbor protection.

**Security.** SSO/OIDC, RBAC, row/namespace-level access control, encryption at rest/in transit, PII redaction, full audit trail, prompt-injection + tool allow-lists, human approval for sensitive actions.

**Eval.** Per-tenant eval sets; online quality dashboards segmented by tenant; guardrail/violation monitoring; cost attribution per tenant.
🔗 [12-projects/07-enterprise-copilot.md](../12-projects/07-enterprise-copilot.md) · [11-production/06-enterprise-architectures.md](../11-production/06-enterprise-architectures.md)

---

## Scenario 4 — Long-Running Approval Workflow

**Requirements.** An agent drafts an action (refund, contract clause, deployment); a human must approve before execution; approval may take hours/days; must survive restarts; full audit.

**Architecture.**
```mermaid
stateDiagram-v2
    [*] --> Draft
    Draft --> AwaitApproval: interrupt(payload)
    AwaitApproval --> Execute: Command(resume="approve")
    AwaitApproval --> Revise: Command(resume="reject+notes")
    Revise --> AwaitApproval
    Execute --> [*]
```
*Notice: the wait is an `interrupt`; state lives in a durable checkpointer while no process runs.*

**Key decisions & trade-offs.** Use LangGraph **`interrupt()`** for the approval gate; **PostgresSaver** so state persists across the (possibly multi-day) wait without keeping a process alive; resume via webhook/UI with `Command(resume=...)`. Keep the execute node **idempotent** (durable execution may re-run a node after a crash). Capture approver identity + decision in the audit log.

**Scale / cost / latency.** No compute consumed while waiting (event-driven resume); thread-per-workflow; horizontal app scaling on shared Postgres.

**Security.** AuthZ on who can approve; immutable audit log; least-privilege execution tools; signed/verified resume requests.

**Eval.** Track approval rates, time-to-decision, override/rejection reasons, and post-execution outcome correctness.
🔗 [12-projects/09-long-running-agent-workflow.md](../12-projects/09-long-running-agent-workflow.md) · [07-langgraph-advanced/09-human-approval-flows.md](../07-langgraph-advanced/09-human-approval-flows.md) · [07-langgraph-advanced/10-durable-execution.md](../07-langgraph-advanced/10-durable-execution.md)

---

## Scenario 5 — Make an Existing RAG System Cheaper & Faster

**Requirements.** Quality is fine but it's too slow (p95 6s) and too expensive. Cut both without hurting answer quality.

**Levers, ordered by ROI.**
```mermaid
flowchart LR
    C["Semantic cache<br/>(repeat queries)"] --> T["Model tiering<br/>(cheap router → strong model)"]
    T --> P["Prompt compression<br/>(rerank → fewer chunks)"]
    P --> S["Stream tokens<br/>(lower perceived latency)"]
    S --> B["Batch & async embeds"]
    B --> Q["Quantized / smaller embeddings"]
```
*Notice: caching and model tiering usually deliver the biggest wins before you touch the model itself.*

**Key decisions & trade-offs.**
- **Semantic cache** for repeated/near-duplicate queries — biggest single cost cut; risk: stale answers (TTL/invalidate on re-index).
- **Model tiering:** classify query difficulty; route easy ones to a small/cheap model, hard ones to the flagship. Risk: misroutes — tune the router and monitor.
- **Context reduction:** rerank then send only top-3–5 chunks instead of 10 — fewer input tokens, often *better* answers (less noise).
- **Streaming:** doesn't reduce total latency but slashes **perceived** latency (TTFT).
- **Prompt caching** (provider-side) for stable system prompts/few-shot.
- **Quantize/shrink embeddings** to cut vector-store memory and ANN latency.

**Eval.** A/B the changes against your golden set — verify quality holds while tracking $/query and p95. Never optimize cost blind to quality.
🔗 [11-production/03-performance-optimization.md](../11-production/03-performance-optimization.md) · [11-production/04-cost-optimization.md](../11-production/04-cost-optimization.md)

---

## Scenario 6 — Evaluate & Monitor an Agent in Production

**Requirements.** A deployed agent; you must know if it's working, catch regressions, and debug failures.

**Architecture.**
```mermaid
flowchart TB
    PROD["Prod traffic"] --> TR["LangSmith tracing (every run)"]
    TR --> ON["Online metrics: success, latency, cost, tool errors"]
    TR --> FB["User feedback (thumbs / corrections)"]
    TR --> SAMP["Sample + label → grow eval dataset"]
    SAMP --> OFF["Offline eval suite (CI gate)"]
    OFF --> CI["Block deploy on regression"]
    ON --> ALERT["Alerts / dashboards"]
```
*Notice: production traces feed the offline eval set — a flywheel, not a one-time test.*

**Key decisions & trade-offs.** **Offline** (pre-deploy, on a curated dataset, deterministic-ish, gates CI) vs **online** (real traffic, real distribution, but noisy/lagging). You need both. **Eval methods:** exact/heuristic match (cheap, narrow), **LLM-as-judge** (flexible, scalable, but needs calibration and can be biased), human review (gold but expensive — use for spot-checks and judge calibration). For agents, evaluate **final answer + trajectory** (did it use the right tools in a sensible order?).

**Metrics.** Task success rate, faithfulness/groundedness (RAG), tool-call error rate, hallucination/guardrail violations, p50/p95 latency, cost per run, recursion/iteration counts.

**Security/safety monitoring.** Guardrail violation tracking, PII leakage detection, prompt-injection attempt logging, anomaly alerts.
🔗 [10-observability-and-evaluation/04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md) · [10-observability-and-evaluation/01-langsmith.md](../10-observability-and-evaluation/01-langsmith.md)

---

## Scenario 7 — Conversational AI Assistant with Tools & Memory

**Requirements.** A chat assistant that holds multi-turn context, remembers users across sessions, calls tools (calendar, search, CRM), streams responses, scales to many concurrent users.

**Architecture.**
```mermaid
flowchart TB
    U["User"] --> WS["WebSocket / streaming API"]
    WS --> AG["ReAct agent graph"]
    AG --> STM["Short-term: checkpointed thread (Postgres)"]
    AG --> LTM["Long-term: Store (per-user facts, semantic search)"]
    AG --> TOOLS["Tools: calendar / search / CRM"]
    AG --> TRIM["Context manager: trim + summarize history"]
    AG --> LLM["LLM (stream tokens)"]
```
*Notice: two memory systems — checkpointer (this session) and Store (across sessions) — plus active context trimming.*

**Key decisions & trade-offs.** `create_react_agent` for the tool loop; **PostgresSaver** for durable per-user threads; **Store** for cross-session long-term memory (preferences, history) with semantic retrieval; **trim/summarize** to stay in budget (keep system + recent verbatim, summarize the rest). Stream `messages` mode for low TTFT.

**Scale / cost / latency.** Stateless replicas + shared Postgres; per-user rate limits; summarize proactively to cap token growth; model tiering for cheap intents.

**Security.** Tool permission scoping per user, PII handling in long-term memory, injection defenses, human approval for high-impact tool actions (e.g., sending emails, payments).

**Eval.** Multi-turn conversation eval, tool-selection accuracy, memory-recall correctness, online satisfaction + retention.
🔗 [12-projects/03-ai-assistant.md](../12-projects/03-ai-assistant.md) · [04-memory-and-context/03-long-term-memory.md](../04-memory-and-context/03-long-term-memory.md)

---

## 🎯 Key Takeaways
- Always: clarify scale/SLA/budget → architecture → trade-offs → scale/cost/security → **eval**.
- RAG quality = retrieval quality: hybrid + rerank + structure-aware chunking; enforce tenant ACLs at retrieval, never in the prompt.
- Loops/HITL/durability ⇒ LangGraph + Postgres checkpointer; keep nodes idempotent.
- Biggest cost/latency wins: semantic cache, model tiering, context reduction, streaming.
- "How do you know it works?" — offline CI eval + online monitoring, fed by traced production traffic.

## 🔗 Related Topics
- [01-core-concepts-qa.md](./01-core-concepts-qa.md) · [02-langgraph-qa.md](./02-langgraph-qa.md) · [04-rapid-fire-flashcards.md](./04-rapid-fire-flashcards.md)
- Deep dives: [11-production](../11-production/), [12-projects](../12-projects/), [10-observability-and-evaluation](../10-observability-and-evaluation/)
