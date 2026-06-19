# Enterprise Architectures

> **Level:** 🔴 Advanced
> **Section:** 11-production · **Prerequisites:** [Production Deployments](./01-production-deployments.md), [Scaling Considerations](./02-scaling-considerations.md), [Security Best Practices](./05-security-best-practices.md)
> **You'll be able to:** Design a full, layered reference architecture for an enterprise LLM/agent platform — gateway to HA/DR — and reason about build-vs-buy at each layer, including where LangGraph Platform fits.

---

## 📌 What You'll Learn

- The **eleven layers** of a production-grade LLM/agent platform and what each one is responsible for.
- How a single request flows through ingress, auth, redaction, orchestration, model routing, retrieval, and audit — and back.
- Where **LangGraph** (durable, checkpointed orchestration) sits relative to a **model gateway** (LiteLLM), **guardrails** (Presidio), **authz** (OPA/Cerbos), and **observability** (LangSmith, OpenTelemetry).
- Concrete code for the load-bearing pieces: a provider-agnostic model gateway with `.with_fallbacks()`, a PII redaction step, an audit-logging callback, and a LangGraph graph wired to a Postgres checkpointer + store.
- The **build-vs-buy** decision at every layer, and the compliance/HA-DR posture (SOC 2, GDPR, HIPAA, multi-AZ, RTO/RPO) an enterprise expects.

---

## 🧠 Intuition First (Why This Exists)

A demo agent is one Python file calling one model. An **enterprise** agent platform is the same idea wrapped in ten concentric rings of "what happens when this goes wrong, who is allowed to do this, what did we promise the auditor, and how do we keep serving when a region dies."

Think of it like a **bank branch** versus a lemonade stand. The lemonade stand is the model call. The branch adds: a locked front door (gateway/WAF), an ID check at the counter (auth/RBAC), a teller who follows a script and writes everything in a ledger (orchestration + audit), a vault with redundant copies (stores + DR), cameras (observability), and a compliance officer who can prove every transaction followed the rules (governance).

None of these rings make the lemonade better. They make it *trustable at scale by people who will sue you*. The whole discipline of enterprise architecture is deciding **which rings you build yourself and which you buy** — because every ring is a system someone has to operate at 3 a.m.

The key insight: **the LLM is the cheapest, most replaceable part of the stack.** The expensive, durable parts are the orchestration state, the governance trail, and the failover machinery. Design those first; treat the model as a swappable backend behind a gateway.

---

## 🏗️ Mental Model

Picture eleven layers stacked from the public internet down to the durable stores, with two cross-cutting planes (observability and governance) touching every layer:

```mermaid
flowchart TD
    subgraph EDGE["🌐 Edge"]
        U[Client / App] --> GW
    end

    subgraph L1["1 · Gateway / API"]
        GW[Ingress<br/>TLS · WAF<br/>API keys · rate limit]
    end

    subgraph L2["2 · Auth & RBAC"]
        AUTH[OIDC / OAuth2<br/>roles · per-user scopes]
    end

    subgraph L3["3 · Orchestration"]
        LG[LangGraph<br/>durable · checkpointed]
    end

    subgraph L4["4 · Model Gateway"]
        MG[Provider routing<br/>fallback · budget]
    end

    subgraph L5["5 · RAG / Knowledge"]
        RAG[Retrieve · rerank<br/>ground answers]
    end

    subgraph DATA["Stores"]
        VS[(6 · Vector +<br/>metadata)]
        MEM[(7 · Memory<br/>checkpointer + store)]
    end

    subgraph CROSS["Cross-cutting planes"]
        OBS[8 · Observability & Eval<br/>LangSmith · OTel]
        GRD[9 · Guardrails<br/>input/output safety]
        GOV[10 · Governance<br/>PII · audit · residency]
    end

    GW --> AUTH --> LG
    LG --> MG
    LG --> RAG
    RAG --> VS
    LG --> MEM
    MG -.token usage.-> OBS
    LG -.traces.-> OBS
    LG --> GRD
    LG -.every step.-> GOV

    subgraph HADR["11 · HA / DR"]
        AZ[Multi-AZ / multi-region<br/>failover · backups · RTO/RPO]
    end
    HADR -.hosts.-> L1
    HADR -.hosts.-> L3
    HADR -.hosts.-> DATA

    classDef edge fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
    classDef gw fill:#fce4ec,stroke:#c2185b,color:#880e4f
    classDef auth fill:#f3e5f5,stroke:#7b1fa2,color:#4a148c
    classDef orch fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    classDef model fill:#fff3e0,stroke:#ef6c00,color:#e65100
    classDef rag fill:#e0f7fa,stroke:#00838f,color:#006064
    classDef store fill:#ede7f6,stroke:#512da8,color:#311b92
    classDef cross fill:#fffde7,stroke:#f9a825,color:#f57f17
    classDef hadr fill:#efebe9,stroke:#4e342e,color:#3e2723
    class U,EDGE edge
    class GW gw
    class AUTH auth
    class LG orch
    class MG model
    class RAG rag
    class VS,MEM store
    class OBS,GRD,GOV cross
    class AZ hadr
```

*Notice: the orchestration layer (LangGraph) is the hub — it talks to the model gateway, RAG, memory, guardrails, and emits to both cross-cutting planes. Everything funnels through it, which is exactly why it must be **durable and checkpointed**: it holds the state of in-flight work.*

The mental shortcut: **request flows down-and-back through layers 1→9; layers 8 (observability) and 10 (governance) watch every layer; layer 11 (HA/DR) is the substrate the whole stack runs on.**

---

## ⚙️ How It Works

We walk the layers in request order. For each: what it does, the canonical tool, and the build-vs-buy call.

### Layer 1 — Gateway / API (Ingress)

The single front door. Responsibilities: **TLS termination**, a **WAF** (block injection, bot, and L7 DoS patterns), **API-key / token presentation**, coarse **rate limiting**, and request size caps. In Kubernetes this is typically an ingress controller (NGINX, Envoy Gateway, or a cloud ALB) plus a managed WAF (AWS WAF, Cloudflare).

- **Why separate from auth:** the gateway answers "is this request well-formed and not obviously hostile?" — a cheap, stateless check — before the more expensive identity check runs.
- **Build vs buy:** **Buy.** Cloud WAF + managed ingress is a solved problem; rolling your own edge security is a liability.

### Layer 2 — Auth & RBAC

Identity and authorization. Use **OIDC/OAuth2** (Auth0, Okta, Keycloak, or your IdP) to authenticate; map the verified identity to **roles** and **per-user scopes**. Authorization decisions — "can this user invoke this agent / read this document / call this tool?" — belong in a dedicated **policy engine** like **OPA (Open Policy Agent)** or **Cerbos**, not scattered through application `if` statements.

- The scope from this layer is what later layers filter on: a user's `groups` claim becomes the metadata filter on vector search (layer 6) and the allowlist of tools the agent may call (layer 3).
- **Build vs buy:** **Buy the IdP, buy or self-host the policy engine.** Never build your own crypto/token handling.

### Layer 3 — Orchestration (LangGraph)

The brain. **LangGraph** models the agent as a graph of nodes (steps) and edges (control flow), with state persisted at every super-step via a **checkpointer**. This is what makes the platform *durable*: if a node crashes, a region fails over, or a human-in-the-loop pause spans days, the graph resumes from the last checkpoint instead of restarting.

- Enterprise-critical features: **interrupts** (human approval gates), **time-travel** (replay/branch from any checkpoint), **threads** (one conversation = one checkpointed thread), and **subgraphs** (compose specialist agents — see [Supervisor Patterns](../08-multi-agent-systems/02-supervisor-patterns.md)).
- **Build vs buy:** **Build on LangGraph (the library), and consider buying LangGraph Platform** (managed deployment, persistence, and a task queue) — see the dedicated section below.

### Layer 4 — Model Gateway / Abstraction

Never let application code import a single provider SDK directly. Put a **provider-agnostic gateway** in front: it routes by model name, applies **fallbacks** (primary → secondary on error/timeout), enforces **per-tenant rate and budget limits**, and centralizes API keys. **LiteLLM** is the de-facto open-source choice (an OpenAI-compatible proxy in front of 100+ providers); LangChain's own `.with_fallbacks()` and `init_chat_model` give you the same abstraction in-process.

- Why it matters: a provider outage or price change becomes a config edit, not a code migration. Budget control here prevents a runaway agent from spending your annual model budget in an afternoon — see [Cost Optimization](./04-cost-optimization.md).
- **Build vs buy:** **Buy/adopt LiteLLM** as a proxy for org-wide control; use `.with_fallbacks()` in-process for per-graph resilience.

### Layer 5 — RAG / Knowledge Layer

Grounds answers in your data: **chunk → embed → retrieve → rerank → inject**. The enterprise concerns are *freshness* (incremental re-indexing), *access control* (retrieval must respect the layer-2 scope — never return a document the user can't see), and *attribution* (cite sources for auditability). A reranker (Cohere Rerank, a cross-encoder) materially improves precision over raw vector similarity.

- **Build vs buy:** **Build the pipeline, buy the components** (embedding model, reranker, vector DB).

### Layer 6 — Vector & Metadata Stores

Where embeddings and their metadata live. **pgvector** (Postgres extension) is the pragmatic enterprise default — one database to operate, transactional metadata alongside vectors, and it co-locates with your checkpointer. Dedicated stores (Pinecone, Weaviate, Qdrant, Milvus) win at very large scale or for advanced filtering. **Metadata is load-bearing**: it carries the ACL tags that enforce per-user access at retrieval time.

- **Build vs buy:** **Buy/adopt.** Start with pgvector; graduate to a dedicated store only when scale demands it.

### Layer 7 — Memory Store (short- & long-term)

Two distinct things, often conflated:

- **Short-term / thread memory** = the **checkpointer** (conversation state within a thread).
- **Long-term / cross-thread memory** = the **store** (facts, preferences, summaries that persist across conversations, namespaced per user).

LangGraph gives you `PostgresSaver` (checkpointer) and `PostgresStore` (store) as first-class primitives. Both should be backed by managed, backed-up Postgres.

- **Build vs buy:** **Buy the database (managed Postgres), use LangGraph's built-in saver/store.**

### Layer 8 — Observability & Eval

You cannot operate what you cannot see. **LangSmith** gives you LLM-native tracing (every node, prompt, token, and tool call as a nested trace), datasets, and **evals** (offline regression + online scoring). Export infra-level metrics via **OpenTelemetry** to your existing stack (Prometheus/Grafana, Datadog). Dashboards track latency p50/p95/p99, token spend per tenant, error rates, and eval scores over time. See [LangSmith](../10-observability-and-evaluation/01-langsmith.md).

- **Build vs buy:** **Buy LangSmith for LLM traces/evals; reuse your existing OTel/metrics stack for infra.**

### Layer 9 — Guardrails (Input/Output Safety)

Bidirectional safety. **Input** guardrails: prompt-injection detection, jailbreak filtering, off-topic rejection. **Output** guardrails: toxicity, hallucination/grounding checks, PII leakage, format validation. Tools: NVIDIA NeMo Guardrails, Guardrails AI, or LLM-as-judge checks. These run as nodes in the LangGraph graph so a failed guardrail can route to a refusal or a human.

- **Build vs buy:** **Mix.** Buy a framework, but author domain-specific rules yourself.

### Layer 10 — Data Governance & Compliance

The audit-ready plane. **PII detection & redaction** (Microsoft **Presidio**) on inputs *and* outputs; **immutable audit logs** of every request, decision, and model call; **data residency** (route EU users to EU regions/models); **retention** (TTL on conversations and logs); and the controls that satisfy **SOC 2, GDPR, and HIPAA** (encryption at rest/in transit, access logging, BAAs with model vendors, right-to-erasure tooling).

- This is the layer that turns "we have an AI feature" into "we can sell it to a regulated enterprise."
- **Build vs buy:** **Buy detection (Presidio), build the policy and the audit schema** to your compliance regime.

### Layer 11 — HA / DR

Keep serving through failure. **Multi-AZ** for the always-on stack (stateless gateway/orchestration replicas behind a load balancer, Postgres with synchronous standby across AZs); **multi-region** for disaster recovery (async replica + DNS failover). Define your **RTO** (recovery time objective — how fast you're back) and **RPO** (recovery point objective — how much data you can lose). For an LLM platform: stateless layers are trivially multi-AZ; the **checkpointer/store database is the thing whose RTO/RPO actually matters** — back it up continuously, test restores.

- **Build vs buy:** **Buy managed multi-AZ databases and load balancers; build the runbooks and test the failover.**

### Data Flow with Governance

Here is one request threading the governance and audit controls — the diagram every compliance reviewer wants to see:

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant GW as Gateway<br/>(WAF/TLS)
    participant AZ as AuthZ<br/>(OPA)
    participant PII as PII Redactor<br/>(Presidio)
    participant LG as LangGraph<br/>(orchestrate)
    participant MG as Model GW<br/>(+fallback)
    participant AUD as Audit Log<br/>(immutable)

    C->>GW: HTTPS + API key
    GW->>GW: TLS · WAF · rate limit
    GW->>AZ: verify token · scopes
    AZ-->>GW: allow (role, scope)
    GW->>PII: raw prompt
    PII->>AUD: log redaction event
    PII->>LG: redacted prompt
    LG->>AUD: log: thread, node, decision
    LG->>MG: route model call
    MG-->>LG: response (primary or fallback)
    LG->>PII: scrub output PII
    LG->>AUD: log: tokens, model, cost
    LG-->>C: safe response
    Note over AUD: every step persisted<br/>for SOC2 / GDPR audit
```

*Notice: PII redaction happens **before** the prompt reaches orchestration or any model, and again on the way out — and every hop writes to the immutable audit log. Authorization runs before any data is touched. This ordering is the whole compliance story.*

---

## 💻 Code Examples

The four load-bearing pieces. All secrets come from the environment; nothing is hardcoded.

### 1. Model Gateway: provider-agnostic with fallback

A single function returns a configured model with an automatic fallback chain. Application code never names a provider.

```python
import os
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.runnables import Runnable

def get_chat_model(*, temperature: float = 0.0) -> Runnable:
    """Return a provider-agnostic chat model with automatic fallback.

    Primary: Anthropic Claude Sonnet. Fallback: OpenAI GPT-4o.
    Keys are read from ANTHROPIC_API_KEY / OPENAI_API_KEY in the env.
    """
    primary = ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=temperature,
        max_retries=2,
        timeout=30,
        api_key=os.environ["ANTHROPIC_API_KEY"],
    )
    fallback = ChatOpenAI(
        model="gpt-4o",
        temperature=temperature,
        max_retries=2,
        timeout=30,
        api_key=os.environ["OPENAI_API_KEY"],
    )
    # On any error/timeout from primary, transparently retry on fallback.
    return primary.with_fallbacks([fallback])

# Usage — the caller has no idea which provider answered.
model = get_chat_model()
# answer = model.invoke("Summarize our Q3 refund policy.")
```

In a larger org you would point both `ChatAnthropic` and `ChatOpenAI` at a **LiteLLM** proxy `base_url`, centralizing keys, budgets, and per-tenant rate limits in one place — but `.with_fallbacks()` already gives you resilience in-process.

### 2. PII Redaction Step (input & output)

Wrap Presidio in a plain callable so it can be a node in any graph or a step in any chain.

```python
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

_analyzer = AnalyzerEngine()
_anonymizer = AnonymizerEngine()

def redact_pii(text: str, language: str = "en") -> str:
    """Detect and replace PII (names, emails, SSNs, cards, phones...)
    with typed placeholders, e.g. '<EMAIL_ADDRESS>'."""
    results = _analyzer.analyze(text=text, language=language)
    return _anonymizer.anonymize(text=text, analyzer_results=results).text

# redact_pii("Email john@acme.com about card 4111 1111 1111 1111")
# -> "Email <EMAIL_ADDRESS> about card <CREDIT_CARD>"
```

This single function is used twice in the request flow: on the inbound prompt (before it ever reaches a model) and on the outbound response (to stop leakage). It is the concrete implementation of layer 10.

### 3. Audit-Logging Callback

A LangChain callback handler captures every model call — tokens, model, latency — and emits a structured, immutable audit record. Attach it via `config={"callbacks": [...]}` so it fires for every node automatically.

```python
import json
import logging
import time
from typing import Any
from langchain_core.callbacks import BaseCallbackHandler

audit = logging.getLogger("audit")  # ship this to an append-only sink

class AuditCallback(BaseCallbackHandler):
    """Emit one immutable audit record per LLM call."""

    def __init__(self, *, user_id: str, thread_id: str) -> None:
        self.user_id = user_id
        self.thread_id = thread_id
        self._t0: float = 0.0

    def on_llm_start(self, serialized: dict, prompts: list[str], **kw: Any) -> None:
        self._t0 = time.monotonic()

    def on_llm_end(self, response: Any, **kw: Any) -> None:
        usage = {}
        try:
            usage = response.llm_output.get("token_usage", {})  # provider-dependent
        except AttributeError:
            pass
        audit.info(json.dumps({
            "event": "llm_call",
            "user_id": self.user_id,
            "thread_id": self.thread_id,
            "latency_ms": round((time.monotonic() - self._t0) * 1000),
            "tokens": usage,
            "ts": time.time(),
        }))

    def on_llm_error(self, error: BaseException, **kw: Any) -> None:
        audit.error(json.dumps({
            "event": "llm_error",
            "user_id": self.user_id,
            "thread_id": self.thread_id,
            "error": str(error),
            "ts": time.time(),
        }))
```

In production you would *also* enable LangSmith tracing (set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`) for the rich nested view; the callback above guarantees a self-owned, append-only record that survives independent of any vendor.

### 4. LangGraph Graph with Postgres Checkpointer + Store

The orchestration core wired for enterprise persistence — short-term memory (checkpointer) and long-term memory (store), both on Postgres.

```python
import os
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

DB_URI = os.environ["DATABASE_URL"]  # e.g. postgresql://user:pass@host:5432/app

class State(TypedDict):
    messages: Annotated[list, add_messages]

def assistant(state: State, *, store) -> dict:
    model = get_chat_model()  # the gateway from example #1
    # (optional) consult long-term store for user facts:
    # facts = store.search(("facts", user_id), query=state["messages"][-1].content)
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}

builder = StateGraph(State)
builder.add_node("assistant", assistant)
builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)

# Open managed Postgres-backed persistence. .setup() creates tables on first run.
with (
    PostgresStore.from_conn_string(DB_URI) as store,
    PostgresSaver.from_conn_string(DB_URI) as checkpointer,
):
    store.setup()
    checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer, store=store)

    config = {
        "configurable": {"thread_id": "user-42-conv-7"},
        "callbacks": [AuditCallback(user_id="user-42", thread_id="user-42-conv-7")],
    }
    # result = graph.invoke(
    #     {"messages": [("user", redact_pii("Hi, I'm John (john@acme.com)"))]},
    #     config=config,
    # )
```

Because state is checkpointed in Postgres per `thread_id`, this graph survives process restarts, supports human-in-the-loop interrupts, and can be deployed across multiple AZs all pointing at the same HA database — see [Production Graph Architectures](../07-langgraph-advanced/12-production-graph-architectures.md).

---

## 🌍 Real-World Connection

A regulated fintech building a customer-support copilot ends up with exactly this stack: Cloudflare WAF in front of an Envoy ingress; Okta for OIDC and Cerbos for "can this agent of this tier touch this account?"; a LangGraph supervisor delegating to billing/fraud/docs subagents, checkpointed in RDS Postgres; LiteLLM brokering Claude and GPT-4o with a hard monthly budget per business unit; pgvector holding policy docs tagged by entitlement; Presidio scrubbing account numbers in and out; LangSmith for traces and weekly eval runs against a golden dataset; and an immutable audit table that the SOC 2 auditor queries directly. When `us-east-1` had a partial outage, traffic failed over to `us-west-2` and in-flight conversations *resumed from their last checkpoint* — that resilience is the entire reason the orchestration state lives in a replicated database rather than in memory. See the capstone [Enterprise Copilot](../12-projects/07-enterprise-copilot.md) for the full build.

---

## ✅ Best Practices

- **Make the model swappable.** Always go through a gateway (`.with_fallbacks()` or LiteLLM); never `import openai` in business logic.
- **Persist orchestration state in a managed, replicated database.** The checkpointer is your most precious stateful component — treat it like a financial ledger.
- **Redact PII at the boundary, both directions**, before anything reaches a model or a log.
- **Authorize before you retrieve.** The layer-2 scope must become the metadata filter on every vector query — retrieval is an access-control surface.
- **Separate the audit trail from the observability trail.** LangSmith is for debugging; an immutable, self-owned log is for compliance. Keep both.
- **Define RTO/RPO numbers explicitly** and rehearse failover. An untested DR plan is a hope, not a plan.
- **Push policy out of code** into OPA/Cerbos so security can change rules without a redeploy.
- **Buy the commodity rings (WAF, IdP, managed DB); build only what is your differentiation** (the agent logic, the domain guardrails, the audit schema).

---

## ❌ Anti-Patterns

- **Calling a provider SDK directly in node code.** One outage or deprecation and you're rewriting application logic under pressure.
- **In-memory checkpointing in production.** `MemorySaver` is for notebooks; a pod restart silently drops every conversation.
- **Authorization scattered as `if user.role == "admin"` checks.** Impossible to audit, easy to get wrong, no central policy view.
- **Logging raw prompts/responses with PII into your general log stream.** Instant GDPR/HIPAA violation and a discovery nightmare.
- **Retrieving across all documents then filtering in the prompt.** The model has already seen data the user can't access — the leak already happened.
- **Treating LangSmith traces as your audit log.** Vendor retention windows and access controls are not your compliance retention policy.
- **Single-region everything with a "we'll add DR later."** "Later" arrives as an outage.
- **Building your own WAF / token crypto / TLS handling.** This is undifferentiated heavy lifting with catastrophic failure modes.

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| Conversations reset after a deploy | `MemorySaver` (or no checkpointer) in prod | Wire `PostgresSaver` + managed Postgres; key by `thread_id` |
| Fallback never triggers | Error caught inside the node, not surfaced | Let exceptions propagate so `.with_fallbacks()` can see them; tune `timeout`/`max_retries` |
| User sees another tenant's documents | Retrieval not filtered by auth scope | Apply layer-2 scope as a metadata filter on the vector query |
| PII appears in logs | Redaction only on input, or logging before redaction | Redact input **and** output; never log the raw text |
| Audit log has gaps | Callback attached per-call, not per-graph | Pass callbacks in `config` so every node inherits them |
| Model budget blown overnight | No per-tenant budget enforcement | Enforce budgets at the model gateway (LiteLLM); alert at thresholds |
| Failover loses hours of conversation | RPO too loose / async-only replication | Synchronous standby across AZs for the checkpointer DB |
| Latency p99 spikes under load | Synchronous embedding/rerank in the hot path | Cache embeddings; async re-index; see [Performance Optimization](./03-performance-optimization.md) |
| `setup()` fails on read-replica | Checkpointer pointed at a read-only endpoint | Point writes at the primary; replicas for reads only |

---

## 🛠️ Exercise / Mini-Challenge

**Goal:** assemble a minimal but correctly-layered slice of the reference architecture.

1. Take the four code blocks above and wire them into one runnable script: a request that flows `redact_pii` → LangGraph node → `get_chat_model` (with the `AuditCallback` attached via `config`) → `redact_pii` on the output.
2. Add a **second node before the assistant** that simulates authorization: it reads a `role` from the graph state and routes to the assistant only if `role in {"agent", "admin"}`, otherwise to an END node returning a refusal. (This is your layer-2 stand-in as a graph node.)
3. Run the same `thread_id` twice with different inputs and confirm the second run *remembers* the first via the Postgres checkpointer.
4. **Stretch:** point `get_chat_model` at a local LiteLLM proxy instead of the providers directly, and observe that your application code did not change at all — that is the value of the gateway layer.

**Success looks like:** an audit log line per model call, no PII in any output, conversation memory surviving across runs, and unauthorized roles refused *before* any model is called.

---

## 🎯 Key Takeaways

- An enterprise LLM platform is **eleven layers**: gateway, auth/RBAC, orchestration, model gateway, RAG, vector/metadata stores, memory, observability, guardrails, governance, HA/DR.
- **LangGraph is the durable, checkpointed orchestration hub**; the model is a swappable backend behind a gateway.
- **Observability (layer 8) and governance (layer 10) are cross-cutting planes** that touch every layer; HA/DR (layer 11) is the substrate.
- **Redact PII at the boundary in both directions; authorize before you retrieve; persist state in a replicated managed database.**
- **Build-vs-buy rule of thumb:** buy the commodity security/identity/database rings, build your agent logic, domain guardrails, and audit schema.
- **LangGraph Platform** is the buy-vs-build answer for the orchestration layer's deployment, persistence, and task-queue machinery.

---

## 🔗 Related Topics

- [Production Deployments](./01-production-deployments.md) — how the stack actually ships.
- [Scaling Considerations](./02-scaling-considerations.md) — replicas, queues, throughput.
- [Performance Optimization](./03-performance-optimization.md) — latency in the hot path.
- [Cost Optimization](./04-cost-optimization.md) — budget control at the model gateway.
- [Security Best Practices](./05-security-best-practices.md) — the security depth behind layers 1–2.
- [LangSmith](../10-observability-and-evaluation/01-langsmith.md) — the observability/eval plane.
- [Production Graph Architectures](../07-langgraph-advanced/12-production-graph-architectures.md) — deep dive on layer 3.
- [Supervisor Patterns](../08-multi-agent-systems/02-supervisor-patterns.md) — composing specialist subagents.
- [Enterprise Copilot](../12-projects/07-enterprise-copilot.md) — the capstone that builds this stack end-to-end.

---

## 📚 Interview Notes / Further Reading

**Where does LangGraph Platform fit (build vs buy)?** LangGraph (the open-source library) gives you the graph model, checkpointers, and stores — you self-host. **LangGraph Platform** is the managed buy: it adds a deployment runtime, a **task queue** for long-running/bursty runs, horizontal scaling of the orchestration tier, a managed persistence layer for checkpoints/threads, and built-in APIs (streaming, human-in-the-loop, cron). The decision: self-host the library when you have strong platform engineering and want full control of the data plane; adopt LangGraph Platform when you want the orchestration *infrastructure* (queueing, scaling, persistence ops) handled so your team focuses on agent logic. Either way, the *architecture* in this lesson is identical — Platform just owns layers 3 and 7's operational burden.

**Likely interview questions:**

- "Walk me through a request from the client to the model and back, naming the security and compliance controls at each hop." (Use the sequence diagram.)
- "Your primary model provider has a 30-minute outage. What happens?" (Gateway fallback chain; budget/rate limits intact; no code change.)
- "How do you keep tenant A from seeing tenant B's documents in RAG?" (Auth scope → metadata filter at retrieval, not prompt filtering.)
- "What's your RTO/RPO, and which component dominates it?" (Stateless layers are trivial; the checkpointer/store DB is the constraint — synchronous multi-AZ standby + tested restores.)
- "Where does PII redaction run and why there?" (At the boundary, both directions, before any model or log — the ordering is the compliance story.)
- "Build vs buy for the WAF / IdP / vector DB / orchestration?" (Buy commodity rings; build differentiation.)

**Further reading:** LangGraph persistence & deployment docs; LiteLLM proxy docs; Microsoft Presidio; OPA and Cerbos policy engines; OpenTelemetry semantic conventions for GenAI; SOC 2 / GDPR / HIPAA control mappings for AI systems; the Well-Architected Framework chapters on reliability (multi-AZ, RTO/RPO) and security (defense in depth).
