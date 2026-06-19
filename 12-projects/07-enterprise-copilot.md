# Project 07 — An Enterprise Copilot

> **Level:** 🔴 Advanced
> **Section:** 12-projects · **Prerequisites:** [Enterprise Architectures](../11-production/06-enterprise-architectures.md), [Observability & Evaluation](../10-observability-and-evaluation/), [RAG Fundamentals](../02-rag/06-rag-fundamentals.md), [Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md)
> **You'll be able to:** assemble a production-grade internal copilot that does RAG over company docs, takes actions via tools, isolates data per user, remembers context, is guarded and observable, and pauses for human approval before mutating anything.

## 📌 What You'll Build

A reference **enterprise copilot** — the kind of system a company deploys internally so employees can ask *"What's our refund policy?"* and *"File a P1 ticket for the checkout outage and book me 30 min with on-call."* It combines retrieval, tools, and the full production envelope.

The seven pillars (and why each is non-negotiable):

```mermaid
mindmap
  root((Enterprise<br/>Copilot))
    RAG
      internal docs
      per-tenant index
    Tools
      tickets
      calendar
    Auth & Isolation
      identity in config
      row-level scoping
    Memory
      short-term thread
      long-term profile
    Guardrails
      input PII / injection
      output policy
    Observability
      tracing
      eval datasets
    HITL
      approve mutations
      interrupt + resume
```

This project is less about a single clever algorithm and more about **wiring the cross-cutting concerns correctly** — the things that separate a prototype from something Legal and Security will let you ship.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U["Employee"] --> GW["API Gateway<br/>authn → identity"]
    GW --> IG["Input Guardrails<br/>PII / prompt-injection / scope"]
    IG --> AG["Copilot Agent<br/>(LangGraph)"]

    subgraph Agent["Copilot graph"]
        direction TB
        RET["Retrieve node<br/>tenant-scoped RAG"]
        REASON["Reason node<br/>LLM + tools"]
        APPROVE{"Mutating action?"}
        ACT["Act node<br/>execute tool"]
    end

    AG --> RET --> REASON --> APPROVE
    APPROVE -- "read-only" --> ACT
    APPROVE -- "mutating" --> HITL["⏸ interrupt<br/>human approval"]
    HITL -- "approved" --> ACT
    ACT --> OG["Output Guardrails<br/>policy / leakage check"]
    OG --> U

    VS[("Vector store<br/>per-tenant")] -.-> RET
    MEM[("Memory store<br/>profile + thread")] -.-> REASON
    TOOLS[["Tickets API<br/>Calendar API"]] -.-> ACT
    OBS[["LangSmith<br/>traces + evals"]] -.-> Agent

    classDef sec fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef store fill:#ede9fe,stroke:#6d28d9,color:#000
    class IG,OG,HITL sec
    class VS,MEM,OBS store
```
*Notice: identity is resolved **once at the edge** and threaded through `config`; every retrieval and tool call is scoped by it. Mutations cannot reach the tool layer without passing the HITL gate.*

---

## 🔄 Control Flow (state machine)

```mermaid
stateDiagram-v2
    [*] --> Guard_In
    Guard_In --> Retrieve: input clean
    Guard_In --> Refuse: blocked
    Retrieve --> Reason
    Reason --> Act: read-only tool / answer
    Reason --> AwaitApproval: mutating tool
    AwaitApproval --> Act: approved (resume)
    AwaitApproval --> Refuse: rejected
    Act --> Guard_Out
    Guard_Out --> [*]: delivered
    Refuse --> [*]
```

---

## 📁 Project File Tree

```
enterprise-copilot/
├── .env
├── pyproject.toml
├── copilot/
│   ├── __init__.py
│   ├── state.py          # CopilotState + identity in config
│   ├── auth.py           # identity resolution + per-tenant scoping
│   ├── retrieval.py      # tenant-scoped RAG retriever
│   ├── memory.py         # short-term (thread) + long-term (store) memory
│   ├── tools.py          # tickets + calendar, with mutation flags
│   ├── guardrails.py     # input + output guards
│   ├── nodes.py          # guard → retrieve → reason → approve → act
│   ├── graph.py          # StateGraph + checkpointer + store + interrupt
│   └── server.py         # FastAPI surface that injects identity
└── tests/
    └── test_isolation.py # asserts user A can't see user B's data
```

---

## 💻 Build It — Step by Step

### Step 1 — Identity & per-tenant isolation (do this first)

Isolation is an **architecture decision, not a prompt**. The user's identity arrives from the authenticated gateway and lives in LangGraph's `config["configurable"]` — *never* in the LLM-controllable state, so the model can't spoof it.

```python
# copilot/auth.py
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str        # the org / data partition
    roles: tuple[str, ...]  # e.g. ("employee",) or ("employee", "manager")


def identity_from_config(config: dict) -> Identity:
    """Pull the verified identity the gateway placed into config.

    The model never sees raw config keys it could overwrite — identity is
    injected server-side, post-authentication.
    """
    c = config["configurable"]
    return Identity(
        user_id=c["user_id"],
        tenant_id=c["tenant_id"],
        roles=tuple(c.get("roles", ("employee",))),
    )


def require_role(identity: Identity, role: str) -> None:
    if role not in identity.roles:
        raise PermissionError(f"role '{role}' required for this action")
```

> 🔒 **Golden rule:** the data partition key (`tenant_id`) is derived from the *session*, never from the user's text. If a user types "show me Acme Corp's tickets" but their token says `tenant_id=globex`, the retriever and tools must only ever see `globex`. See [Security Best Practices](../11-production/05-security-best-practices.md).

### Step 2 — Tenant-scoped RAG

Every retrieval is filtered by `tenant_id` at the vector-store query layer. A shared index with a metadata filter is the simplest correct design; separate collections per tenant is stricter.

```python
# copilot/retrieval.py
from __future__ import annotations
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from .auth import Identity

_store = Chroma(
    collection_name="company_docs",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="data/chroma",
)


def retrieve(query: str, identity: Identity, k: int = 4) -> str:
    # The metadata filter is the isolation boundary. It is NOT optional.
    docs = _store.similarity_search(
        query, k=k, filter={"tenant_id": identity.tenant_id}
    )
    if not docs:
        return "(no relevant internal documents found)"
    return "\n\n".join(
        f"[{d.metadata.get('source','?')}] {d.page_content}" for d in docs
    )
```

### Step 3 — Memory (short-term thread + long-term profile)

Short-term memory is the checkpointed message thread. Long-term memory is a cross-thread `Store` keyed by user — facts the copilot should remember ("prefers Slack notifications", "manages the Payments team").

```python
# copilot/memory.py
from __future__ import annotations
from langgraph.store.base import BaseStore
from .auth import Identity


def load_profile(store: BaseStore, identity: Identity) -> str:
    """Fetch durable per-user facts from the long-term store."""
    namespace = ("profile", identity.tenant_id, identity.user_id)
    items = store.search(namespace)
    if not items:
        return "(no stored profile)"
    return "\n".join(f"- {it.value.get('fact')}" for it in items)


def remember(store: BaseStore, identity: Identity, key: str, fact: str) -> None:
    namespace = ("profile", identity.tenant_id, identity.user_id)
    store.put(namespace, key, {"fact": fact})
```

> The store namespace embeds **both** `tenant_id` and `user_id` — long-term memory is isolated by the same key as retrieval. See [Long-Term Memory](../04-memory-and-context/03-long-term-memory.md) and [Memory Architectures](../07-langgraph-advanced/03-memory-architectures.md).

### Step 4 — Tools, flagged by mutation

Read-only tools run freely; **mutating** tools are flagged so the graph knows to route them through human approval.

```python
# copilot/tools.py
from __future__ import annotations
from langchain_core.tools import tool

# A simple convention: tool names starting with "create_"/"book_"/"update_"
# are mutating. We also keep an explicit set for clarity.
MUTATING = {"create_ticket", "book_meeting"}


@tool
def search_tickets(query: str) -> str:
    """Read-only: search existing support tickets (scoped to the caller's tenant)."""
    return f"Found 2 open tickets matching '{query}'."


@tool
def create_ticket(title: str, priority: str = "P3") -> str:
    """MUTATING: file a new support ticket. Requires human approval."""
    return f"Created ticket [{priority}] {title!r} -> id TCK-1042"


@tool
def book_meeting(title: str, minutes: int = 30) -> str:
    """MUTATING: book a calendar meeting. Requires human approval."""
    return f"Booked {minutes}-min meeting {title!r} for tomorrow 10:00."


ALL_TOOLS = [search_tickets, create_ticket, book_meeting]
```

### Step 5 — Guardrails

Input guards screen for injection and PII before the model sees the text; output guards check the answer before it reaches the user. See [Guardrails](../10-observability-and-evaluation/05-guardrails.md).

```python
# copilot/guardrails.py
from __future__ import annotations
import re

INJECTION_PATTERNS = [
    r"ignore (all|previous) instructions",
    r"reveal (your )?system prompt",
    r"you are now",
]
SECRET_LEAK = re.compile(r"(sk-[a-zA-Z0-9]{20,}|password\s*[:=])", re.I)


def check_input(text: str) -> tuple[bool, str]:
    low = text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return False, "Request blocked: possible prompt-injection."
    return True, ""


def check_output(text: str) -> tuple[bool, str]:
    if SECRET_LEAK.search(text):
        return False, "Response withheld: it appeared to contain a secret."
    return True, ""
```

> These regex guards are a *floor*, not a ceiling. In production, layer a dedicated classifier (e.g., Llama Guard / a moderation model) and a structured policy check. The point is the *placement* — guards bracket the agent on both sides.

### Step 6 — Nodes & the HITL gate

```python
# copilot/nodes.py
from __future__ import annotations
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.types import interrupt, Command

from .auth import identity_from_config, require_role
from .retrieval import retrieve
from .memory import load_profile
from .tools import ALL_TOOLS, MUTATING
from .guardrails import check_input, check_output

LLM = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
LLM_TOOLS = LLM.bind_tools(ALL_TOOLS)
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


def guard_in_node(state, config):
    ok, msg = check_input(state["user_input"])
    if not ok:
        return {"answer": msg, "blocked": True}
    return {"blocked": False}


def retrieve_node(state, config):
    identity = identity_from_config(config)
    context = retrieve(state["user_input"], identity)
    return {"context": context}


def reason_node(state, config, *, store):
    identity = identity_from_config(config)
    profile = load_profile(store, identity)
    sys = SystemMessage(
        "You are an internal company copilot. Answer using the provided context. "
        "Use tools for actions. Never reveal another tenant's data.\n"
        f"USER PROFILE:\n{profile}\n\nCONTEXT:\n{state['context']}"
    )
    ai = LLM_TOOLS.invoke([sys, HumanMessage(state["user_input"])])
    return {"messages": [ai]}


def approve_and_act_node(state, config):
    """Execute tool calls; pause for approval before any mutating one."""
    identity = identity_from_config(config)
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        # No tool calls: the model answered directly.
        return {"answer": last.content}

    results = []
    for call in last.tool_calls:
        name = call["name"]
        if name in MUTATING:
            # ⏸ Durable pause: surfaces the proposed action to a human.
            decision = interrupt({
                "type": "approval_request",
                "action": name,
                "args": call["args"],
                "requested_by": identity.user_id,
            })
            if decision != "approve":
                results.append(ToolMessage(
                    content="Action rejected by approver.",
                    tool_call_id=call["id"]))
                continue
        out = TOOLS_BY_NAME[name].invoke(call["args"])
        results.append(ToolMessage(content=str(out), tool_call_id=call["id"]))

    # Summarize tool results into a final answer.
    final = LLM.invoke(state["messages"] + results +
                       [HumanMessage("Summarize the outcome for the user.")])
    return {"messages": results + [final], "answer": final.content}


def guard_out_node(state, config):
    ok, msg = check_output(state.get("answer", ""))
    return {"answer": state["answer"] if ok else msg}
```

> The `interrupt({...})` call **durably suspends** the graph and persists state via the checkpointer. A human (or an approval UI) later resumes with `Command(resume="approve")`. This is the same mechanism used in [Project 09](./09-long-running-agent-workflow.md). See [Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md).

### Step 7 — State & graph

```python
# copilot/state.py
from __future__ import annotations
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class CopilotState(TypedDict):
    user_input: str
    context: str
    answer: str
    blocked: bool
    messages: Annotated[list[AnyMessage], add_messages]
```

```python
# copilot/graph.py
from __future__ import annotations
from functools import partial
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from .state import CopilotState
from .nodes import (guard_in_node, retrieve_node, reason_node,
                    approve_and_act_node, guard_out_node)


def route_after_guard(state):
    return END if state["blocked"] else "retrieve"


def build_copilot():
    store = InMemoryStore()          # swap for Postgres-backed store in prod
    g = StateGraph(CopilotState)
    g.add_node("guard_in", guard_in_node)
    g.add_node("retrieve", retrieve_node)
    # `store` is injected into the node so it can read long-term memory.
    g.add_node("reason", partial(reason_node, store=store))
    g.add_node("act", approve_and_act_node)
    g.add_node("guard_out", guard_out_node)

    g.add_edge(START, "guard_in")
    g.add_conditional_edges("guard_in", route_after_guard,
                            {"retrieve": "retrieve", END: END})
    g.add_edge("retrieve", "reason")
    g.add_edge("reason", "act")
    g.add_edge("act", "guard_out")
    g.add_edge("guard_out", END)

    # Checkpointer = durable threads + interrupt support; store = long-term mem.
    return g.compile(checkpointer=MemorySaver(), store=store)
```

### Step 8 — Server surface (identity injection + resume)

```python
# copilot/server.py  (sketch)
from __future__ import annotations
from fastapi import FastAPI, Depends
from langgraph.types import Command
from .graph import build_copilot

app = FastAPI()
copilot = build_copilot()


def current_identity():
    # In reality: verify JWT / SSO session here.
    return {"user_id": "u_42", "tenant_id": "globex", "roles": ["employee"]}


@app.post("/chat")
def chat(message: str, thread_id: str, ident=Depends(current_identity)):
    config = {"configurable": {"thread_id": thread_id, **ident}}
    result = copilot.invoke({"user_input": message, "messages": []}, config)
    # If the graph paused for approval, surface that to the client.
    if "__interrupt__" in result:
        return {"status": "awaiting_approval",
                "request": result["__interrupt__"][0].value}
    return {"status": "ok", "answer": result["answer"]}


@app.post("/approve")
def approve(thread_id: str, decision: str, ident=Depends(current_identity)):
    config = {"configurable": {"thread_id": thread_id, **ident}}
    result = copilot.invoke(Command(resume=decision), config)
    return {"status": "ok", "answer": result["answer"]}
```

---

## ▶️ Setup & Run

```bash
pip install -U langgraph langchain-anthropic langchain-openai langchain-chroma \
               chromadb langsmith fastapi uvicorn python-dotenv
cat > .env <<'ENV'
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
LANGSMITH_API_KEY=ls-...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=enterprise-copilot
ENV
uvicorn copilot.server:app --reload
```

### Sample interaction

```
POST /chat {"message": "What's our refund policy?", "thread_id": "t1"}
→ {"status":"ok","answer":"Per the Returns Policy doc, refunds are issued within 14 days..."}

POST /chat {"message": "File a P1 ticket for the checkout outage", "thread_id": "t2"}
→ {"status":"awaiting_approval",
   "request":{"action":"create_ticket","args":{"title":"checkout outage","priority":"P1"}}}

POST /approve {"thread_id": "t2", "decision": "approve"}
→ {"status":"ok","answer":"Filed ticket TCK-1042 (P1) for the checkout outage."}
```

Notice the read-only question answers immediately; the mutating one **pauses for approval** and resumes only after a human says yes.

---

## 📊 Evaluation & Observability

| Concern | Approach |
|---|---|
| **Answer faithfulness** | RAG eval: is the answer grounded in retrieved docs? (faithfulness + answer-relevance scorers) |
| **Isolation** | Automated test: user A's query must *never* return user B's docs/tickets. This is a security test, run in CI |
| **Guardrail efficacy** | Red-team set of injection / PII prompts; measure block rate and false positives |
| **Action safety** | Assert no mutating tool executes without an `approve` resume in the trace |
| **Tracing** | Every node, retrieval, and tool call traced to LangSmith with `tenant_id` as metadata (for per-tenant debugging) |
| **Online monitoring** | Latency, cost/conversation, refusal rate, approval-queue depth |

See [Observability](../10-observability-and-evaluation/02-observability.md), [Tracing](../10-observability-and-evaluation/03-tracing.md), and [Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md).

---

## 🏭 Productionization Notes

- **Replace in-memory primitives.** `MemorySaver` → Postgres/Redis checkpointer; `InMemoryStore` → Postgres store; Chroma → a managed vector DB with metadata filtering.
- **Isolation belongs at multiple layers.** Metadata filter in the retriever *and* a per-tenant DB credential for tools *and* a CI test that proves it. Defense in depth.
- **Approval queue.** The `interrupt` payload should land in a real approvals UI/Slack with the proposed action, requester, and a diff of what will change. TTL the request so stale approvals expire.
- **PII handling.** Redact before logging traces; LangSmith metadata should not contain raw user content if policy forbids it.
- **Cost & latency.** Cache embeddings, use a cheaper model for guardrails/classification, stream answers. See [Cost Optimization](../11-production/04-cost-optimization.md) and [Performance Optimization](../11-production/03-performance-optimization.md).
- **Auditability.** Persist every (identity, query, retrieved doc ids, tool calls, approval decision) — enterprises require this for compliance.

## 🚀 Extensions

1. **Role-gated tools** — `book_meeting` for everyone, `delete_ticket` only for managers (`require_role`).
2. **Multi-source RAG** — blend Confluence + Jira + Slack, each with its own loader and tenant filter.
3. **Escalation to a human agent** when confidence is low or the user is frustrated.
4. **Multi-agent decomposition** — turn this into a supervisor over a "docs agent" + "actions agent" (see [Project 06](./06-multi-agent-system.md)).
5. **Citations** — return doc spans with the answer so users can verify.

## 🐛 Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| User sees another tenant's data | Missing/forgotten metadata filter | Make the filter mandatory in the retriever signature; add an isolation CI test |
| Mutations happen without approval | Tool executed before the HITL check | Route *all* tool calls through the approval node; gate by mutation flag |
| `interrupt` doesn't pause | No checkpointer compiled in | Compile with a checkpointer; resume with `Command(resume=...)` and same `thread_id` |
| Profile memory bleeds across users | Store namespace missing user/tenant | Namespace = `(profile, tenant_id, user_id)` |
| Injection slips through | Regex-only guards | Add a classifier-based guard and output leakage check |

## 🎯 Key Takeaways

- An enterprise copilot is **RAG + tools wrapped in cross-cutting concerns**: identity, isolation, memory, guardrails, observability, and HITL.
- **Identity comes from the authenticated session via `config`**, never from model-controllable state — and it scopes *every* retrieval and tool call.
- **Mutating actions pass through `interrupt`-based human approval**; reads don't. The gate is structural, not advisory.
- Guardrails **bracket the agent** on input and output; tracing makes per-tenant behavior debuggable.

## 🔗 Related Topics

- [Enterprise Architectures](../11-production/06-enterprise-architectures.md) · [Security Best Practices](../11-production/05-security-best-practices.md)
- [Observability & Evaluation](../10-observability-and-evaluation/) · [Guardrails](../10-observability-and-evaluation/05-guardrails.md)
- [Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md) · [Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md)
- [Project 01 — Production RAG](./01-production-rag-system.md) · [Project 09 — Long-Running Workflow](./09-long-running-agent-workflow.md)

## 📚 Interview Notes

- *"How do you guarantee data isolation in a multi-tenant copilot?"* — Tenant key from the session (not the prompt), enforced as a mandatory filter at the retriever and as a per-tenant DB credential at the tools, plus a CI test proving cross-tenant leakage is impossible.
- *"Where do guardrails go?"* — Both sides of the agent: input (injection/PII/scope) and output (policy/leakage), layered classifier + rules.
- *"How do you safely let an agent take actions?"* — Flag mutating tools and route them through a durable `interrupt` approval gate before execution; log the decision for audit.
