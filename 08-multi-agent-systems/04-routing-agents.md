# Routing Agents

> **Level:** 🟡 Intermediate
> **Section:** 08-multi-agent-systems · **Prerequisites:** [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md), [02 · Supervisor Patterns](./02-supervisor-patterns.md), [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md), [02 · Embeddings](../02-rag/01-embeddings.md), [06 · Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md)
> **You'll be able to:** classify an incoming request and dispatch it to the right chain/agent/skill, build a router node with intent/semantic/LLM/embedding strategies, add fallback routes and confidence thresholds, and explain how routing differs from supervising.

## 📌 What You'll Learn
- **Routing/dispatch:** classify a request once, send it to the right destination, done.
- Four routing strategies: **intent (rule-based)**, **LLM**, **semantic/embedding**, and hybrids.
- Building a **router node** in LangGraph with a conditional edge.
- **Fallback/default routes** and **confidence thresholds** — the safety net.
- The clean line between **routing (one hop)** and **supervising (a managed loop)**.

---

## 🧠 Intuition First (Why This Exists)

Walk into a big hospital and the first person you meet is at the **triage desk**. They don't treat you. They ask two questions, decide *cardiology vs orthopedics vs ER*, and point you down the right hallway. After that, you're in the hands of the specialist and the triage nurse is out of the picture. Their entire value is one fast, accurate decision: **where does this go?**

A **router** is that triage desk for requests. An incoming message arrives — *"reset my password"* / *"what's my invoice total?"* / *"write me a poem"* — and the router makes **one** classification: which chain, agent, or skill should handle this? Then it dispatches and steps aside. It does not manage the work, doesn't loop, doesn't aggregate. One hop. Done.

This is the **lightest-weight** multi-agent pattern, and that lightness is the point. A [supervisor](./02-supervisor-patterns.md) re-decides on every turn and runs a managed loop; a router decides **once**. If your problem is genuinely "pick the right handler and let it run," a supervisor is overkill — you're paying for a loop you don't use. Reach for the router and you get a cheaper, faster, more predictable system.

> 🧠 **The distinction that's worth memorizing.** A **router** classifies and dispatches *once* (a single hop, often stateless). A **supervisor** maintains state and *repeatedly* delegates and aggregates (a managed loop). The official docs draw exactly this line: a router is "a single classification step that dispatches without maintaining ongoing conversation state," whereas a supervisor "maintains conversation context and dynamically decides which subagents to call across multiple turns."

---

## 🏗️ Mental Model — One Decision, Many Doors

```mermaid
flowchart TD
    Q["👤 Incoming request"] --> R{"🚦 Router<br/>classify intent"}
    R -->|"billing"| B["💳 Billing chain/agent"]
    R -->|"technical"| T["🔧 Support agent"]
    R -->|"creative"| C["✍️ Writing chain"]
    R -->|"low confidence /<br/>unknown"| D["🛟 Default / fallback<br/>(general assistant or 'I can route you to…')"]
    B --> A["Answer"]
    T --> A
    C --> A
    D --> A

    classDef router fill:#fde68a,stroke:#b45309,color:#000
    classDef dest fill:#dcfce7,stroke:#15803d,color:#000
    classDef fb fill:#fee2e2,stroke:#b91c1c,color:#000
    class R router
    class B,T,C dest
    class D fb
```
*Notice there is **no return arrow to the router** — unlike a [supervisor's](./02-supervisor-patterns.md) star, control flows one-way through the router to a destination and out. And notice the **fallback door**: a router without one will eventually face a request it can't classify and must have somewhere safe to send it.*

In LangGraph terms, a router is the *smallest interesting graph*: an entry that classifies, then a [conditional edge](../06-langgraph-fundamentals/04-conditional-edges.md) that fans out to destination nodes. That's it.

---

## ⚙️ How It Works — Four Routing Strategies

The router's only hard problem is the classification itself. There are four ways to do it, trading speed, cost, and flexibility.

```mermaid
flowchart LR
    In["Request"] --> Pick{"How to classify?"}
    Pick -->|"keywords / rules"| Intent["① Intent (rule-based)<br/>fast · free · brittle"]
    Pick -->|"ask an LLM"| LLM["② LLM routing<br/>flexible · slower · costs a call"]
    Pick -->|"embed & compare"| Emb["③ Semantic / embedding<br/>fast · cheap · needs examples"]
    Pick -->|"combine"| Hyb["④ Hybrid<br/>rules first, LLM fallback"]

    classDef s fill:#dcfce7,stroke:#15803d,color:#000
    class Intent,LLM,Emb,Hyb s
```
*Notice the trade space: rules are instant and free but can't generalize; LLM routing generalizes beautifully but costs a call and adds latency; embeddings sit in between (cheap, fast, but you must curate example utterances per route). Hybrids get the best of both.*

| Strategy | How it decides | Speed | Cost | Best when |
|---|---|---|---|---|
| **① Intent (rule-based)** | Keyword/regex/lookup match | ⚡ Instant | Free | Routes map to obvious keywords; you need determinism |
| **② LLM routing** | An LLM picks the route (via [structured output](../01-langchain-core/05-structured-outputs.md)) | 🐢 A call | 💸 Tokens | Nuanced / ambiguous language; routes need reasoning |
| **③ Semantic / embedding** | Embed the query; nearest route by cosine similarity | ⚡ Fast | 💵 Cheap | Many routes, paraphrase-heavy input; want a *confidence score* |
| **④ Hybrid** | Rules first; fall back to embeddings/LLM on miss | ⚡→🐢 | 💵 | Production — cheap path for the easy 80%, smart path for the rest |

---

## 💻 Code Examples

### 1. LLM routing (structured output) — the most common

Use [structured output](../01-langchain-core/05-structured-outputs.md) so the router *must* return a valid route plus a confidence it can self-report. Then a conditional edge dispatches.

```python
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

class RouteDecision(BaseModel):
    """The router's classification of an incoming request."""
    destination: Literal["billing", "technical", "creative", "other"] = Field(
        description="Which handler should take this request."
    )
    confidence: float = Field(description="0.0-1.0 — how sure you are.", ge=0.0, le=1.0)
    reason: str = Field(description="One short sentence justifying the choice.")

router_llm = model.with_structured_output(RouteDecision)

class State(TypedDict):
    query: str
    destination: str
    confidence: float
    answer: str

def route_node(state: State) -> dict:
    decision = router_llm.invoke([
        ("system",
         "Classify the user's request into exactly one destination: "
         "billing (payments/invoices), technical (bugs/how-to), creative (writing), "
         "or other (anything else). Report your confidence."),
        ("human", state["query"]),
    ])
    return {"destination": decision.destination, "confidence": decision.confidence}

# --- Destination handlers (each could be a full chain or create_react_agent) ---
def billing(state):   return {"answer": f"[Billing] handling: {state['query']}"}
def technical(state): return {"answer": f"[Technical] handling: {state['query']}"}
def creative(state):  return {"answer": f"[Creative] handling: {state['query']}"}
def default(state):   return {"answer": f"[General] I'll do my best with: {state['query']}"}

# --- Confidence threshold: low-confidence routes go to the safe default ---
def dispatch(state: State) -> Literal["billing", "technical", "creative", "default"]:
    if state["confidence"] < 0.6:        # threshold → fall back rather than guess
        return "default"
    return state["destination"] if state["destination"] != "other" else "default"

builder = StateGraph(State)
builder.add_node("route", route_node)
for name, fn in [("billing", billing), ("technical", technical),
                 ("creative", creative), ("default", default)]:
    builder.add_node(name, fn)
builder.add_edge(START, "route")
builder.add_conditional_edges("route", dispatch,
                              ["billing", "technical", "creative", "default"])
for name in ["billing", "technical", "creative", "default"]:
    builder.add_edge(name, END)          # one hop out — NO return to the router
router_graph = builder.compile()

print(router_graph.invoke({"query": "Why was I charged twice this month?"})["answer"])
# → [Billing] handling: ...
```

The two production-grade touches here: a **confidence field** and a **threshold** that diverts uncertain classifications to a safe **default** instead of forcing a possibly-wrong route.

### 2. Semantic / embedding routing (with a real confidence score)

Embed a few example utterances per route, embed the query, and route to the nearest centroid. The cosine similarity *is* your confidence — no LLM call needed.

```python
import numpy as np
from langchain_openai import OpenAIEmbeddings

emb = OpenAIEmbeddings(model="text-embedding-3-small")

# A few canonical utterances per route define each route's "meaning."
ROUTE_EXAMPLES = {
    "billing":   ["why was I charged", "update my credit card", "download my invoice"],
    "technical": ["the app crashes on login", "how do I reset my password", "API returns 500"],
    "creative":  ["write me a poem", "draft a tweet about", "brainstorm slogans"],
}

# Precompute a centroid embedding per route (do this once, at startup).
route_centroids = {
    route: np.mean(emb.embed_documents(examples), axis=0)
    for route, examples in ROUTE_EXAMPLES.items()
}

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def semantic_route(query: str, threshold: float = 0.35):
    qv = emb.embed_query(query)
    scores = {route: cosine(qv, c) for route, c in route_centroids.items()}
    best = max(scores, key=scores.get)
    # Below threshold → not confidently any route → fall back.
    return (best if scores[best] >= threshold else "default"), scores

print(semantic_route("my password won't reset"))   # → ('technical', {...})
print(semantic_route("what's the weather"))         # → ('default', {...}) below threshold
```

> ✅ **Embedding routing is the cheap, fast workhorse** for high-volume dispatch (think: routing every support ticket). It gives a numeric confidence for free and adds zero LLM latency. Its cost is curation — you must maintain good example utterances per route. (Libraries like *semantic-router* productionize exactly this.)

### 3. Hybrid — rules first, then smarter fallback

```python
import re

RULES = [
    (re.compile(r"\b(invoice|charge|refund|billing|payment)\b", re.I), "billing"),
    (re.compile(r"\b(error|crash|bug|reset password|500)\b", re.I), "technical"),
]

def hybrid_route(query: str) -> str:
    for pattern, route in RULES:               # ① cheap, deterministic rules first
        if pattern.search(query):
            return route
    route, _ = semantic_route(query)           # ② fall back to embeddings (or an LLM)
    return route
```

> 🧭 **Hybrid is the production default.** The obvious 80% (clear keywords) routes for free and deterministically; only the ambiguous 20% pays for an embedding or LLM call. You get speed, cost-efficiency, *and* generalization.

---

## 🔀 The Router Decision Flow & Intent Classification

```mermaid
flowchart TD
    Q["Request arrives"] --> Cheap{"Rule match?"}
    Cheap -->|"yes"| Done1["Route directly<br/>(deterministic)"]
    Cheap -->|"no"| Classify["Classify<br/>(LLM or embedding)"]
    Classify --> Conf{"Confidence ≥<br/>threshold?"}
    Conf -->|"yes"| Done2["Route to chosen<br/>destination"]
    Conf -->|"no"| FB["🛟 Fallback / default<br/>(general handler or clarify)"]
    Done1 --> Run["Destination handles it"]
    Done2 --> Run
    FB --> Run

    classDef dec fill:#fde68a,stroke:#b45309,color:#000
    classDef fb fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef ok fill:#dcfce7,stroke:#15803d,color:#000
    class Cheap,Conf dec
    class FB fb
    class Done1,Done2,Run ok
```
*Notice the **two gates**: a rule gate (handle the easy cases for free) and a **confidence gate** (only commit to a classification you're sure of). Everything that falls through either gate lands in the fallback — which is why the fallback is not optional, it's the system's safety floor.*

> 🐛 **The missing-fallback bug.** The most common router defect in production is no default route. Real traffic always contains requests you didn't anticipate ("Can you order me a pizza?" to a banking bot). Without a fallback, those either error out or get force-fit into a wrong route and produce a confidently bad answer. **Always** wire a default destination, and prefer routing low-confidence cases there over guessing.

---

## ⚖️ Routing vs Supervising — Don't Confuse Them

```mermaid
flowchart LR
    subgraph ROU["🚦 Router (one hop)"]
        direction TB
        r1["Classify once"] --> r2["Dispatch"] --> r3["Done — step aside"]
    end
    subgraph SUP["🧭 Supervisor (managed loop)"]
        direction TB
        s1["Decide who's next"] --> s2["Worker runs"]
        s2 --> s3["Return results"]
        s3 --> s1
        s1 --> s4["FINISH when done"]
    end

    classDef r fill:#fde68a,stroke:#b45309,color:#000
    classDef s fill:#dcfce7,stroke:#15803d,color:#000
    class r1,r2,r3 r
    class s1,s2,s3,s4 s
```
*Notice: the router's flow is a **straight line** (decide → dispatch → exit); the supervisor's is a **loop** (decide → work → return → decide…). If your destinations never need to come back for another routing decision, you want a router. If the task requires repeated delegation and aggregation, you want a supervisor.*

| | 🚦 Router | 🧭 Supervisor |
|---|---|---|
| Decisions | **One** classification | **Many**, one per turn |
| State | Often **stateless** | **Stateful** (plan, findings, history) |
| Control after dispatch | Steps aside (no return) | Workers return for re-decision |
| Cost | Cheapest | A routing call every turn |
| Use when | "Pick the handler and let it run" | "Decompose, delegate repeatedly, aggregate" |

> 🎯 **Practical bridge.** A router is often the *front door* of a larger system: route to the right *agent*, and that agent may itself be a supervisor or swarm. Routers and supervisors compose — a cheap router up front avoids paying for a heavyweight supervisor on requests that only need one specialist.

---

## 🌍 Real-World Connection

Routing is everywhere customer requests are heterogeneous. A support platform routes incoming tickets to a billing bot, a technical bot, or a human queue — usually with a *hybrid* router (keyword rules for obvious cases, an embedding/LLM classifier for the rest, a confidence threshold to escalate uncertain ones to humans). A model gateway routes *by difficulty*: trivial queries to a small cheap model, hard ones to a frontier model — pure cost optimization via routing. And nearly every production "assistant" has a router as its entry point, dispatching to domain-specific chains or agents. The pattern's value is disproportionate to its simplicity: a good router is the single cheapest lever for both **cost** (don't run the heavy path when the light one suffices) and **quality** (send each request to the handler actually built for it). It's the multi-agent pattern you'll reach for *most often* — precisely because it's the least.

---

## ✅ Best Practices
- **Always define a fallback/default route.** Real traffic always contains the unanticipated. Route low-confidence and `other` cases there.
- **Use confidence thresholds.** Don't commit to a classification you're not sure of — divert to the default or ask a clarifying question.
- **Prefer hybrid in production:** cheap deterministic rules for the easy majority, smart classification (embedding/LLM) for the rest.
- **Keep destinations distinct and named.** Overlapping routes confuse every classifier; if two routes blur, merge them or sharpen their definitions.
- **Use structured output for LLM routing** so the route is always valid and you can capture confidence + reason.
- **Log routing decisions** (chosen route, confidence, reason) — they're gold for tuning thresholds and spotting drift.
- **Make the router cheap and fast** — it's on the critical path of every request; reserve the strong model for the work, not the triage.

## ❌ Anti-Patterns
- ❌ **No default route.** The classic production failure; unanticipated requests error or get mis-routed.
- ❌ **Routing with no confidence signal.** You can't escalate or fall back intelligently if every decision looks equally certain.
- ❌ **Using a heavyweight supervisor when one hop suffices.** Paying for a managed loop you never iterate.
- ❌ **A frontier model for trivial classification.** Routing rarely needs your most expensive model; use a fast/cheap one (or embeddings).
- ❌ **Overlapping, vaguely-defined routes.** Guarantees inconsistent classification.
- ❌ **Forgetting routing is one-way.** Wiring a return edge to the router turns it into an accidental (buggy) loop.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Unanticipated requests crash or get wrong answers | No fallback route | Add a `default`/general destination; send `other` + low-confidence there |
| Router misclassifies ambiguous queries | No confidence handling; routes overlap | Add confidence threshold → default; sharpen/merge route definitions |
| Routing is slow / expensive | Using a large LLM for classification | Switch to embeddings or a small model; add rule-based fast path |
| Same query routes differently each run | Non-deterministic LLM, `temperature>0` | Set `temperature=0`; or use deterministic rules/embeddings |
| Embedding router sends everything to one route | Bad/imbalanced example utterances; threshold too low | Curate examples per route; tune the similarity threshold |
| "Why did it route there?" is unanswerable | No decision logging | Capture route + confidence + reason in state and traces |

---

## 🛠️ Exercise / Mini-Challenge

1. **Build the LLM router.** Implement the structured-output router with billing/technical/creative/other + a confidence threshold + default. Feed it 5 queries (including a deliberately ambiguous one) and confirm the ambiguous one lands in `default`.
2. **Add a semantic router.** Implement `semantic_route` with example utterances. Compare its decisions (and confidence scores) to the LLM router on the same 5 queries.
3. **Go hybrid.** Combine rules → embeddings → default. Verify an obvious keyword query routes with *zero* model/embedding calls.
4. **Tune the threshold.** For the semantic router, sweep the threshold (0.2 → 0.6) and observe how many queries fall back. What's the right value for your routes?
5. **Compose with a supervisor (design).** Sketch a system where the router's `technical` destination is itself a [supervisor](./02-supervisor-patterns.md) over `os_agent` and `network_agent`. Where does routing end and supervising begin?

<details>
<summary>💡 Solution sketch (1 — confirming the fallback)</summary>

```python
tests = [
    "Why was I charged twice?",          # → billing
    "The app crashes on login",          # → technical
    "Write a haiku about autumn",        # → creative
    "Can you order me a pizza?",         # → other/low-conf → default
    "It's broken and also expensive",    # ambiguous → likely low-conf → default
]
for q in tests:
    print(q, "→", router_graph.invoke({"query": q})["answer"].split("]")[0] + "]")
```
The ambiguous/unanticipated queries should land in `[General]`, proving the threshold + fallback work.
</details>

---

## 🎯 Key Takeaways
- A **router** makes **one** classification and dispatches to the right handler — the lightest, cheapest, most predictable multi-agent pattern.
- Four strategies: **intent/rules** (instant, deterministic), **LLM** (flexible, costs a call), **semantic/embedding** (fast, cheap, gives a confidence score), **hybrid** (rules → smart fallback — the production default).
- **Always** have a **fallback/default route** and use a **confidence threshold** — never force-fit an uncertain request.
- **Routing ≠ supervising:** a router is a one-way single hop (often stateless); a supervisor is a stateful managed loop that delegates and aggregates repeatedly.
- Routers are often the **front door** that dispatches *into* supervisors/swarms — they compose, and a cheap router saves you from running heavy paths needlessly.

## 🔗 Related Topics
- ← [01 · Multi-Agent Fundamentals](./01-multi-agent-fundamentals.md) — where routing sits among the topologies.
- ← [02 · Supervisor Patterns](./02-supervisor-patterns.md) — the managed-loop sibling; read the contrast.
- → [03 · Swarm Architectures](./03-swarm-architectures.md) — note: a swarm's *entry* uses routing-like logic, then persists the active agent.
- → [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md) — routing inside larger coordinated systems.
- ← [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md) — how LLM routers return valid routes + confidence.
- ← [02 · Embeddings](../02-rag/01-embeddings.md) — the math behind semantic routing.
- ← [06 · Conditional Edges](../06-langgraph-fundamentals/04-conditional-edges.md) — the LangGraph primitive that dispatches.
- 🔗 [04 · Cost Optimization](../11-production/04-cost-optimization.md) — routing by difficulty as a cost lever.

## 📚 Interview Notes / Further Reading
- **Q: What is a routing agent?** *A component that classifies an incoming request once and dispatches it to the appropriate chain/agent/skill, then steps aside. It's the lightest multi-agent pattern — one decision, one hop, often stateless.*
- **Q: How does routing differ from supervising?** *Routing makes a single classification and dispatches (one-way, no loop, usually stateless). A supervisor maintains state and runs a managed loop, repeatedly delegating to workers and aggregating results until done.*
- **Q: What routing strategies exist?** *Intent/rule-based (keywords/regex — fast, deterministic, brittle), LLM routing (an LLM classifies via structured output — flexible, costs a call), semantic/embedding routing (nearest route by cosine similarity — fast, cheap, gives a confidence score), and hybrids (rules first, smart fallback).*
- **Q: Why are fallback routes and confidence thresholds important?** *Real traffic always contains requests you didn't anticipate or can't classify confidently. A default route prevents errors/mis-routing, and a confidence threshold diverts uncertain cases to the fallback (or a clarifying question) instead of guessing.*
- **Q: Should the router use your best model?** *Usually not — classification is cheap work. Use a fast/small model or embeddings for the router and reserve the strong model for the actual task; this is itself a cost-optimization lever.*
- **Q: Can routers and supervisors be combined?** *Yes — a router is often the front door that dispatches into specialists, some of which are themselves supervisors or swarms.*
- Docs: [LangChain router pattern](https://docs.langchain.com/oss/python/langchain/multi-agent/router), [LangGraph workflows — routing](https://langchain-ai.github.io/langgraph/tutorials/workflows/#routing); see also the open-source *semantic-router* library.
