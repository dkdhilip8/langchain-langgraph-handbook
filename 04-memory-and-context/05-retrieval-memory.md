# Retrieval Memory

> **Level:** 🟡 Intermediate
> **Section:** 04-memory-and-context · **Prerequisites:** [03 · Long-Term Memory](./03-long-term-memory.md), [02 · Vector Stores](../02-rag/02-vector-stores.md), [06 · RAG Fundamentals](../02-rag/06-rag-fundamentals.md)
> **You'll be able to:** treat memory as retrieval (RAG over the user's own history), store interactions/facts as embeddings, recall the relevant ones with recency/importance weighting, dedup, and generate higher-quality memories via reflection.

## 📌 What You'll Learn
- The core reframing: **memory = RAG over the user's history**, not replaying the full transcript.
- How to **store interactions/facts as embeddings** and **recall** the relevant ones on demand.
- **Recency + importance + relevance** scoring (the "generative agents" retrieval formula).
- **Deduplication** and consolidation so the memory store stays clean.
- **Reflection**: using an LLM to synthesize higher-level memories from raw interactions.

---

## 🧠 Intuition First (Why This Exists)

[Short-term memory](./02-short-term-memory.md) replays recent turns. [Long-term memory](./03-long-term-memory.md) recalls stored facts. But both hit a wall when history gets *large*: a user with six months of conversations has far too much to replay, and even a fact store can hold thousands of items. You cannot — and should not — put all of it in the context window. You need to recall **only the handful of memories relevant to the current moment.**

How do humans do this? You don't replay your entire life when a friend mentions "that restaurant." A *cue* in the present (the restaurant) triggers recall of *associated* past episodes (the dinner you had there last spring). Recall is **content-addressed and selective**, not a linear replay.

That is exactly what **retrieval** gives a machine. Embed each memory as a vector; when a new turn arrives, embed it too and fetch the nearest memories by similarity. The model receives a small, *relevant* slice of the past — the cued recall, not the full tape.

> 🧠 **The reframing:** **memory is RAG, but the corpus is the user's own history instead of a document base.** Everything you learned in [Section 02 · RAG](../02-rag/) — embeddings, vector stores, retrievers, chunking, reranking — applies directly. The novelty is *what* you index (interactions, facts, reflections) and *how you score* recall (not just similarity, but also recency and importance).

This is precisely the mechanism behind the famous **"Generative Agents"** paper (the Stanford "Smallville" simulation), where 25 AI characters maintained believable behavior over days by storing every observation in a *memory stream* and retrieving relevant memories weighted by recency, importance, and relevance.

---

## 🏗️ Mental Model: A Memory Stream You Search, Not Replay

Picture an append-only **memory stream**: every notable interaction or fact becomes a timestamped, embedded record. On each turn you *query* that stream with the current context and pull back the top-scoring memories — instead of dragging the whole thing into the prompt.

```mermaid
flowchart LR
    subgraph WRITE["WRITE path (grow the stream)"]
        I["Interaction / fact"] --> EMB1["Embed + tag<br/>(timestamp, importance)"]
        EMB1 --> VS[("🧠 Memory stream<br/>vector index")]
    end

    subgraph READ["READ path (cued recall)"]
        Q["Current turn / cue"] --> EMB2["Embed query"]
        EMB2 --> RET["Retrieve top-k by<br/>relevance × recency × importance"]
        VS --> RET
        RET --> CTX["Inject k memories<br/>into context"]
        CTX --> LLM["🤖 LLM"]
    end

    VS -. same store .- VS

    classDef store fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef model fill:#fff3cd,stroke:#f57f17,color:#000
    class VS store
    class LLM model
```
*Notice the two independent paths sharing one store. **Writing** is cheap and continuous (embed + append). **Reading** is selective: you never load the whole stream, only the top-k memories scored against the present moment. The scoring is what separates good memory retrieval from naive similarity search.*

Contrast the two philosophies head-on:

```mermaid
flowchart TB
    subgraph R["🔁 Replay (full history)"]
        R1["Send EVERY past turn<br/>(or a long window)"]
        R2["✅ Nothing forgotten<br/>❌ Huge tokens · slow · lost-in-the-middle · overflows"]
    end
    subgraph M["🎯 Retrieval memory"]
        M1["Send only the k RELEVANT memories"]
        M2["✅ Scales to months of history · cheap · focused<br/>❌ Can miss something if recall is imperfect"]
    end
    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    class R,R1,R2 bad
    class M,M1,M2 good
```
*Notice the trade. Replay guarantees completeness but doesn't scale and degrades quality (the model drowns in stale text). Retrieval scales indefinitely and stays focused, at the cost of *recall quality* — if your retriever misses the relevant memory, the model won't know it. Production systems therefore invest heavily in scoring, dedup, and reflection to keep recall sharp.*

---

## ⚙️ How It Works

### Step 1 — Store interactions as embeddings

The [`Store`](./03-long-term-memory.md) with an embedding index *is* a memory stream. Each memory carries its text plus metadata you'll score on later (timestamp, importance). You can also use a plain LangChain [vector store](../02-rag/02-vector-stores.md) directly — the principle is identical.

```python
import uuid, time
from langgraph.store.memory import InMemoryStore
from langchain.embeddings import init_embeddings

store = InMemoryStore(index={"embed": init_embeddings("openai:text-embedding-3-small"),
                             "dims": 1536, "fields": ["text"]})
ns = ("memory_stream", "alex")

def remember(text: str, importance: int = 5):
    """Append one memory with metadata used for later scoring."""
    store.put(ns, str(uuid.uuid4()), {
        "text": text,
        "created_at": time.time(),
        "importance": importance,           # 1–10, often scored by an LLM
        "last_accessed": time.time(),
    })

remember("User debugged a Redis connection-pool timeout with us", importance=7)
remember("User mentioned they enjoy hiking on weekends", importance=3)
remember("User's production DB is Postgres 15 on AWS RDS", importance=8)
```

### Step 2 — Recall by relevance (similarity)

The baseline recall is pure semantic search — fetch memories closest to the current cue:

```python
def recall_relevant(cue: str, k: int = 3):
    return store.search(ns, query=cue, limit=k)   # ranked by vector similarity

for m in recall_relevant("what database does the user run in production?"):
    print(round(m.score or 0, 3), m.value["text"])
# Surfaces the Postgres/RDS memory first — by MEANING, not keyword overlap.
```

### Step 3 — Score by relevance × recency × importance

Pure similarity has two blind spots: it ignores **when** a memory was formed (a fact from today usually beats one from months ago) and **how important** it is (a one-off preference vs a critical constraint). The Generative Agents formula combines all three into a single retrieval score:

```mermaid
flowchart LR
    REL["Relevance<br/>(cosine sim to cue)"] --> SUM["Score =<br/>w_r·relevance<br/>+ w_t·recency<br/>+ w_i·importance"]
    REC["Recency<br/>(exp decay since last access)"] --> SUM
    IMP["Importance<br/>(LLM-rated 1–10, normalized)"] --> SUM
    SUM --> TOPK["Rank → take top-k"]

    classDef f fill:#e3f2fd,stroke:#1565c0,color:#000
    class REL,REC,IMP f
```
*Notice all three signals are normalized to a comparable range and summed with weights. **Recency** uses exponential decay (a memory loses salience over time but never quite vanishes). **Importance** is typically scored once by an LLM at write time. Tuning the weights `w_r / w_t / w_i` is how you shape the agent's "personality" of recall.*

```python
import math, time

def recall_scored(cue: str, k: int = 3, candidates: int = 20,
                  w_rel=1.0, w_rec=1.0, w_imp=1.0, half_life_hours=72):
    now = time.time()
    decay = math.log(2) / (half_life_hours * 3600)   # exp half-life
    # Over-fetch by similarity, then re-rank with recency + importance.
    pool = store.search(ns, query=cue, limit=candidates)
    scored = []
    for m in pool:
        relevance = m.score or 0.0                                   # 0..1
        recency = math.exp(-decay * (now - m.value["last_accessed"]))  # 0..1
        importance = m.value["importance"] / 10.0                    # 0..1
        total = w_rel * relevance + w_rec * recency + w_imp * importance
        scored.append((total, m))
    scored.sort(key=lambda t: t[0], reverse=True)
    top = [m for _, m in scored[:k]]
    for m in top:                                # accessing a memory refreshes recency
        m.value["last_accessed"] = now
        store.put(ns, m.key, m.value)
    return top
```

This re-ranking pattern — **over-fetch by similarity, then re-score** — is the same idea as a [reranker in RAG](../02-rag/07-advanced-rag.md); here the "reranker" is your recency/importance formula instead of a cross-encoder.

### Step 4 — Deduplicate and consolidate

A memory stream accumulates near-duplicates and fragments. Keep it clean:
- **Dedup on write:** before appending, `search` for a very-similar memory; if found, skip or merge rather than add (see [03 · dedup strategies](./03-long-term-memory.md)).
- **Consolidate periodically:** roll many related episodic memories into one semantic summary, then delete the originals — fewer, denser memories recall better.

```python
def remember_dedup(text: str, importance: int = 5, threshold: float = 0.9):
    similar = store.search(ns, query=text, limit=1)
    if similar and (similar[0].score or 0) >= threshold:
        return  # near-duplicate already stored; don't pollute the stream
    remember(text, importance)
```

### Step 5 — Reflection: generate *better* memories

Raw interactions are low-level ("user asked about indexes", "user mentioned slow queries", "user runs Postgres"). **Reflection** periodically asks an LLM to *synthesize* higher-level insights from recent memories ("the user is optimizing a slow Postgres workload"), which are themselves stored as new, high-importance memories. This is how an agent forms *understanding* rather than just a log.

```mermaid
sequenceDiagram
    autonumber
    participant Stream as Memory stream
    participant R as Reflection LLM
    Note over Stream: Triggered after N new memories<br/>or on a schedule (off the hot path)
    Stream->>R: recent / salient raw memories
    R->>R: "What higher-level insights<br/>do these imply?"
    R-->>Stream: synthesized memories<br/>(high importance, marked as reflections)
    Note over Stream: Reflections are retrievable too →<br/>recall surfaces conclusions, not just events
```
*Notice reflection runs **off the critical path** (batched, scheduled, or after a session) so it never slows a user turn. Its outputs are stored back as memories with high importance, so future recall can return a crisp insight instead of forcing the model to re-derive it from scattered fragments. This is the bridge to [Reflection patterns](../05-reasoning-patterns/03-reflection.md).*

```python
def reflect(recent_k: int = 20):
    recent = store.search(ns, limit=recent_k)        # newest/salient memories
    bullets = "\n".join(f"- {m.value['text']}" for m in recent)
    insights = model.invoke([{"role": "system", "content":
        "From these observations, infer 1-3 higher-level, durable insights about the user. "
        "Each must be self-contained. Return one per line; skip the obvious."},
        {"role": "user", "content": bullets}]).content
    for line in (l.strip("- ").strip() for l in insights.splitlines() if l.strip()):
        remember_dedup(f"[reflection] {line}", importance=8)
```

---

## 💻 Code Example: a retrieval-memory chat node

```python
# pip install -U langgraph langchain-openai langchain python-dotenv
from dotenv import load_dotenv; load_dotenv()
from dataclasses import dataclass
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.runtime import Runtime
from langchain.chat_models import init_chat_model

model = init_chat_model("claude-sonnet-4-6")   # `store`, `ns`, recall_scored, remember_dedup from above

@dataclass
class Context:
    user_id: str

def chat(state: MessagesState, runtime: Runtime[Context]):
    cue = str(state["messages"][-1].content)

    # 1) Cued recall: top-k memories scored by relevance × recency × importance.
    recalled = recall_scored(cue, k=4)
    memblock = "\n".join(f"- {m.value['text']}" for m in recalled) or "(no relevant memories)"
    sys = ("You are a personal assistant. Relevant memories about this user:\n"
           f"{memblock}\nUse them only if pertinent.")

    reply = model.invoke([{"role": "system", "content": sys}, *state["messages"]])

    # 2) Write back what's worth keeping (deduped). In practice, gate this with an
    #    extractor or run reflect() on a schedule rather than every turn.
    remember_dedup(f"User said: {cue}", importance=5)
    return {"messages": [reply]}

app = (StateGraph(MessagesState, context_schema=Context).add_node(chat))
app.add_edge(START, "chat")
app = app.compile(checkpointer=MemorySaver())   # store is module-level above

# Even with thousands of memories, each turn injects only the 4 most pertinent.
app.invoke({"messages": "Remind me which DB I'm on and any perf notes."},
           {"configurable": {"thread_id": "x"}}, context=Context(user_id="alex"))
```

---

## 🌍 Real-World Connection

- **Long-running personal assistants** index months of interactions and recall only what's pertinent to the current request — the only way to stay both personal and within budget at scale.
- **Generative/simulation agents** (NPCs, "digital humans") use exactly this memory-stream + recency/importance/relevance scoring + reflection loop to behave consistently over long horizons; it's what made the Stanford Smallville agents believable.
- **Support copilots** retrieve a customer's *relevant* past tickets (episodic memory) by similarity to the current issue — "this looks like the timeout we fixed in March" — rather than dumping the entire ticket history into the prompt.
- **Coding agents** ([Project 05](../12-projects/05-coding-agent.md)) recall relevant prior edits/decisions from a long session via retrieval, keeping the working context focused on the files that matter *now*.

---

## ✅ Best Practices
- **Over-fetch then re-rank.** Pull more candidates by similarity than you need, then re-score with recency/importance and take top-k. Don't trust raw similarity alone.
- **Score importance once, at write time** (cheap LLM call), and store it as metadata — re-scoring on every read is wasteful.
- **Dedup on write and consolidate periodically.** A clean, dense stream recalls far better than a noisy log.
- **Run reflection off the hot path** (scheduled/batched) so user turns stay fast; store reflections as high-importance memories.
- **Tune retrieval `k` to your token budget** — retrieval memory is a major input to [context engineering](./06-context-engineering.md).
- **Reuse the RAG stack** ([embeddings](../02-rag/01-embeddings.md), [vector stores](../02-rag/02-vector-stores.md), [retrievers](../02-rag/05-retrievers.md), [rerankers](../02-rag/07-advanced-rag.md)) — retrieval memory is RAG over history.

## ❌ Anti-Patterns
- **Replaying the entire history "to be safe."** It doesn't scale, blows the budget, and triggers lost-in-the-middle. The whole point is to *not* do this.
- **Similarity-only recall.** Ignoring recency surfaces stale facts; ignoring importance buries critical constraints under chit-chat.
- **Writing every token as a memory with no dedup.** The stream rots into thousands of redundant fragments and recall quality craters.
- **Reflecting on the critical path.** Synthesizing memories mid-turn adds latency to every message — batch it.
- **Embedding huge raw transcripts as single memories.** Chunk/distill first (the RAG splitting lesson applies: see [04 · Text Splitters](../02-rag/04-text-splitters.md)).

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Recall returns stale/irrelevant facts | Similarity-only ranking | Add recency + importance re-scoring |
| Critical constraint never surfaces | Importance not weighted | Score importance at write time; raise `w_imp` |
| Memory store balloons, recall degrades | No dedup/consolidation | Dedup on write; periodic consolidation/reflection |
| User turns feel slow | Reflection/extraction on the hot path | Move reflection to a scheduled/background job |
| Retriever misses obvious memories | Poor embeddings or `k` too small | Better embedding model; over-fetch + rerank; raise `k` within budget |
| Same fact stored many ways | Random keys, no merge | Search-before-write; LLM merge in consolidation |

---

## 🛠️ Exercise / Mini-Challenge

1. **Replay vs retrieval cost.** Seed 200 short memories. Build (a) a "replay" prompt that includes all 200 and (b) a "retrieval" prompt using `recall_scored(cue, k=5)`. Compare token counts and answer quality for a specific question. Quantify the savings — this is the case for retrieval memory in one experiment.

2. **Tune the weights.** Take three memories: a critical-but-old fact (high importance, old), a trivial-but-recent one (low importance, recent), and a directly-relevant one. Vary `w_rel/w_rec/w_imp` and observe how the top-k changes. Find weights where the critical-old fact still beats the trivial-recent one. *Lesson:* the weights *are* the recall policy.

3. **Add reflection.** After seeding raw memories ("asked about indexes", "mentioned slow queries", "runs Postgres"), call `reflect()` and confirm a synthesized insight ("optimizing a slow Postgres workload") appears as a high-importance memory — and that `recall_scored` now surfaces the *insight* for a relevant query, not just the fragments.

---

## 🎯 Key Takeaways
- **Retrieval memory = RAG over the user's own history.** Embed interactions/facts into a memory stream and recall a small, relevant slice each turn instead of replaying everything.
- Recall should combine **relevance × recency × importance**, not similarity alone — the Generative Agents formula. Over-fetch by similarity, then re-rank.
- **Dedup on write and consolidate periodically** to keep the stream dense; quality of recall depends on cleanliness, not volume.
- **Reflection** synthesizes high-level insights from raw memories (off the hot path) and stores them back — so recall returns conclusions, not just events.
- It scales where replay can't: months of history stay usable because only the pertinent memories ever enter the window — a key input to [context engineering](./06-context-engineering.md).

## 🔗 Related Topics
- ◀ Prev: [04 · Conversation Memory](./04-conversation-memory.md)
- ▶ Next: [06 · Context Engineering](./06-context-engineering.md) — budgeting recalled memories against everything else.
- [03 · Long-Term Memory](./03-long-term-memory.md) — the `Store` + embedding index this builds on.
- [02 · RAG (whole section)](../02-rag/) — the retrieval stack reused here: [embeddings](../02-rag/01-embeddings.md), [vector stores](../02-rag/02-vector-stores.md), [retrievers](../02-rag/05-retrievers.md), [advanced/rerank](../02-rag/07-advanced-rag.md).
- [05 · Reflection](../05-reasoning-patterns/03-reflection.md) — generating the memories worth keeping.

## 📚 Interview Notes / Further Reading
- **Q: "How does an agent remember months of history without blowing the context window?"** Store interactions as embeddings (a memory stream) and *retrieve* only the relevant ones per turn — RAG over history — instead of replaying. Scale comes from selectivity.
- **Q: "Why isn't similarity enough for memory retrieval?"** It ignores recency (stale facts win) and importance (critical constraints get buried). Combine relevance + recency + importance, à la Generative Agents.
- **Q: "What is reflection in memory systems?"** A background step where an LLM synthesizes higher-level insights from raw memories and stores them back, so future recall returns conclusions rather than fragments.
- **Q: "Retrieval memory vs replaying history?"** Replay is complete but doesn't scale and degrades quality; retrieval scales and stays focused at the cost of recall completeness — mitigated by good scoring, dedup, and reflection.
- Reading: ["Generative Agents: Interactive Simulacra of Human Behavior" (Park et al., 2023)](https://arxiv.org/abs/2304.03442) · [LangGraph semantic search over memories](https://langchain-ai.github.io/langgraph/how-tos/memory/semantic-search/).
