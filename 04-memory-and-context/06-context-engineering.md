# Context Engineering

> **Level:** 🔴 Advanced
> **Section:** 04-memory-and-context · **Prerequisites:** [02 · Short-Term Memory](./02-short-term-memory.md), [03 · Long-Term Memory](./03-long-term-memory.md), [05 · Retrieval Memory](./05-retrieval-memory.md), [06 · RAG Fundamentals](../02-rag/06-rag-fundamentals.md)
> **You'll be able to:** deliberately assemble, order, compress, and budget everything that goes into the context window on each call — the senior skill that unifies RAG, memory, and tools.

## 📌 What You'll Learn
- What **context engineering** is and why it's the discipline that ties RAG + memory + tools together.
- How to **assemble** a context window from competing sources: system prompt, instructions, retrieved knowledge, memories, tool results, conversation.
- **Ordering effects** — the "lost in the middle" problem — and how to place high-value content.
- **Token budgeting** across sources, and **compression/summarization** when the budget is exceeded.
- The **write / select / compress / isolate** strategy framework.

## 🧠 Intuition First (Why This Exists)

By now you can do each piece: retrieve documents ([RAG](../02-rag/)), recall short-term ([02](./02-short-term-memory.md)) and long-term ([03](./03-long-term-memory.md)) memory, call tools ([Section 03](../03-tools-and-agents/)). But on any given call, *all of these compete for the same scarce resource* — the context window. **Context engineering is the discipline of deciding what earns a seat in that window, in what order, and at what level of compression, on every single call.**

Andrej Karpathy framed it memorably: if prompt engineering is writing a good sentence, **context engineering is the delicate art and science of filling the context window with *just the right information* for the next step.** It's the difference between a junior who stuffs everything in and hopes, and a senior who curates a tight, well-ordered context that makes the model reliable, fast, and cheap.

The reframing that makes it click:

> 🧠 **The context window is a working-memory budget you allocate, not a bucket you fill.** Every token spent on a retrieved doc is a token unavailable for memory, tool output, or the model's own reasoning. Treat it like RAM in an embedded system: finite, precious, and worth managing deliberately.

Why this matters more as systems grow: an agent that loops (retrieves, calls tools, reasons, repeats) accumulates context *fast*. Tool outputs alone can be enormous (a SQL dump, a 50KB API response). Without active management, the window fills with low-value clutter, the model gets "distracted" (accuracy drops), latency and cost climb, and eventually it overflows. Context engineering is what keeps a long-running agent coherent ([Project 09](../12-projects/09-long-running-agent-workflow.md) lives or dies on this).

---

## 🏗️ Mental Model: The Context Window Is a Budget With Line Items

Every model call assembles a context window from several **sources**, each consuming part of a fixed token budget, leaving a reserve for the model's output.

```mermaid
flowchart TB
    subgraph WIN["🪟 Context Window — a fixed token BUDGET (e.g. 200K)"]
        direction TB
        SYS["① System prompt + instructions<br/><i>who/how — procedural</i>"]
        MEM["② Memories<br/><i>long-term facts + recalled episodes</i>"]
        KNOW["③ Retrieved knowledge<br/><i>RAG chunks for THIS query</i>"]
        TOOL["④ Tool results<br/><i>often the biggest & noisiest</i>"]
        CONV["⑤ Conversation history<br/><i>short-term, trimmed/summarized</i>"]
        USER["⑥ Current user input"]
        RES["🟥 Reserved for model OUTPUT<br/><i>do not allocate away</i>"]
    end

    classDef sys fill:#fff3cd,stroke:#f57f17,color:#000
    classDef mem fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef know fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef tool fill:#ffe0b2,stroke:#e65100,color:#000
    classDef conv fill:#f3e5f5,stroke:#6a1b9a,color:#000
    classDef res fill:#f8d7da,stroke:#c62828,color:#000
    class SYS,USER sys
    class MEM mem
    class KNOW know
    class TOOL tool
    class CONV conv
    class RES res
```
*Notice the **reserved output band** (red): the window holds input *and* output, so you must leave room for the response or you'll truncate it. Notice too that **tool results** are flagged as the biggest, noisiest source — they're the first thing to compress in agent loops. Every other line item is something you learned to produce in earlier sections; context engineering is allocating among them.*

A concrete budget makes this real. With a 200K window:

| Line item | Budget | Why |
|---|---|---|
| System prompt + instructions | ~2K | Stable, must always be present |
| Reserved for output | ~8K | The model needs room to answer |
| Long-term memories (recalled) | ~2K | A few pertinent facts ([03](./03-long-term-memory.md)) |
| Retrieved knowledge (RAG) | ~20K | Top-k reranked chunks for this query |
| Tool results | ~10K (compressed) | Summarize/clip raw outputs |
| Conversation history | remainder | Trim/summarize to fit ([02](./02-short-term-memory.md)) |

The numbers vary wildly by app, but the *practice* — assign each source a budget, then enforce it — is universal. A bigger window doesn't dissolve the problem; it raises the ceiling while cost, latency, and "lost in the middle" still push you to curate.

---

## ⚙️ How It Works

### The four strategies: Write · Select · Compress · Isolate

LangChain/LangGraph organize context engineering into four levers. Internalize these and you have a checklist for any context problem.

```mermaid
flowchart LR
    CE(("Context<br/>Engineering")) --> W["✍️ WRITE<br/>Persist context OUTSIDE the window<br/>(scratchpad, state, Store)<br/>so you can reload it later"]
    CE --> S["🎯 SELECT<br/>Pull in only what's relevant<br/>(retrieve memories, RAG chunks,<br/>the right tools) for THIS step"]
    CE --> C["🗜️ COMPRESS<br/>Shrink what you do include<br/>(summarize, clip, dedup tool output)"]
    CE --> I["🧩 ISOLATE<br/>Split context across agents/sub-calls<br/>so no single window holds it all"]

    classDef k fill:#e3f2fd,stroke:#1565c0,color:#000
    class W,S,C,I k
```
*Notice these are complementary, not alternatives. **Write** moves bulk to external stores (the whole point of [memory](./01-memory-systems-overview.md)). **Select** is retrieval — RAG and memory recall both *are* selection. **Compress** is trimming/summarization. **Isolate** is multi-agent decomposition ([Section 08](../08-multi-agent-systems/)) — give each sub-agent its own clean window. Most real systems use all four.*

| Strategy | What it does | Where you've seen it | Tools |
|---|---|---|---|
| **Write** | Keep context outside the window for later | [Short-term state](./02-short-term-memory.md), [long-term `Store`](./03-long-term-memory.md) | checkpointer, `Store`, scratchpad files |
| **Select** | Load only relevant context for this step | [RAG retrieval](../02-rag/06-rag-fundamentals.md), [retrieval memory](./05-retrieval-memory.md) | retrievers, semantic `search`, tool selection |
| **Compress** | Shrink included context | [Trimming/summarization](./02-short-term-memory.md) | `trim_messages`, summarization, output clipping |
| **Isolate** | Partition across agents/sub-calls | [Multi-agent](../08-multi-agent-systems/01-multi-agent-fundamentals.md) | sub-agents, sub-graphs, tool sandboxes |

### Assembly: building the window each call

Context assembly is an explicit pipeline that runs *before* the model call: gather candidates from each source, fit each to its sub-budget, order them, and concatenate.

```mermaid
flowchart LR
    Q["Current turn"] --> G["Gather candidates"]
    subgraph SRC["Sources (parallel)"]
        direction TB
        A["System/instructions"]
        B["Long-term memories<br/>(Store.search)"]
        D["RAG knowledge<br/>(retriever)"]
        E["Tool results<br/>(this loop)"]
        F["Conversation<br/>(state)"]
    end
    G --> SRC
    SRC --> FIT["Fit each to sub-budget<br/>(trim / summarize / clip)"]
    FIT --> ORD["Order by value & position<br/>(important → edges)"]
    ORD --> ASM["Assemble prompt"]
    ASM --> M["🤖 LLM (room reserved for output)"]

    classDef step fill:#fff3cd,stroke:#f57f17,color:#000
    class G,FIT,ORD,ASM step
```
*Notice "fit each to sub-budget" happens **per source** before assembly — you don't trim the whole blob at the end (that would let a giant tool output crowd out your system prompt). Budget and compress each line item independently, then order and assemble. This is the senior move that keeps any one source from cannibalizing the others.*

### Ordering effects: "lost in the middle"

Models do **not** attend uniformly across a long context. Empirically, content at the **beginning** and **end** of the window is recalled far better than content stuck in the **middle** — the *"lost in the middle"* effect (Liu et al., 2023). A fact buried in position 47 of 90 retrieved chunks may be effectively invisible, even though it's "in context."

```mermaid
flowchart LR
    subgraph CTX["Attention vs. position in a long context"]
        direction LR
        H1["⬆️ START<br/>high recall"] --- MID["⬇️ MIDDLE<br/>low recall<br/>(lost in the middle)"] --- H2["⬆️ END<br/>high recall"]
    end
    classDef hi fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef lo fill:#f8d7da,stroke:#c62828,color:#000
    class H1,H2 hi
    class MID lo
```
*Notice the U-shape. Put **must-not-miss** content (system instructions, the single most relevant memory or chunk, the actual question) at the **start or end** — never the dead middle. This is also why reranking matters: get the best chunk to the *top*, not just into the set.*

Practical placement rules:
- **System prompt + instructions: top.** They frame everything.
- **The current question / task: bottom**, immediately before generation — keep it salient.
- **Highest-value memory/chunk: near an edge**, not buried among lower-value ones.
- **Fewer, better items beat more, mediocre ones.** Reranking and dedup raise the *density* of useful tokens, which beats raw quantity.

### Compression in agent loops

In a looping agent, the fastest-growing line item is usually **tool results**. A single query can return a 50KB JSON blob; ten tool calls and your window is full of data the model glanced at once. Compress aggressively:
- **Clip** to the relevant fields/rows before inserting (don't paste the whole API response).
- **Summarize** old tool results once they're no longer the focus ("earlier search returned 12 results; relevant: #3, #7").
- **Offload then reference:** *write* the full result to state/a file (Write strategy) and keep only a short pointer/summary in the window — reload on demand.

```python
# Compress a noisy tool result before it enters the context window.
def compress_tool_result(raw: str, focus: str, model, max_chars: int = 1200) -> str:
    if len(raw) <= max_chars:
        return raw
    return model.invoke([{"role": "system", "content":
        f"Summarize this tool output, preserving anything relevant to: {focus}. "
        f"Be terse; keep concrete values (ids, numbers, errors)."},
        {"role": "user", "content": raw[:20000]}]).content
```

---

## 💻 Code Examples

### A token budget allocator

```python
from dataclasses import dataclass
from langchain_core.messages.utils import trim_messages, count_tokens_approximately
from langchain_core.messages import SystemMessage

@dataclass
class Budget:
    total: int = 200_000
    reserve_output: int = 8_000     # leave room for the answer
    system: int = 2_000
    memories: int = 2_000
    knowledge: int = 20_000
    tools: int = 10_000
    # conversation gets whatever remains

    @property
    def conversation(self) -> int:
        used = self.reserve_output + self.system + self.memories + self.knowledge + self.tools
        return max(self.total - used, 0)

def clip_to_tokens(text: str, max_tokens: int) -> str:
    """Cheap char-based clip; for precision use the model tokenizer."""
    approx_chars = max_tokens * 4         # ~4 chars/token heuristic
    return text if len(text) <= approx_chars else text[:approx_chars] + "\n…[truncated]"
```

### Assembling the window each call

```python
def assemble_context(*, system_prompt, memories, knowledge, tool_results,
                     conversation, user_input, budget: Budget, model):
    # 1) SELECT already happened upstream (retrieval/recall returned these).
    # 2) COMPRESS each source to its sub-budget, independently.
    sys_block   = clip_to_tokens(system_prompt, budget.system)
    mem_block   = clip_to_tokens("\n".join(f"- {m}" for m in memories), budget.memories)
    know_block  = clip_to_tokens("\n\n".join(knowledge), budget.knowledge)
    tool_block  = clip_to_tokens("\n".join(tool_results), budget.tools)
    convo       = trim_messages(conversation, strategy="last",
                                token_counter=count_tokens_approximately,
                                max_tokens=budget.conversation,
                                start_on="human", end_on=("human", "tool"))

    # 3) ORDER: instructions + memories + knowledge at the TOP (framing),
    #    conversation in the middle, the QUESTION last (edge = high recall).
    system = SystemMessage(
        f"{sys_block}\n\n"
        f"## What you know about the user\n{mem_block}\n\n"
        f"## Relevant knowledge\n{know_block}\n\n"
        f"## Recent tool results\n{tool_block}"
    )
    return [system, *convo, {"role": "user", "content": user_input}]

# Usage inside a node:
# msgs = assemble_context(system_prompt=SYS, memories=recalled, knowledge=chunks,
#                         tool_results=results, conversation=state["messages"],
#                         user_input=latest, budget=Budget(), model=model)
# response = model.invoke(msgs)
```

This single function *is* context engineering made concrete: **select** (inputs were retrieved upstream), **compress** (each source clipped/trimmed to its sub-budget), **order** (framing at top, question at bottom), with output room **reserved** by construction.

### Context engineering inside a LangGraph node

```python
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.runtime import Runtime
from dataclasses import dataclass

@dataclass
class Context:
    user_id: str

def smart_node(state: MessagesState, runtime: Runtime[Context]):
    cue = str(state["messages"][-1].content)
    ns = ("memories", runtime.context.user_id)

    # SELECT: recall memories + retrieve knowledge for THIS step only.
    memories = [m.value["data"] for m in runtime.store.search(ns, query=cue, limit=4)]
    knowledge = [d.page_content for d in retriever.invoke(cue)]   # your RAG retriever

    # COMPRESS + ORDER via the allocator above.
    msgs = assemble_context(
        system_prompt="You are a precise assistant.",
        memories=memories, knowledge=knowledge, tool_results=[],
        conversation=state["messages"], user_input=cue, budget=Budget(), model=model,
    )
    return {"messages": [model.invoke(msgs)]}
```

---

## 🌍 Real-World Connection

- **Production RAG assistants** ([Project 01](../12-projects/01-production-rag-system.md)) live or die on context engineering: rerank to get the *best* chunk to the top edge, clip chunks to a knowledge budget, and reserve space for citations and the answer. Teams that "just stuff top-20 chunks in" see accuracy *drop* from middle-of-context burial.
- **Coding agents** ([Project 05](../12-projects/05-coding-agent.md)) aggressively *isolate* and *write*: each subtask gets a fresh sub-agent window; large file contents are written to state and referenced by path, not pasted; tool outputs (test runs, greps) are summarized before re-entering the loop.
- **Enterprise copilots** ([Project 07](../12-projects/07-enterprise-copilot.md)) budget across many competing sources — policy memory, user profile, retrieved docs, tool results — and must keep the system/policy block at the top edge so guardrails are never lost in the middle.
- **Anthropic/OpenAI assistant products** apply all four levers continuously: persistent memory (write), retrieval (select), conversation summarization (compress), and tool sandboxing (isolate). The model is the same; the context engineering is the product.

---

## ✅ Best Practices
- **Budget per source, then enforce it.** Assign tokens to system/memory/knowledge/tools/conversation, and *reserve output room* — fit each source independently before assembling.
- **Put must-not-miss content at the edges** (top: instructions; bottom: the question). Avoid the dead middle for critical facts.
- **Rerank and dedup to raise token *density*.** Fewer, higher-value items beat more mediocre ones — both for accuracy and cost.
- **Compress tool outputs before they enter the loop**; offload bulky results to state/files and keep a pointer (Write + Compress).
- **Isolate when context gets crowded** — hand subtasks to sub-agents with their own windows ([multi-agent](../08-multi-agent-systems/)).
- **Make assembly explicit and observable.** A single `assemble_context` function you can log/trace beats ad-hoc string building scattered across nodes ([10 · Tracing](../10-observability-and-evaluation/03-tracing.md)).
- **Measure.** Track tokens-in per source and correlate with quality/cost; tune budgets from data, not vibes.

## ❌ Anti-Patterns
- **"Bigger window = no problem."** Larger windows raise the ceiling but cost, latency, and lost-in-the-middle still demand curation.
- **Stuffing everything in and hoping.** Maximal context ≠ maximal quality; noise actively degrades reasoning.
- **Trimming the whole blob at the end.** A giant tool result then crowds out the system prompt. Budget per source *before* assembly.
- **Burying the question in the middle** of a huge context — the model may never attend to it.
- **Pasting raw tool dumps** (full JSON/SQL) into the loop turn after turn — the fastest way to fill a window with noise.
- **Ignoring output reserve** — the response gets truncated mid-sentence.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model ignores a fact that *is* in context | "Lost in the middle" — buried mid-window | Move it to an edge; rerank to the top; reduce clutter |
| Answer cut off mid-sentence | No output reserve | Reserve output tokens in the budget |
| Accuracy drops as you add more chunks | Noise dilutes signal | Rerank + dedup; send fewer, better items |
| Cost/latency spike in agent loops | Uncompressed tool outputs accumulating | Clip/summarize tool results; offload + reference |
| `context_length_exceeded` despite trimming history | One source (often tools) unbudgeted | Per-source sub-budgets, enforced before assembly |
| Guardrail/policy instructions stop being followed | System block trimmed or buried | Pin it at the top edge; never trim it away |
| Hard to debug "why did it say that?" | Implicit, scattered context assembly | Centralize in one `assemble_context`; trace it |

---

## 🛠️ Exercise / Mini-Challenge

1. **Allocate a budget.** For a support copilot on a 128K-token model, design a token budget across system prompt, policy memory, user profile, retrieved KB articles, tool results, conversation, and output reserve. Justify each number, then implement it with the `Budget` dataclass and verify the parts sum to ≤ total.

2. **Reproduce lost-in-the-middle.** Build a context of 20 retrieved chunks where the answer-bearing chunk is at position 10. Ask the question and observe failures/weakness. Move that chunk to position 0, then to position 19 (last). Compare accuracy. *Lesson:* position is a lever, not a detail.

3. **Compress a tool loop.** Simulate an agent that calls a tool returning a 30KB JSON blob three times. First, paste raw results into the context each turn (watch tokens explode). Then apply `compress_tool_result` + offload-and-reference. Measure the token reduction and confirm the agent still answers correctly. Map each change to a Write/Select/Compress/Isolate lever.

4. **Name the levers.** Take any system you've built in this handbook and label, for one model call, which of write/select/compress/isolate you're using for each context source — and which you're *missing*. That gap list is your optimization backlog.

---

## 🎯 Key Takeaways
- **Context engineering is the discipline of deciding what goes into the context window each call** — assembling, ordering, compressing, and budgeting across competing sources. It's the senior skill that unifies RAG + memory + tools.
- The window is a **token budget with reserved output room**, not a bucket. Budget *per source* and fit each independently before assembling.
- Beat **"lost in the middle"** by placing must-not-miss content at the **edges** (instructions top, question bottom) and raising token *density* via reranking and dedup.
- **Compress tool outputs** and offload bulk to external state; in looping agents this is the difference between coherence and collapse.
- The four levers — **Write (persist outside), Select (retrieve relevant), Compress (shrink), Isolate (partition across agents)** — are a complete checklist; production systems use all four.

## 🔗 Related Topics
- ◀ Prev: [05 · Retrieval Memory](./05-retrieval-memory.md)
- This file unifies the whole section: [short-term](./02-short-term-memory.md) (compress), [long-term](./03-long-term-memory.md) (write), [retrieval memory](./05-retrieval-memory.md) (select).
- [02 · RAG Fundamentals](../02-rag/06-rag-fundamentals.md) · [02 · Advanced RAG](../02-rag/07-advanced-rag.md) — selection + reranking for the knowledge line item.
- [03 · Tools & Agents](../03-tools-and-agents/) — tool results are a major (and noisy) context source.
- [08 · Multi-Agent Fundamentals](../08-multi-agent-systems/01-multi-agent-fundamentals.md) — the Isolate lever in depth.
- [07 · Production Graph Architectures](../07-langgraph-advanced/12-production-graph-architectures.md) · [11 · Cost Optimization](../11-production/04-cost-optimization.md) — context budgeting as a cost/perf control.

## 📚 Interview Notes / Further Reading
- **Q: "What is context engineering and how is it different from prompt engineering?"** Prompt engineering crafts a good instruction; context engineering decides *the entire set of information* (instructions + memory + retrieved knowledge + tool results + conversation) that fills the window each call, including order and compression. It's a systems discipline, not a wording one.
- **Q: "What is 'lost in the middle' and how do you mitigate it?"** Models recall content at the start/end of a long context far better than the middle. Mitigate by placing critical content at the edges, reranking the best item to the top, and reducing total clutter.
- **Q: "Name the four context-management strategies."** Write (persist outside the window), Select (retrieve only what's relevant), Compress (summarize/clip), Isolate (split across agents/sub-calls).
- **Q: "How do you keep a long-running agent's context from blowing up?"** Compress/offload tool results, summarize old turns, recall memory selectively, reserve output room, and isolate subtasks into sub-agents.
- **Q: "Does a 1M-token window make context engineering obsolete?"** No — it raises the ceiling, but cost, latency, and lost-in-the-middle still reward curation; you can spend a huge window badly.
- Reading: [Karpathy on context engineering](https://x.com/karpathy/status/1937902205765607626) · ["Lost in the Middle" (Liu et al., 2023)](https://arxiv.org/abs/2307.03172) · [LangChain: context engineering for agents](https://blog.langchain.dev/context-engineering-for-agents/).
