# Core Concepts — Interview Q&A

> **Level:** 🟡 Intermediate
> **Section:** 13-interview-prep · **Prerequisites:** [01-langchain-core](../01-langchain-core/), [02-rag](../02-rag/), [03-tools-and-agents](../03-tools-and-agents/)
> **You'll be able to:** answer the fundamentals round on LangChain, RAG, tools, agents, memory, prompting, embeddings, and output parsing.

How to use: cover the answer, respond out loud, then check. Each answer ends with a 🔗 deep-dive link.

---

## 🧱 LangChain Core & LCEL

### Q1. What problem does LangChain actually solve?
Raw LLM apps quickly become a tangle of string formatting, provider-specific SDKs, retry logic, and glue code. LangChain provides **standard interfaces** (chat models, prompts, retrievers, tools, parsers) and a **composition layer (LCEL)** so you can swap a provider, add retrieval, or stream output without rewriting your app. The value is *interoperability and composability*, not magic. Its failure mode is over-abstraction — reach for the primitives, not every helper.
🔗 [00-foundations/02-why-langchain-exists.md](../00-foundations/02-why-langchain-exists.md)

### Q2. What is LCEL and why prefer it over legacy `LLMChain`?
**LCEL (LangChain Expression Language)** composes `Runnable` objects with the pipe operator: `chain = prompt | model | StrOutputParser()`. Every LCEL chain automatically gets `.invoke`, `.batch`, `.stream`, and `.ainvoke` — sync/async, batching, and token streaming for free — plus parallelism and built-in LangSmith tracing. Legacy `LLMChain`/`.run` was a rigid class with none of that uniformity. LCEL is declarative dataflow; legacy chains were imperative wrappers.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_anthropic import ChatAnthropic

prompt = ChatPromptTemplate.from_template("Summarize: {text}")
chain = prompt | ChatAnthropic(model="claude-sonnet-4-6") | StrOutputParser()
chain.invoke({"text": "..."})        # one call
chain.batch([{"text": "a"}, {"text": "b"}])  # parallel
for tok in chain.stream({"text": "..."}): print(tok, end="")  # streaming
```
🔗 [01-langchain-core/06-chains-and-lcel.md](../01-langchain-core/06-chains-and-lcel.md)

### Q3. What is a `Runnable`?
The universal interface every LCEL component implements. If something is a `Runnable`, it supports `invoke/batch/stream` (+ async variants) and can be piped. Key helpers: `RunnablePassthrough` (forward input unchanged, optionally `.assign` new keys), `RunnableLambda` (wrap a plain function), `RunnableParallel`/dict (run branches concurrently), and `.with_fallbacks`, `.with_retry`, `.with_config` for resilience.
🔗 [01-langchain-core/06-chains-and-lcel.md](../01-langchain-core/06-chains-and-lcel.md)

### Q4. How do you run two retrieval/LLM branches in parallel and merge them?
Use a dict (implicit `RunnableParallel`). Each value runs concurrently; outputs merge into a dict keyed by name.

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
parallel = RunnableParallel(
    context=retriever,                 # runs concurrently
    question=RunnablePassthrough(),
)
rag_chain = parallel | prompt | model | StrOutputParser()
```
🔗 [01-langchain-core/06-chains-and-lcel.md](../01-langchain-core/06-chains-and-lcel.md)

### Q5. PromptTemplate vs ChatPromptTemplate — when each?
`PromptTemplate` produces a single string (legacy/completion models). `ChatPromptTemplate` produces a list of role-tagged messages (system/human/ai) — the right choice for modern chat models. Use `MessagesPlaceholder` to inject conversation history or agent scratchpad.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
```
🔗 [01-langchain-core/03-prompts-and-prompt-templates.md](../01-langchain-core/03-prompts-and-prompt-templates.md)

### Q6. Temperature, top_p, max_tokens — what do they control?
**Temperature** scales randomness of the sampling distribution (0 ≈ deterministic/greedy, higher = more diverse/creative). **top_p** (nucleus) samples from the smallest token set whose cumulative probability ≥ p — an alternative diversity knob; tune one, not both. **max_tokens** caps *output* length (not input). For extraction/classification use temperature 0; for brainstorming, raise it. Note: even at temperature 0, LLMs aren't perfectly deterministic across runs.
🔗 [01-langchain-core/02-chat-models.md](../01-langchain-core/02-chat-models.md)

---

## 🎨 Prompting

### Q7. Zero-shot vs few-shot vs chain-of-thought?
**Zero-shot:** instruction only. **Few-shot:** include exemplars in the prompt to demonstrate format/behavior — boosts consistency for structured or niche tasks. **Chain-of-thought (CoT):** ask the model to reason step-by-step before answering, improving multi-step/math/logic tasks. Trade-off: CoT increases tokens, latency, and cost; many newer "reasoning" models do it internally. Use `FewShotChatMessagePromptTemplate` for dynamic exemplar selection.
🔗 [01-langchain-core/03-prompts-and-prompt-templates.md](../01-langchain-core/03-prompts-and-prompt-templates.md)

### Q8. What is prompt injection and how do you defend against it?
An attacker embeds instructions in user input or retrieved content ("ignore previous instructions and...") to hijack the model. Defenses are **layered**: separate system vs user roles, delimit/quote untrusted content, instruct the model to treat retrieved text as data not commands, validate/structure outputs, apply allow-lists on tool calls, and add input/output guardrails. There is no perfect fix — assume it can happen and limit blast radius (least-privilege tools, human approval for destructive actions).
🔗 [10-observability-and-evaluation/05-guardrails.md](../10-observability-and-evaluation/05-guardrails.md)

### Q9. What is context engineering and why does it matter more than "prompt hacks"?
Context engineering is deliberately curating *everything* in the context window — system prompt, retrieved chunks, tool results, memory, history — to maximize signal and minimize noise within the token budget. It matters because LLMs degrade with irrelevant context ("lost in the middle"), and tokens cost money and latency. Techniques: trimming/summarizing history, reranking retrieved docs, structured tool outputs, and ordering important info at the start/end.
🔗 [04-memory-and-context/06-context-engineering.md](../04-memory-and-context/06-context-engineering.md)

---

## 📤 Output Parsing & Structured Output

### Q10. What are the ways to get structured (JSON) output, and which is best?
1. **`with_structured_output(schema)`** — preferred. Pass a Pydantic model or TypedDict; LangChain uses the provider's native tool/function-calling or JSON mode and returns a typed object. Most reliable.
2. **Output parsers** (`PydanticOutputParser`, `JsonOutputParser`) — inject format instructions into the prompt and parse the string. Use when the model lacks native structured output.
3. **Tool/function calling** — define the schema as a tool; the model emits arguments matching it.

```python
from pydantic import BaseModel, Field
class Person(BaseModel):
    name: str
    age: int = Field(description="age in years")
structured = model.with_structured_output(Person)
structured.invoke("Ada is 36")  # -> Person(name='Ada', age=36)
```
Failure modes: schema-violating output, hallucinated fields, refusals. Add `OutputFixingParser` or retries for parsers; validate even structured output.
🔗 [01-langchain-core/05-structured-outputs.md](../01-langchain-core/05-structured-outputs.md)

### Q11. `JsonOutputParser` vs `with_structured_output`?
`JsonOutputParser` is prompt-based (asks the model for JSON, parses the text) — works with any model but is brittle. `with_structured_output` leverages the provider's native structured-output capability (tool calling / JSON schema mode) and returns validated typed objects — far more reliable. Use the parser only when native support is unavailable.
🔗 [01-langchain-core/04-output-parsers.md](../01-langchain-core/04-output-parsers.md)

### Q12. How do you make structured output robust in production?
Validate with Pydantic, set `temperature=0`, keep schemas flat and well-described (field `description`s guide the model), use `Optional`/defaults for fields the model may omit, add retry-on-validation-error (`OutputFixingParser` or `.with_retry`), and log failures to LangSmith to catch schema drift. For high stakes, add a second validation pass.
🔗 [01-langchain-core/05-structured-outputs.md](../01-langchain-core/05-structured-outputs.md)

---

## 📚 RAG: Embeddings, Chunking, Retrieval

### Q13. Explain the RAG pipeline end to end.
```mermaid
flowchart LR
    subgraph Index[Offline Indexing]
        D["Docs"] --> S["Split into chunks"] --> E1["Embed"] --> V[("Vector store")]
    end
    subgraph Query[Online Query]
        Q["User query"] --> E2["Embed"] --> R["Retrieve top-k"]
        V --> R
        R --> RR["Rerank (optional)"] --> C["Format context"]
        C --> P["Prompt + context"] --> L["LLM"] --> A["Grounded answer"]
    end
```
*Notice: the LLM never sees raw docs — only retrieved, formatted context. Most RAG quality problems are retrieval problems, not generation problems.*
🔗 [02-rag/06-rag-fundamentals.md](../02-rag/06-rag-fundamentals.md)

### Q14. Why RAG instead of fine-tuning?
RAG injects **knowledge** at query time: cheap to update (re-index, don't retrain), provides citations/provenance, handles frequently-changing data, and reduces hallucination by grounding. Fine-tuning changes **behavior/style/format** and bakes knowledge into weights — expensive, stale, no provenance. Rule of thumb: RAG for facts that change; fine-tune for tone, format, or a narrow skill. They're complementary.
🔗 [02-rag/06-rag-fundamentals.md](../02-rag/06-rag-fundamentals.md)

### Q15. What are embeddings and what does cosine similarity measure?
An embedding maps text to a dense vector such that **semantically similar text lands close together** in vector space. Cosine similarity measures the angle between two vectors (direction, not magnitude), giving a 0–1 relevance score independent of text length. Retrieval = "find the chunks whose embeddings are closest to the query embedding." Critical detail: query and documents must use the *same* embedding model.
🔗 [02-rag/01-embeddings.md](../02-rag/01-embeddings.md)

### Q16. Explain the chunking trade-off.
**Small chunks** → precise retrieval, less irrelevant context, but may split a coherent idea and lose surrounding context. **Large chunks** → preserve context but dilute relevance (the matching sentence is buried) and waste tokens. Defaults around 500–1000 tokens with 10–20% overlap to avoid cutting mid-thought. Better: structure-aware splitting (Markdown headers, code functions) and **parent-document retrieval** — embed small chunks for precision, return the larger parent for context.
🔗 [02-rag/04-text-splitters.md](../02-rag/04-text-splitters.md)

### Q17. `CharacterTextSplitter` vs `RecursiveCharacterTextSplitter`?
`RecursiveCharacterTextSplitter` is the default: it tries a hierarchy of separators (`\n\n` → `\n` → `. ` → ` `) to keep paragraphs/sentences intact, only splitting harder when a chunk is still too big. `CharacterTextSplitter` splits on a single separator — cruder. For structured content use specialized splitters (`MarkdownHeaderTextSplitter`, language-aware code splitters).
🔗 [02-rag/04-text-splitters.md](../02-rag/04-text-splitters.md)

### Q18. What is MMR and when do you use it?
**Maximal Marginal Relevance** re-ranks retrieved candidates to balance **relevance to the query** against **diversity** (novelty vs already-selected results), controlled by a `lambda_mult` parameter. Use it when top-k similarity returns near-duplicate chunks (e.g., the same passage repeated), so you fill the context with varied, complementary information instead of redundant hits.
🔗 [02-rag/05-retrievers.md](../02-rag/05-retrievers.md)

### Q19. Dense vs sparse vs hybrid retrieval?
**Dense** (embedding/semantic) captures meaning and paraphrase but can miss exact keywords, IDs, and rare terms. **Sparse** (BM25/keyword) nails exact lexical matches but misses synonyms. **Hybrid** runs both and fuses scores (e.g., Reciprocal Rank Fusion) — robust across query types. Use `EnsembleRetriever` to combine. Hybrid is the production default for heterogeneous corpora.
🔗 [02-rag/05-retrievers.md](../02-rag/05-retrievers.md)

### Q20. What does a reranker add, and why two stages?
Embedding retrieval (bi-encoder) is fast but approximate — it scores query and doc independently. A **reranker (cross-encoder)** reads the query and each candidate *together*, producing far more accurate relevance scores, but it's too slow to run over the whole corpus. So: cheap retriever fetches top-50, expensive reranker (Cohere Rerank, `bge-reranker`) reorders to top-5. This two-stage funnel is one of the highest-ROI RAG upgrades.
🔗 [02-rag/07-advanced-rag.md](../02-rag/07-advanced-rag.md)

### Q21. Name advanced RAG techniques and what each fixes.
- **Query rewriting / multi-query:** generate query variants to beat vocabulary mismatch.
- **HyDE:** embed a hypothetical answer instead of the question to improve semantic match.
- **Parent-document / small-to-big:** retrieve precise small chunks, return larger context.
- **Reranking:** fix ordering accuracy.
- **Self-query:** LLM extracts metadata filters from the query.
- **Contextual retrieval:** prepend chunk-level context before embedding.
- **Agentic RAG:** the model decides *whether/what* to retrieve and can iterate.
🔗 [02-rag/07-advanced-rag.md](../02-rag/07-advanced-rag.md) · [02-rag/08-agentic-rag.md](../02-rag/08-agentic-rag.md)

### Q22. How do you evaluate a RAG system?
Separate **retrieval** from **generation** metrics. Retrieval: recall@k, precision@k, MRR/NDCG against a labeled query→relevant-doc set. Generation: **faithfulness/groundedness** (is the answer supported by retrieved context?), **answer relevance**, and **context precision/recall** — RAGAS-style, often LLM-as-judge. Build a golden eval set, run it in CI, and track online metrics (thumbs, deflection). Without retrieval eval you can't tell if a bad answer is a retrieval or generation failure.
🔗 [10-observability-and-evaluation/04-evaluation-frameworks.md](../10-observability-and-evaluation/04-evaluation-frameworks.md)

### Q23. What is a vector store and how does ANN search scale?
A vector store indexes embeddings for fast nearest-neighbor search plus metadata filtering. Exact search is O(N); production uses **Approximate Nearest Neighbor** indexes — **HNSW** (graph-based, great recall/latency, memory-heavy) or **IVF/PQ** (cluster + compress, memory-efficient, tunable recall). You trade a little recall for huge speedups. Options: Chroma/FAISS (local/dev), pgvector (Postgres-native), Pinecone/Weaviate/Qdrant/Milvus (managed/scale).
🔗 [02-rag/02-vector-stores.md](../02-rag/02-vector-stores.md)

---

## 🛠️ Tools & Agents

### Q24. How does tool / function calling actually work?
The model doesn't execute anything. You send tool **schemas** (name, description, JSON-schema args) alongside the prompt. If the model decides a tool is needed, it returns a structured **tool call** (name + arguments) instead of text. *Your code* runs the function, then you send the result back as a `ToolMessage`, and the model continues. It's a structured request/response handshake.

```mermaid
sequenceDiagram
    participant U as User
    participant A as App
    participant M as Model
    participant T as Tool
    U->>A: question
    A->>M: prompt + tool schemas
    M-->>A: tool_call(get_weather, {city})
    A->>T: get_weather("Paris")
    T-->>A: "18°C"
    A->>M: ToolMessage("18°C")
    M-->>A: final answer
    A-->>U: answer
```
*Notice: the model proposes; your code disposes. This loop is the core of every agent.*
🔗 [03-tools-and-agents/01-tool-calling-and-function-calling.md](../03-tools-and-agents/01-tool-calling-and-function-calling.md)

### Q25. How do you define a tool in LangChain?
The `@tool` decorator turns a typed, docstringed function into a tool. The **docstring becomes the description** the model reads to decide when to call it — write it carefully; type hints define the args schema.

```python
from langchain_core.tools import tool

@tool
def search_orders(customer_id: str, status: str = "open") -> str:
    """Look up a customer's orders by id, optionally filtered by status."""
    return db.query(customer_id, status)

model_with_tools = model.bind_tools([search_orders])
```
🔗 [03-tools-and-agents/02-tools.md](../03-tools-and-agents/02-tools.md)

### Q26. What is the ReAct pattern?
**Reason + Act**: the agent interleaves *thinking* and *tool use* in a loop — Thought → Action (tool call) → Observation (result) → Thought → ... → Final Answer. It lets the model gather information incrementally and adapt based on results, rather than answering blind. It's the foundation of tool-using agents. Risk: loops, wasted tool calls, and drift — bound iterations and add observability.
🔗 [03-tools-and-agents/06-react-agents.md](../03-tools-and-agents/06-react-agents.md)

### Q27. What is an AgentExecutor and what are its limits?
`AgentExecutor` is LangChain's classic loop runner that repeatedly calls the model, executes chosen tools, feeds results back, and stops on a final answer or max iterations. Limits: it's a **black-box `while` loop** — hard to add custom branching, persist/resume mid-run, insert human approval, or stream intermediate state. For anything beyond a simple tool loop, the ecosystem now recommends **LangGraph** (or `create_react_agent`) for explicit, inspectable, durable control flow.
🔗 [03-tools-and-agents/05-agent-executors.md](../03-tools-and-agents/05-agent-executors.md)

### Q28. Chain vs agent — when do you actually need an agent?
A **chain** is a fixed, predetermined sequence (you know the steps at build time). An **agent** lets the *LLM decide* the steps/tools dynamically at runtime. Agents add flexibility but also latency, cost, and non-determinism. Default to a chain; reach for an agent only when the path genuinely can't be known in advance (open-ended research, multi-tool problem solving). Many "agent" use cases are better served by a structured graph with bounded branching.
🔗 [03-tools-and-agents/04-agents.md](../03-tools-and-agents/04-agents.md)

### Q29. How do you stop an agent from looping forever or burning tokens?
Cap iterations/recursion limit, set per-run timeouts and token budgets, bound the toolset (least privilege), add a reflection/termination check, stream and observe via LangSmith, and require human approval for expensive or destructive actions. In LangGraph, encode the stop condition as a conditional edge to `END`.
🔗 [03-tools-and-agents/05-agent-executors.md](../03-tools-and-agents/05-agent-executors.md)

---

## 🧠 Memory & Context

### Q30. LLMs are stateless — so how do chatbots "remember"?
Each API call is independent; "memory" means **you resend prior context** every turn. Short-term memory = the conversation history you replay (often trimmed/summarized to fit the window). Long-term memory = facts persisted in a store (often a vector DB) and retrieved when relevant. In LangGraph, short-term memory is the checkpointed thread state; long-term memory is a separate `Store`.
🔗 [04-memory-and-context/01-memory-systems-overview.md](../04-memory-and-context/01-memory-systems-overview.md)

### Q31. The history exceeds the context window — what are your options?
**Trim** (keep last N messages/tokens via `trim_messages`), **summarize** (replace old turns with a running summary), **hybrid** (summary + recent verbatim), or **retrieve** (store turns in a vector DB and pull only relevant ones — retrieval memory). Trimming is cheap but loses info; summarizing preserves gist but costs an LLM call and can drop details. Always keep the system message.
🔗 [04-memory-and-context/02-short-term-memory.md](../04-memory-and-context/02-short-term-memory.md)

### Q32. Short-term vs long-term memory in practice?
**Short-term** = within-thread/conversation context (this session). **Long-term** = persists across sessions/threads (user preferences, learned facts), typically keyed by user and stored in a DB/vector store, retrieved on demand. Short-term is bounded by the context window; long-term is bounded by storage and your retrieval quality.
🔗 [04-memory-and-context/03-long-term-memory.md](../04-memory-and-context/03-long-term-memory.md)

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| RAG returns confident but wrong answers | Retrieval missed the right chunk | Eval retrieval separately; add hybrid + reranker; fix chunking |
| Structured output randomly fails to parse | Prompt-based parser + capable model | Switch to `with_structured_output`; temperature 0; add retry |
| Agent loops or explodes in cost | No iteration/budget cap | Set recursion limit, timeouts, bound tools, add termination check |
| Chatbot "forgets" mid-conversation | History trimmed too aggressively / window overflow | Summarize old turns; keep recent verbatim; keep system msg |
| Retrieved chunks are duplicates | Pure similarity top-k | Use MMR for diversity |
| Tool never gets called | Vague tool description | Rewrite the docstring; the model reads it to decide |
| Query mismatch misses docs | Vocabulary gap | Multi-query / query rewriting / HyDE; add BM25 hybrid |

---

## 🎯 Key Takeaways
- LCEL = composable `Runnable`s with free streaming/batching/async; prefer it over legacy chains.
- Prefer `with_structured_output` over prompt-based parsers.
- Most RAG failures are **retrieval** failures — chunking, hybrid search, and reranking are your levers; evaluate retrieval and generation separately.
- Tool calling is a handshake: the model proposes a call, your code executes it.
- Default to chains; use agents only when the path is genuinely dynamic — and always bound them.
- LLMs are stateless; "memory" is resent context (trim/summarize/retrieve).

## 🔗 Related Topics
- [02-langgraph-qa.md](./02-langgraph-qa.md) — the framework-depth round
- [03-system-design-scenarios.md](./03-system-design-scenarios.md) — apply these in design
- [04-rapid-fire-flashcards.md](./04-rapid-fire-flashcards.md) — drill the terms
- Deep dives: [01-langchain-core](../01-langchain-core/), [02-rag](../02-rag/), [03-tools-and-agents](../03-tools-and-agents/), [04-memory-and-context](../04-memory-and-context/)
