# Rapid-Fire Flashcards

> **Level:** 🟡 Intermediate
> **Section:** 13-interview-prep · **Prerequisites:** the rest of the handbook
> **You'll be able to:** recall every key term in one breath — last-minute review before the interview.

How to use: cover the right column, define the term aloud, then check. 60+ terms grouped by area, plus gotcha Q&As at the end.

---

## 🦜 LangChain Core

| Term | One-line definition |
|---|---|
| **LangChain** | Standard interfaces + composition layer for building LLM apps (models, prompts, retrievers, tools, parsers). |
| **LCEL** | LangChain Expression Language — compose `Runnable`s with `|`; free streaming/batching/async. |
| **Runnable** | Universal interface implementing `invoke`/`batch`/`stream` (+ async); the unit LCEL pipes together. |
| **RunnablePassthrough** | Forwards input unchanged; `.assign()` adds keys without dropping the rest. |
| **RunnableParallel** | Runs multiple branches concurrently, merging outputs into a dict. |
| **RunnableLambda** | Wraps a plain Python function as a Runnable. |
| **ChatPromptTemplate** | Builds a list of role-tagged messages (system/human/ai) for chat models. |
| **MessagesPlaceholder** | Slot in a prompt template for injecting message history / scratchpad. |
| **StrOutputParser** | Extracts the plain string from a chat model's output. |
| **with_structured_output** | Preferred way to get typed/JSON output via native tool/JSON-schema mode. |
| **OutputFixingParser** | Re-prompts the model to repair output that failed to parse. |
| **bind_tools** | Attaches tool schemas to a model so it can emit tool calls. |
| **Temperature** | Randomness knob; 0 ≈ deterministic, higher = more diverse. |
| **top_p** | Nucleus sampling — smallest token set with cumulative prob ≥ p. |
| **max_tokens** | Cap on output length (not input). |
| **Callbacks** | Hooks for streaming, logging, and tracing events through a run. |

## 📚 RAG

| Term | One-line definition |
|---|---|
| **RAG** | Retrieval-Augmented Generation — ground the LLM in retrieved data at query time. |
| **Embedding** | Dense vector representation where semantically similar text is nearby. |
| **Cosine similarity** | Angle-based relevance score (0–1), length-independent. |
| **Chunking** | Splitting docs into retrievable pieces; precision vs context trade-off. |
| **RecursiveCharacterTextSplitter** | Default splitter; hierarchy of separators to keep text coherent. |
| **Chunk overlap** | Repeated tokens between chunks to avoid cutting ideas mid-thought. |
| **Vector store** | Index for fast nearest-neighbor search + metadata filtering. |
| **ANN** | Approximate Nearest Neighbor — trade a little recall for big speed. |
| **HNSW** | Graph-based ANN index; great recall/latency, memory-heavy. |
| **IVF / PQ** | Cluster + compress ANN index; memory-efficient, tunable recall. |
| **top-k** | Number of chunks retrieved per query. |
| **MMR** | Maximal Marginal Relevance — balances relevance vs diversity to cut redundancy. |
| **Dense retrieval** | Semantic/embedding search; captures meaning, misses exact terms. |
| **Sparse retrieval (BM25)** | Keyword search; exact matches, misses synonyms. |
| **Hybrid retrieval** | Fuse dense + sparse (e.g., RRF) for robustness. |
| **Reranker / cross-encoder** | Reads query+doc together for accurate reordering of candidates. |
| **HyDE** | Embed a hypothetical answer instead of the question to improve match. |
| **Multi-query** | Generate query variants to beat vocabulary mismatch. |
| **Parent-document retrieval** | Embed small chunks, return larger parent for context. |
| **Self-query retriever** | LLM extracts metadata filters from the natural-language query. |
| **Agentic RAG** | Model decides whether/what to retrieve and can iterate. |
| **Faithfulness/groundedness** | Is the answer actually supported by retrieved context? |
| **RAGAS** | Framework for RAG metrics (faithfulness, answer/context relevance). |

## 🛠️ Tools & Agents

| Term | One-line definition |
|---|---|
| **Tool calling** | Model emits a structured call (name + args); your code executes it. |
| **@tool** | Decorator turning a typed, docstringed function into a tool. |
| **ToolMessage** | Message carrying a tool's result back to the model. |
| **ReAct** | Reason + Act loop: Thought → Action → Observation → … → Answer. |
| **Agent** | LLM that chooses steps/tools dynamically at runtime. |
| **Chain** | Fixed, predetermined sequence of steps. |
| **AgentExecutor** | Legacy black-box agent loop runner; limited control/persistence. |
| **Toolkit** | A bundled set of related tools (e.g., SQL, file ops). |
| **Recursion / iteration limit** | Hard cap to stop runaway agent loops. |
| **Least privilege (tools)** | Give an agent only the tools it strictly needs. |

## 🧠 Memory

| Term | One-line definition |
|---|---|
| **Stateless** | LLM calls are independent; "memory" = resent context. |
| **Short-term memory** | Within-session conversation context (the replayed history). |
| **Long-term memory** | Cross-session facts persisted in a store, retrieved on demand. |
| **trim_messages** | Utility to keep history under a token/message budget. |
| **Summarization memory** | Replace old turns with a running summary to save tokens. |
| **Retrieval memory** | Store turns in a vector DB; pull only relevant ones. |
| **Context engineering** | Curating everything in the window for max signal / min noise. |
| **Lost in the middle** | LLMs under-attend to info in the middle of long context. |

## 🕸️ LangGraph

| Term | One-line definition |
|---|---|
| **LangGraph** | Stateful, cyclic orchestration engine for agents/workflows. |
| **State** | Shared typed object passed to every node; the source of truth. |
| **Node** | Function `(state) -> partial update`. |
| **Edge** | Control flow between nodes; fixed or conditional. |
| **Conditional edge** | Router function returning the next node (or `END`). |
| **Reducer** | Defines how a node's update merges into a state key (overwrite vs append). |
| **add_messages** | Reducer that appends + dedupes messages by id. |
| **MessagesState** | Prebuilt state with `messages: Annotated[list, add_messages]`. |
| **START / END** | Sentinel entry/exit nodes of a graph. |
| **Superstep** | One Pregel/BSP execution round; checkpoint boundary. |
| **Send API** | Spawns dynamic parallel node invocations (map-reduce fan-out). |
| **Checkpointer** | Saves state per superstep, keyed by `thread_id`. |
| **thread_id** | Identifies a conversation/session (a sequence of checkpoints). |
| **checkpoint_id** | A specific snapshot within a thread (for time-travel). |
| **MemorySaver** | In-memory checkpointer; dev only. |
| **PostgresSaver** | Durable, scalable production checkpointer. |
| **Store** | Cross-thread long-term memory API (`BaseStore`). |
| **interrupt()** | Pauses mid-node for human input; resume with `Command`. |
| **Command** | Object to update state and/or route (`goto`) or `resume`. |
| **interrupt_before/after** | Static breakpoints around a node (debugging/approval). |
| **Durable execution** | Survive crashes/pauses; resume from last checkpoint. |
| **Time-travel** | Inspect/replay/fork from a past checkpoint. |
| **create_react_agent** | Prebuilt production ReAct agent graph. |
| **ToolNode** | Prebuilt node that executes tool calls into state. |
| **tools_condition** | Prebuilt router: go to tools if a tool call was made, else end. |
| **Supervisor** | Centralized orchestrator routing to specialized sub-agents. |
| **Swarm** | Decentralized peer-to-peer agent handoffs. |
| **stream_mode** | `values`/`updates`/`messages`/`custom`/`debug` streaming options. |

## 🚀 Production

| Term | One-line definition |
|---|---|
| **LangSmith** | Observability/eval platform: tracing, datasets, judges. |
| **Tracing** | Recording the full tree of LLM/tool/node calls per run. |
| **LLM-as-judge** | Using an LLM to score outputs against a rubric. |
| **Offline eval** | Pre-deploy testing on a curated dataset; gates CI. |
| **Online eval** | Measuring quality on live traffic (thumbs, success rate). |
| **Golden dataset** | Curated labeled examples for regression testing. |
| **Guardrails** | Input/output checks for safety, format, PII, injection. |
| **Prompt injection** | Malicious instructions in user/retrieved content hijacking the model. |
| **Semantic cache** | Cache answers for semantically similar queries to cut cost/latency. |
| **Prompt caching** | Provider-side reuse of stable prompt prefixes. |
| **Model tiering** | Route easy queries to cheap models, hard ones to flagship. |
| **TTFT** | Time To First Token — perceived-latency metric; improved by streaming. |
| **Idempotency** | Re-running a node/effect yields the same result — vital for durable execution. |
| **Multi-tenancy** | Serving many isolated customers from shared infra. |

---

## 🎯 Gotcha Rapid-Fire Q&A

**Q: Does the LLM execute tools?** No — it *requests* a call; your code runs it and returns a `ToolMessage`.

**Q: At temperature 0, is output fully deterministic?** No — near-deterministic, but not guaranteed identical across runs.

**Q: Does `max_tokens` limit the prompt size?** No — it caps *output* tokens only.

**Q: Default LangGraph state behavior on a node return?** Overwrite — unless the key has a reducer (e.g., `add_messages`).

**Q: HITL `interrupt` without a checkpointer?** Won't work — pausing/resuming requires a checkpointer.

**Q: Same `thread_id` reused vs new each call — memory?** Reuse to remember; a new id starts fresh.

**Q: Best way to get JSON out — prompt the model to "respond in JSON"?** Prefer `with_structured_output` (native), not prompt-based parsing.

**Q: RAG returns a wrong answer — first thing to check?** Retrieval, not generation — did the right chunk get retrieved?

**Q: Do query and documents need the same embedding model?** Yes — mismatched models break similarity.

**Q: Does streaming reduce total latency?** No — it reduces *perceived* latency (TTFT); total stays similar.

**Q: RAG or fine-tuning for frequently-changing facts?** RAG (re-index, no retrain); fine-tune for behavior/format.

**Q: When NOT to use LangGraph?** Simple linear flows with no loops/branching/persistence/HITL — use an LCEL chain.

**Q: Parallel branches crash with `InvalidUpdateError` — why?** Concurrent writes to a key with no reducer; add one.

**Q: Cheapest big cost win on an existing RAG system?** Semantic cache for repeated queries (then model tiering).

**Q: Supervisor or swarm if you want easy tracing/control?** Supervisor (centralized); swarm is harder to trace.

**Q: What enforces tenant data isolation — the system prompt?** No — metadata/ACL filters at the retrieval & tool layer.

**Q: After a crash, durable execution may re-run a node — what must nodes be?** Idempotent.

**Q: MMR solves what problem?** Redundant/near-duplicate retrieved chunks (adds diversity).

**Q: Cross-encoder reranker over the whole corpus — why not?** Too slow; only rerank the retriever's top candidates.

**Q: `LLMChain.run` vs LCEL `.invoke` — which to use today?** LCEL Runnable interface; legacy chains are deprecated.

---

## 🔗 Related Topics
- [01-core-concepts-qa.md](./01-core-concepts-qa.md) · [02-langgraph-qa.md](./02-langgraph-qa.md) · [03-system-design-scenarios.md](./03-system-design-scenarios.md)
- Pair with the [cheatsheets](../cheatsheets/) for syntax recall.
