# 🪤 Common Pitfalls (LangChain & LangGraph)

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** troubleshooting · **Prerequisites:** [cheatsheets](../cheatsheets/)
> **You'll be able to:** recognize the ~20 traps that bite almost everyone, understand *why* each happens, and apply the fix.

These are **"it runs but misbehaves" bugs** — no stack trace, just wrong/empty/slow/forgetful output. For exceptions, see [error-reference.md](./error-reference.md). For *how* to localize them, see [debugging-guide.md](./debugging-guide.md).

```mermaid
flowchart TD
    P["Pitfall categories"] --> M["Memory & State"]
    P --> L["Loops & Control"]
    P --> R["Retrieval / RAG"]
    P --> T["Tools & Agents"]
    P --> O["Output & Parsing"]
    P --> S["Streaming & Perf"]
    P --> I["Imports & APIs"]
    classDef c fill:#fff3cd,stroke:#f57f17,color:#000
    class M,L,R,T,O,S,I c
```
*Notice: most pitfalls cluster into these seven buckets — when stuck, ask "which bucket is this?"*

---

## 🧠 Memory & State

| # | Symptom | Why | Fix |
|---|---|---|---|
| 1 | Graph "forgets" everything between `invoke` calls | No checkpointer, or no `thread_id` passed | `compile(checkpointer=MemorySaver())` and pass `config={"configurable": {"thread_id": "..."}}` |
| 2 | `InvalidUpdateError: concurrent updates to key` | Two parallel nodes write the same state key with no reducer | Add a reducer (`Annotated[list, operator.add]`, `add_messages`, or custom merge) |
| 3 | State key keeps getting overwritten | No reducer → last-write-wins | Use `operator.add`/`add_messages` to accumulate instead of replace |
| 4 | Resume re-runs the whole graph | Passed fresh input instead of `None`/`Command(resume=...)` | Resume with `graph.invoke(None, config)` or `Command(resume=value)` |
| 5 | Memory grows unbounded, hits context limit | Full message history kept forever | Trim/summarize history; `trim_messages`, summary memory, or windowed state |

**Why #1 matters:** LangGraph is stateless across calls *by design*. State lives in the checkpointer keyed by `thread_id`. No checkpointer → each call starts blank. See [01-checkpointing](../07-langgraph-advanced/01-checkpointing.md).

```python
# Pitfall #2/#3 fix — declare a reducer:
from typing import Annotated, TypedDict
import operator
class State(TypedDict):
    results: Annotated[list, operator.add]   # parallel branches concatenate safely
```

---

## 🔁 Loops & Control Flow

| # | Symptom | Why | Fix |
|---|---|---|---|
| 6 | `GraphRecursionError: recursion limit reached` | Agent/graph loops with no reachable `END` | Fix the conditional edge so it can terminate; only then raise `recursion_limit` |
| 7 | Agent calls tools forever | Prompt/tools never let it conclude | Add stop criteria, better system prompt, or a max-steps guard node |
| 8 | Conditional edge never reaches the right branch | Router returns a name not in the path map | Ensure the router's return value matches keys in `add_conditional_edges(..., path_map)` |

> 🐛 Raising `recursion_limit` is almost never the real fix for #6 — it just delays the crash. The loop is missing a termination path. See [error-reference.md](./error-reference.md).

```python
# Pitfall #6 — a router that can actually finish:
def route(state):
    if state["steps"] > 10:        # hard guard
        return END
    return "tools" if state["messages"][-1].tool_calls else END
```

---

## 📚 Retrieval / RAG

| # | Symptom | Why | Fix |
|---|---|---|---|
| 9 | Retrieval returns irrelevant junk | Chunks too large/small; semantic mismatch | Tune `chunk_size`/`overlap`; try MMR; add reranking |
| 10 | Retrieval returns nothing / wrong language | Query and docs embedded with **different** models | Use the **same** embeddings model for both; rebuild index if changed |
| 11 | Answer ignores retrieved context | Prompt doesn't bind to context; `{context}` empty | "Answer using ONLY the context"; verify the context var is populated |
| 12 | Hallucinated facts in RAG | Low groundedness, weak prompt | Add "say I don't know"; rerank; measure faithfulness |
| 13 | Misses exact keywords/IDs/codes | Pure dense (semantic) search | Add BM25 hybrid via `EnsembleRetriever` |

**Why #10 is sneaky:** embeddings are only comparable within one model's vector space. Swapping the embeddings model without re-indexing makes every similarity score meaningless. See [01-embeddings](../02-rag/01-embeddings.md) and [rag-cheatsheet](../cheatsheets/rag-cheatsheet.md).

```python
# Pitfall #11 — verify retrieval BEFORE blaming the prompt:
docs = retriever.invoke("my question")
for d in docs:
    print(d.metadata, d.page_content[:120])   # are these even relevant?
```

---

## 🛠️ Tools & Agents

| # | Symptom | Why | Fix |
|---|---|---|---|
| 14 | Model never calls the tool | Vague docstring, or tools not bound | Write a specific docstring; `model.bind_tools([...])` (or pass `tools=` to the agent) |
| 15 | Tool gets wrong / malformed args | Weak/implicit arg schema | Use a Pydantic `args_schema` with `Field(description=...)` and type hints |
| 16 | "tool_call_id" mismatch / missing ToolMessage | Didn't return a `ToolMessage` per call | For each `tool_call`, append `ToolMessage(content=..., tool_call_id=call["id"])` |
| 17 | Tool runs but its output is ignored | Result not fed back as a message | Append the `ToolMessage` and call the model again |

> 🐛 #14 is the #1 agent bug. The model reads the **docstring** to decide whether/how to call a tool. `"""Multiply two integers."""` works; `"""helper."""` does not. See [02-tools](../03-tools-and-agents/02-tools.md) and [agents-cheatsheet](../cheatsheets/agents-cheatsheet.md).

---

## 🧾 Output & Parsing

| # | Symptom | Why | Fix |
|---|---|---|---|
| 18 | Structured output fails / `OutputParserException` | Asking for JSON in prose; model adds prose/markdown | Use `model.with_structured_output(Schema)` (native tool calling) |
| 19 | Intermittent parse failures | Non-deterministic formatting | `with_structured_output(..., include_raw=True)` and handle `parsing_error`; lower temperature |
| 20 | `KeyError` / blank prompt variable | Template `{var}` not in the input dict | Match keys exactly, or `.partial()` the constant ones; escape literal braces as `{{ }}` |

```python
# Pitfall #18/#19 — robust structured output:
res = model.with_structured_output(Ticket, include_raw=True).invoke(text)
if res["parsing_error"]:
    ...   # retry or fall back instead of crashing
ticket = res["parsed"]
```

---

## 🌊 Streaming & Performance

| # | Symptom | Why | Fix |
|---|---|---|---|
| 21 | Streaming yields one big chunk at the end | A non-streamable step buffers the whole output | Keep streamable parsers (`StrOutputParser`) last; avoid blocking fns mid-chain |
| 22 | LangGraph tokens not streaming to UI | Wrong `stream_mode` | Use `stream_mode="messages"` for token-level streaming |
| 23 | Slow & expensive | Huge `k`, no batching, no caching, oversized context | Retrieve-then-rerank; `.batch` with `max_concurrency`; cache; trim context |

---

## 📦 Imports & Deprecated APIs

| # | Symptom | Why | Fix |
|---|---|---|---|
| 24 | `ImportError` / deprecation warnings | Using legacy `langchain.llms`, `LLMChain`, old `ConversationChain` | Use provider packages + LCEL (`prompt | model | parser`); LangGraph for memory |
| 25 | `ModuleNotFoundError` for a provider | Provider package not installed | `pip install langchain-openai` (etc.) — providers are separate packages now |

> 🐛 `LLMChain`, `ConversationChain`, `initialize_agent`, and `from langchain.chat_models import ...` are **legacy**. The modern stack is LCEL for composition and LangGraph for stateful agents/memory. See [06-chains-and-lcel](../01-langchain-core/06-chains-and-lcel.md).

```python
# ❌ legacy
from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt); chain.run(text)

# ✅ modern
chain = prompt | model | StrOutputParser()
chain.invoke({"text": text})
```

---

## 🧭 Quick Triage Map

```mermaid
flowchart TD
    A["Misbehaving"] --> B{Forgets context?}
    B -- yes --> M["#1–5 Memory/State"]
    A --> C{Loops / won't stop?}
    C -- yes --> L["#6–8 Control flow"]
    A --> D{Bad answers from docs?}
    D -- yes --> R["#9–13 RAG"]
    A --> E{Tool not used / wrong args?}
    E -- yes --> T["#14–17 Tools"]
    A --> F{Output format wrong?}
    F -- yes --> O["#18–20 Parsing"]
    A --> G{Slow / no streaming?}
    G -- yes --> S["#21–23 Stream/Perf"]
    A --> H{Import/deprecation?}
    H -- yes --> I["#24–25 APIs"]
    classDef c fill:#fff3cd,stroke:#f57f17,color:#000
    class M,L,R,T,O,S,I c
```
*Notice: this maps each symptom bucket to its numbered rows above.*

---

## ✅ Best Practices to Avoid Most of These
- Turn on **tracing** in dev so misbehavior is visible, not guessed.
- LangGraph: always **checkpointer + `thread_id`**; **reducers** on shared keys.
- Tools: **specific docstrings**, typed/`Field`-described args.
- Output: **`with_structured_output`** over prose JSON; `include_raw=True` for safety.
- RAG: same embeddings model everywhere; **verify retrieval** before tuning the prompt.
- Use **provider packages + LCEL/LangGraph**; avoid legacy chains.

## 🎯 Key Takeaways
- The most common bugs are **missing checkpointer, missing reducer, vague tool docstrings, and prose-JSON parsing.**
- `GraphRecursionError` ≠ "limit too low" — it's almost always a missing termination path.
- **Verify retrieval output directly** before blaming the prompt.
- Migrate off `LLMChain`/`langchain.llms`; the modern path is LCEL + LangGraph.

## 🔗 Related Topics
- [error-reference.md](./error-reference.md) · [debugging-guide.md](./debugging-guide.md)
- [cheatsheets](../cheatsheets/) · [01-langchain-core](../01-langchain-core/) · [06-langgraph-fundamentals](../06-langgraph-fundamentals/)
