# 🩺 Troubleshooting — Index & Debugging Methodology

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** troubleshooting · **Prerequisites:** [01-langchain-core](../01-langchain-core/), [06-langgraph-fundamentals](../06-langgraph-fundamentals/)
> **You'll be able to:** debug LLM apps systematically — localize the failing layer, read traces, and reach the right reference fast.

LLM apps fail differently from normal software: outputs are **non-deterministic**, errors are often **silent** (a confident wrong answer, not a stack trace), and the bug can live in any of several layers — prompt, retrieval, tools, model, or orchestration. This section gives you a **methodology** plus three reference files.

---

## 📂 Files in This Section

| File | Use it when… |
|---|---|
| [common-pitfalls.md](./common-pitfalls.md) | "It runs but behaves wrong" — the top ~20 LangChain/LangGraph traps, symptom → why → fix |
| [debugging-guide.md](./debugging-guide.md) | "How do I even see what's happening?" — traces, `set_debug`, graph state, isolating steps |
| [error-reference.md](./error-reference.md) | "I have an exception/message" — look up the exact error, its cause, and the fix |

---

## 🧠 Core Debugging Methodology

The golden rule: **localize the layer before you change anything.** Most wasted debugging time comes from tweaking the prompt when the real bug is in retrieval (or vice versa).

```mermaid
flowchart TD
    Start["Unexpected behavior"] --> Q1{"Does it crash<br/>(exception)?"}
    Q1 -- Yes --> ERR["Go to error-reference.md<br/>match message → cause → fix"]
    Q1 -- No --> Q2{"Is output wrong<br/>or low quality?"}
    Q2 -- Yes --> ISO["Isolate the layer"]
    ISO --> L1{"Bad/empty retrieval?"}
    L1 -- Yes --> RAG["Fix ingestion/retrieval<br/>(rag-cheatsheet)"]
    L1 -- No --> L2{"Wrong tool / no tool call?"}
    L2 -- Yes --> TOOL["Fix tool schema/docstring<br/>(agents-cheatsheet)"]
    L2 -- No --> L3{"Prompt / format issue?"}
    L3 -- Yes --> PR["Fix prompt / structured output"]
    L3 -- No --> L4{"State / routing<br/>(LangGraph)?"}
    L4 -- Yes --> LG["Inspect get_state / reducers / edges"]
    L4 -- No --> MODEL["Model limits: tokens, temperature, model choice"]
    Q2 -- No, just slow/costly --> PERF["Profile: token counts, k, concurrency, caching"]

    classDef err fill:#f8d7da,stroke:#c62828,color:#000
    classDef fix fill:#d4f4dd,stroke:#2e7d32,color:#000
    class ERR,Q1 err
    class RAG,TOOL,PR,LG,MODEL,PERF fix
```
*Notice: split first on crash vs. wrong-output vs. slow; then binary-search the pipeline layer by layer.*

---

## 🔬 The 6-Step Loop

1. **Reproduce.** Pin `temperature=0` and a fixed seed/input so the failure is repeatable. Non-determinism that won't reproduce → run N times and look at the distribution.
2. **Observe.** Turn on tracing (LangSmith) or `set_debug(True)`. Look at the *actual* prompt sent and the *actual* raw response — not what you think you sent.
3. **Localize.** Binary-search the pipeline: print intermediate outputs, run each chain step alone, inspect retrieved docs, check `graph.get_state()`. Which layer first goes wrong?
4. **Hypothesize.** Form one specific guess ("the retriever returns off-topic chunks because chunk_size is too large").
5. **Fix one thing.** Change a single variable. Re-run. LLM debugging is ruined by changing prompt + retriever + model at once.
6. **Verify & guard.** Confirm the fix on multiple inputs; add an eval/test or assertion so it can't silently regress.

---

## 🎚️ Your Visibility Toolkit (at a glance)

| Tool | Reveals | Where |
|---|---|---|
| **LangSmith trace** | full call tree, prompts, tokens, latency, errors | set `LANGSMITH_TRACING=true` |
| `set_debug(True)` | verbose log of every Runnable step | `from langchain.globals import set_debug` |
| `set_verbose(True)` | lighter, human-readable step log | `from langchain.globals import set_verbose` |
| `graph.get_state(config)` | current LangGraph state + next node | [langgraph-cheatsheet](../cheatsheets/langgraph-cheatsheet.md) |
| `graph.get_state_history(config)` | full checkpoint timeline (time travel) | same |
| `chain.astream_events(..., version="v2")` | per-step events incl. tokens & tool calls | [lcel-cheatsheet](../cheatsheets/lcel-cheatsheet.md) |
| `.get_graph().print_ascii()` | the wiring of a chain/graph | both |

Details and examples → [debugging-guide.md](./debugging-guide.md).

---

## 🗂️ Error vs. Pitfall — which file?

```mermaid
flowchart LR
    A["I have a..."] --> B["Python exception<br/>or provider error?"]
    A --> C["Behavior that's<br/>wrong but doesn't crash?"]
    A --> D["No idea where<br/>to look?"]
    B --> E["error-reference.md"]
    C --> F["common-pitfalls.md"]
    D --> G["debugging-guide.md"]
    classDef f fill:#d4f4dd,stroke:#2e7d32,color:#000
    class E,F,G f
```
*Notice: exceptions → error-reference; silent misbehavior → common-pitfalls; "where do I start" → debugging-guide.*

---

## ✅ Pre-Flight Checklist (catch 80% before they bite)

- [ ] API keys loaded from `.env` (`load_dotenv()` called) and present in the environment.
- [ ] Using **provider packages** (`langchain_openai`, not `langchain.llms`).
- [ ] LangGraph: **checkpointer + `thread_id`** set if you need memory/HITL.
- [ ] LangGraph: every concurrently-written state key has a **reducer**.
- [ ] Tools have **specific docstrings** and typed/`Field`-described args.
- [ ] Structured output uses **`with_structured_output`**, not prose JSON.
- [ ] Tracing is **on** in dev so you can see the real prompts/responses.
- [ ] `recursion_limit` set for agent loops; the loop has a reachable `END`.

---

## 🎯 Key Takeaways
- **Localize before you fix.** Decide crash vs. wrong vs. slow, then binary-search layers.
- **Make it visible**: tracing + `set_debug` + `get_state` turn silent failures into observable ones.
- **Change one variable at a time** and verify across multiple inputs.
- Route by symptom: exception → error-reference, misbehavior → pitfalls, lost → debugging-guide.

## 🔗 Related Topics
- [cheatsheets](../cheatsheets/) · [10-observability-and-evaluation](../10-observability-and-evaluation/)
- [common-pitfalls.md](./common-pitfalls.md) · [debugging-guide.md](./debugging-guide.md) · [error-reference.md](./error-reference.md)
