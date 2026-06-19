# 01 · LangChain Core

> The six primitives that everything else in this handbook is built on: **Models, Chat Models, Prompts, Output Parsers, Structured Outputs, and Chains (LCEL).** Master these and you can read, write, and debug *any* LangChain or LangGraph code.

If [Section 00 — Foundations](../00-foundations/) answered *why* LangChain exists, this section answers *what it is made of*. Almost every advanced topic later — RAG retrievers, agents, multi-agent supervisors, LangGraph nodes — is ultimately a **composition of the primitives you learn here**. A retriever is a Runnable. A tool-calling agent is a model with `bind_tools` wrapped in a loop. A LangGraph node is usually just an LCEL chain. So this is not "the easy intro section you can skim" — it is the load-bearing foundation.

---

## 🧭 The Big Picture: How the Pieces Compose

The core insight of LangChain is that an LLM application is a **pipeline**: you take some input, turn it into a prompt, send it to a model, and turn the model's raw text back into something your program can use. LangChain gives each stage a first-class, composable object.

```mermaid
flowchart LR
    IN["Input dict<br/>{topic, question, ...}"] --> P["Prompt Template<br/>(03)"]
    P -->|"PromptValue<br/>(messages)"| M["Chat Model<br/>(01, 02)"]
    M -->|"AIMessage<br/>(raw text / tool calls)"| O["Output Parser<br/>(04)"]
    O --> OUT["Typed Python<br/>str · dict · Pydantic"]

    M -.->|"or, skip the parser"| SO["with_structured_output<br/>(05)"]
    SO --> OUT

    subgraph LCEL["Composed with LCEL — the | operator (06)"]
        P
        M
        O
    end

    classDef prompt fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef model fill:#fff3cd,stroke:#f57f17,color:#000
    classDef parser fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef out fill:#f3e5f5,stroke:#6a1b9a,color:#000
    class P prompt
    class M,SO model
    class O parser
    class IN,OUT out
```

*Notice: data flows left-to-right through stages, and every arrow is a contract. The whole pipeline `prompt | model | parser` is itself a single object you can `.invoke()`, `.stream()`, or `.batch()`. That uniformity — the **Runnable interface** — is the heart of LangChain.*

The two paths to a typed result are worth internalizing now:
- **Path A (parser):** model emits text → an [output parser](./04-output-parsers.md) coerces it into a structure. Flexible, streaming-friendly, works with any model.
- **Path B (structured output):** you call [`with_structured_output`](./05-structured-outputs.md) and the *model itself* (via tool/function calling or JSON mode) returns the structure. More reliable when the provider supports it.

Knowing which path to choose — and why — is one of the most practical skills this section teaches.

---

## 📚 Files in This Section

| # | File | What it covers | Level |
|---|---|---|---|
| 01 | [Models & Providers](./01-models-and-providers.md) | `LLM` vs `ChatModel`, the provider-package ecosystem, `init_chat_model`, common params (temperature, max_tokens, timeout, retries, stop), portability, multimodal, caching, rate limits, **fallbacks** | 🟢 |
| 02 | [Chat Models](./02-chat-models.md) | Message types (System/Human/AI/Tool), roles, `.invoke` with message lists, **streaming** (`.stream`/`astream`), batching, token-usage metadata, multimodal messages, `trim_messages` | 🟢 |
| 03 | [Prompts & Prompt Templates](./03-prompts-and-prompt-templates.md) | `PromptTemplate` vs `ChatPromptTemplate`, `MessagesPlaceholder`, partials, **few-shot** templates, prompt composition, the prompt hub, prompt-design best practices | 🟢 |
| 04 | [Output Parsers](./04-output-parsers.md) | Why parse, `StrOutputParser`, `JsonOutputParser`, Pydantic parsers, `format_instructions`, `OutputFixingParser` / retry parsers, streaming-compatible parsing | 🟡 |
| 05 | [Structured Outputs](./05-structured-outputs.md) | `with_structured_output`, the three methods (tool calling / JSON mode / `json_schema`), Pydantic & TypedDict schemas, validation, nested/optional/enum fields, robustness, parser vs structured output | 🟡 |
| 06 | [Chains & LCEL](./06-chains-and-lcel.md) | The **Runnable** interface in depth: pipe operator, `RunnablePassthrough`, `RunnableParallel`, `RunnableLambda`, `RunnableBranch`, `.with_config/.with_fallbacks/.with_retry`, streaming through chains, **legacy chains vs LCEL** | 🟡 |

---

## 🛤️ Recommended Reading Order

```mermaid
flowchart TD
    A["01 · Models & Providers<br/>How to talk to an LLM at all"] --> B["02 · Chat Models<br/>Messages, streaming, tokens"]
    B --> C["03 · Prompts & Templates<br/>How to construct the input reliably"]
    C --> D["04 · Output Parsers<br/>How to read the output reliably"]
    D --> E["05 · Structured Outputs<br/>Let the model return structure directly"]
    E --> F["06 · Chains & LCEL<br/>Wire it all together composably"]

    F --> NEXT["▶ Section 02 · RAG<br/>and Section 03 · Tools & Agents"]

    classDef done fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef next fill:#e3f2fd,stroke:#1565c0,color:#000
    class A,B,C,D,E,F done
    class NEXT next
```

*Read top-to-bottom: each file assumes the one above it. By file 06 you'll be composing everything into a single pipeline.*

**Suggested approach:**
1. Read **01 → 02** back-to-back; together they cover "how do I actually call a model and read its response."
2. Read **03 → 04** as the input/output pair: building the prompt, then reading the result.
3. **05** is the modern, preferred way to get structured data — read it right after 04 so you can compare the two approaches.
4. **06** ties everything together with LCEL. After this file, re-read the diagram at the top of this page — it should feel obvious.

---

## ✅ What You Should Be Able To Do After This Section

- Call any chat model with `init_chat_model` and swap providers without rewriting your app.
- Stream tokens to a UI and read token-usage metadata for cost tracking.
- Build prompts with templates, placeholders, partials, and few-shot examples.
- Get reliable structured data out of a model two different ways — and know which to use.
- Compose a multi-step pipeline with LCEL, run parts in parallel, add fallbacks and retries, and stream the result end-to-end.

---

## 🔗 Where This Leads

- **[Section 02 · RAG](../02-rag/)** — retrievers and the RAG chain are LCEL pipelines built on these exact primitives.
- **[Section 03 · Tools & Agents](../03-tools-and-agents/)** — agents are chat models with `bind_tools` plus a loop; [structured outputs](./05-structured-outputs.md) and [tool calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md) share the same machinery.
- **[Section 06 · LangGraph Fundamentals](../06-langgraph-fundamentals/)** — a graph node is typically just one of the LCEL chains you build here.
- **[LCEL Cheatsheet](../cheatsheets/lcel-cheatsheet.md)** · **[LangChain Cheatsheet](../cheatsheets/langchain-cheatsheet.md)** — keep these open while you work.

> 🎯 **Section thesis:** LangChain is a small number of composable primitives wearing one uniform interface (`Runnable`). Learn the primitives and the interface here, and the rest of the handbook is "just" combining them in increasingly powerful ways.
