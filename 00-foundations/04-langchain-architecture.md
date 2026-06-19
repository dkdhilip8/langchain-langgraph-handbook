# LangChain Architecture

> **Level:** 🟡 Intermediate
> **Section:** 00-foundations · **Prerequisites:** [Why LangChain Exists](./02-why-langchain-exists.md)
> **You'll be able to:** name the packages in the LangChain ecosystem, explain the universal Runnable/LCEL interface, and identify the core data types that flow through every chain.

## 📌 What You'll Learn
- The **package ecosystem**: `langchain-core`, `langchain`, `langchain-community`, partner/provider packages, `langgraph`, `langserve`, `langsmith` — and what each is *for*.
- The **Runnable** abstraction and its universal interface: `invoke` / `stream` / `batch` (+ async + `config`).
- **LCEL** composition — how `|` builds pipelines, and the runnable "primitives" that glue them.
- The **core data types**: Messages, Documents, and PromptValue — the currency that flows between components.
- How the layers **compose** into an application.

## 🧠 Intuition First (Why This Exists)

[Lesson 02](./02-why-langchain-exists.md) told you *why* LangChain exists — to standardize the plumbing behind one interface. This lesson opens the hood and shows you *how it's built*, so you can reason about it, import the right thing, and debug confidently instead of treating it as magic.

Two ideas carry the whole architecture, and if you internalize them the rest is detail:

1. **One interface, everywhere — the `Runnable`.** Every composable thing (a model, a prompt, a parser, a retriever, a tool, an entire chain) implements the *same* small set of methods. Learn it once.
2. **A few standard data types flow between those Runnables.** A `PromptValue` comes out of a prompt; `Messages` go into and out of a chat model; `Documents` come out of a retriever. Components agree on these shapes, so they connect.

> 🧠 **Analogy:** Think of LangChain as a kit of electrical components with a **standard plug** (the Runnable interface) carrying a **standard voltage** (the core data types). Because every component has the same plug and runs on the same voltage, you can chain a prompt into a model into a parser the way you'd plug a lamp into a power strip into the wall — no adapters, no rewiring. The packages (below) are just the *boxes* those components ship in, organized so you install only what you need and the core stays lean and stable.

**What life was like before the package split.** Early LangChain was one giant package that bundled core abstractions, hundreds of third-party integrations, and legacy chains together. That meant heavy installs, slow imports, and a release for *any* integration's change rippling through everyone. The ecosystem was refactored into **layered packages**: a tiny stable core, a focused main package, a big community package for the long tail of integrations, and **independently versioned provider packages** so (say) an Anthropic SDK bump doesn't force everyone to upgrade. Understanding this layout is the difference between "why won't my import work?" and knowing exactly where each thing lives.

## 🏗️ Mental Model — The Package Ecosystem

```mermaid
flowchart TB
    subgraph CORE["🟢 langchain-core (tiny, ultra-stable)"]
        RUN["Runnable interface + LCEL"]
        TYPES["Core data types:<br/>Messages · Documents · PromptValue"]
        BASE["Base abstractions:<br/>BaseChatModel · BaseRetriever · BaseTool · BaseOutputParser"]
    end

    subgraph MAIN["🟡 langchain (cognitive architecture)"]
        CHAINS["Chains, retrieval logic,<br/>generic agent helpers"]
    end

    subgraph PARTNER["🟡 Partner / provider packages (independently versioned)"]
        P1["langchain-openai"]
        P2["langchain-anthropic"]
        P3["langchain-google-genai"]
        P4["langchain-chroma · ..."]
    end

    subgraph COMM["🟡 langchain-community (the long tail)"]
        C1["Community integrations:<br/>loaders, stores, tools,<br/>third-party models"]
    end

    subgraph GRAPH["🔴 langgraph (stateful orchestration)"]
        LG["StateGraph · nodes · edges<br/>checkpointers · the agent loop"]
    end

    subgraph PLAT["Platform & tooling (separate concerns)"]
        LS["langsmith<br/>(tracing · eval · monitoring)"]
        SRV["langserve<br/>(serve a Runnable as an API)"]
    end

    CORE --> MAIN
    CORE --> PARTNER
    CORE --> COMM
    CORE --> GRAPH
    MAIN --> GRAPH
    PARTNER -.depends on.-> CORE
    LS -.observes.-> CORE
    SRV -.deploys.-> CORE

    classDef core fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef mid fill:#fff3cd,stroke:#f57f17,color:#000
    classDef adv fill:#f8d7da,stroke:#c62828,color:#000
    classDef plat fill:#e3f2fd,stroke:#1565c0,color:#000
    class RUN,TYPES,BASE core
    class CHAINS,P1,P2,P3,P4,C1 mid
    class LG adv
    class LS,SRV plat
```

*Notice that **everything depends on `langchain-core`** (the arrows all originate there) and **nothing depends on the integrations** — `langchain-core` knows about no specific provider. That inversion is deliberate: the core stays tiny and rock-stable, while volatile integration code lives in independently versioned packages that can change without disturbing it. This is why you install `langchain-anthropic` *separately* from `langchain` — and why a provider SDK update doesn't force a core upgrade.*

## ⚙️ How It Works

### The packages, one by one

| Package | Role | What's inside | When you install it |
|---|---|---|---|
| **`langchain-core`** | The stable foundation | The `Runnable` interface & LCEL; core data types (Messages, Documents, PromptValue); base classes (`BaseChatModel`, `BaseRetriever`, `BaseTool`, `BaseOutputParser`). **No third-party deps.** | Always (usually pulled in transitively) |
| **`langchain`** | The "cognitive architecture" | Chains, retrieval logic, generic (provider-agnostic) helpers | When you use higher-level chains/retrieval helpers |
| **Partner/provider packages** | One integration each, **independently versioned** | `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-chroma`, etc. | One per provider/integration you use |
| **`langchain-community`** | The long tail of integrations | Many document loaders, vector stores, tools, and third-party model wrappers maintained by the community | When an integration you need lives here |
| **`langgraph`** | Stateful, cyclic orchestration | `StateGraph`, nodes, edges, reducers, checkpointers, the prebuilt agent | When you build agents/durable workflows ([lesson 05](./05-langgraph-architecture.md)) |
| **`langsmith`** | Observability & evaluation | Tracing, datasets, evaluators, monitoring | For [observability/eval](../10-observability-and-evaluation/01-langsmith.md) (works with or without the rest) |
| **`langserve`** | Deployment | Turn a Runnable into a REST API quickly | When serving a chain over HTTP |

> 🐛 **A modern-LangChain gotcha:** as the ecosystem matured, *legacy* functionality (old chains, some retrievers, the indexing API, community re-exports) was moved out of the lean core into a separate **`langchain-classic`** package. If an old tutorial's `from langchain.chains import ...` import fails, the symbol may now live in `langchain-classic` or have a modern LCEL replacement. Prefer the modern import paths shown throughout this handbook.

### The Runnable interface — the universal contract

A **Runnable** is anything that takes an input and produces an output through a standard set of methods. This is the spine of LangChain. Every component implements it, so everything composes.

```mermaid
flowchart LR
    IN["input"] --> R["Runnable"]
    R --> OUT["output"]

    R --> M1["invoke(input, config?) → output"]
    R --> M2["stream(input, config?) → Iterator[chunk]"]
    R --> M3["batch([inputs], config?) → [outputs]"]
    R --> M4["ainvoke / astream / abatch<br/>(async equivalents)"]

    CFG["config (RunnableConfig):<br/>callbacks · tags · metadata ·<br/>max_concurrency · run_name ·<br/>recursion_limit"] -.passed to.-> R

    classDef core fill:#fff3cd,stroke:#f57f17,color:#000
    class R core
```

*Notice three method families plus an optional `config`. The **sync trio** (`invoke`/`stream`/`batch`), the **async trio** (`ainvoke`/`astream`/`abatch`), and a `RunnableConfig` you can thread through any call to attach callbacks, tags, concurrency limits, and tracing. Because the interface is uniform, *any* Runnable gives you all of these — including streaming and batching — without the component author writing them.*

**The methods you'll use constantly:**

| Method | What it does | Typical use |
|---|---|---|
| `invoke(input)` | One input → one output, synchronously | The default call |
| `stream(input)` | Yields output chunks as they're produced | User-facing, low perceived latency |
| `batch(inputs)` | Many inputs in parallel | Bulk/offline processing |
| `ainvoke` / `astream` / `abatch` | Async equivalents | Servers, high concurrency |

**Composition utilities** (also Runnables) let you build non-linear shapes inside a pipeline:

| Utility | Purpose |
|---|---|
| `RunnablePassthrough` | Pass input through unchanged (often to keep the original alongside a transform) |
| `RunnableParallel` (a dict of Runnables) | Run several Runnables on the same input concurrently, returning a dict |
| `RunnableLambda` | Wrap a plain Python function as a Runnable so it can join a chain |
| `.with_retry()` / `.with_fallbacks()` | Add resilience declaratively |
| `.bind(...)` | Pre-set arguments (e.g. `bind_tools`, stop sequences) on a Runnable |

### LCEL — composing Runnables with `|`

**LCEL (LangChain Expression Language)** is the declarative way to wire Runnables together. The pipe `|` means "feed the output of the left into the right," and — crucially — **the result is itself a Runnable**, so it has all the same methods and can be composed further.

```mermaid
flowchart LR
    subgraph CHAIN["chain = prompt | model | parser  (itself a Runnable)"]
        direction LR
        D["{topic: 'RAG'}"] --> P["PromptTemplate"]
        P -->|"PromptValue"| Mo["ChatModel"]
        Mo -->|"AIMessage"| Pa["StrOutputParser"]
        Pa --> S["'RAG is...'  (str)"]
    end

    CHAIN -. inherits .-> METHODS["invoke · stream · batch ·<br/>async · config — all free"]

    classDef step fill:#fff3cd,stroke:#f57f17,color:#000
    class P,Mo,Pa step
```

*Notice the **data types on the edges**: a dict goes into the prompt, which emits a **PromptValue**, which the model turns into an **AIMessage**, which the parser turns into a **str**. Each component knows what shape to expect and produce — that agreement is what makes `|` "just work." And because the composed `chain` is a Runnable, you can `chain.stream(...)`, `chain.batch(...)`, or pipe it into yet another step.*

A slightly richer LCEL shape, using parallel branches and a passthrough — this is the canonical RAG-style assembly:

```mermaid
flowchart LR
    Q["question (str)"] --> RP["RunnableParallel"]
    RP --> B1["context: retriever | format_docs"]
    RP --> B2["question: RunnablePassthrough()"]
    B1 --> J["{context, question}"]
    B2 --> J
    J --> P["prompt"] --> M["model"] --> O["parser"]

    classDef util fill:#d4f4dd,stroke:#2e7d32,color:#000
    class RP,B2 util
```

*Notice `RunnableParallel` runs two branches on the same input — one fetches and formats context, the other passes the question straight through — and merges them into a dict the prompt consumes. This is exactly how a [RAG chain](../02-rag/06-rag-fundamentals.md) is built, and it's all Runnables composed with LCEL.*

### Core data types — the currency between components

Three data types do most of the work. Knowing them demystifies what flows on the edges of every chain.

```mermaid
classDiagram
    class BaseMessage {
        +content: str | list
        +additional_kwargs: dict
    }
    class SystemMessage
    class HumanMessage
    class AIMessage {
        +tool_calls: list
    }
    class ToolMessage {
        +tool_call_id: str
    }
    BaseMessage <|-- SystemMessage
    BaseMessage <|-- HumanMessage
    BaseMessage <|-- AIMessage
    BaseMessage <|-- ToolMessage

    class Document {
        +page_content: str
        +metadata: dict
    }

    class PromptValue {
        +to_string()
        +to_messages()
    }
```

*Notice the **Message** hierarchy mirrors chat roles: `SystemMessage` (instructions), `HumanMessage` (user input), `AIMessage` (model output, which may carry `tool_calls`), and `ToolMessage` (a tool's result, tied back by `tool_call_id`). A list of these is the universal "conversation" shape every chat model speaks.*

**The three types in words:**

- **Messages** (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`) — the units of a chat conversation. Chat models consume a *list of messages* and produce an `AIMessage`. This is also the [shape LangGraph state revolves around](./05-langgraph-architecture.md).
- **Document** — `page_content` (the text) + `metadata` (source, page, IDs, etc.). The output of [document loaders](../02-rag/03-document-loaders.md) and [retrievers](../02-rag/05-retrievers.md); the unit of RAG.
- **PromptValue** — the intermediate a prompt template produces. It can render `to_string()` (for text/completion models) or `to_messages()` (for chat models), so the *same* prompt works with either kind of model. That's why a prompt slots cleanly before a model in a chain.

### Putting the layers together

```mermaid
flowchart TB
    subgraph DATA["Core data types (langchain-core)"]
        DT["Messages · Documents · PromptValue"]
    end
    subgraph IFACE["Runnable interface + LCEL (langchain-core)"]
        IF["invoke/stream/batch · the | operator"]
    end
    subgraph COMP["Components"]
        CC["ChatModel · Prompt · Parser ·<br/>Retriever · Tool (provider & community pkgs)"]
    end
    subgraph CHAIN["Chains (LCEL)"]
        CH["prompt | retriever | model | parser"]
    end
    subgraph ORCH["Orchestration"]
        OR["LangGraph: stateful, cyclic agents"]
    end

    DATA --> IFACE --> COMP --> CHAIN --> ORCH

    classDef base fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef mid fill:#fff3cd,stroke:#f57f17,color:#000
    classDef adv fill:#f8d7da,stroke:#c62828,color:#000
    class DT,IF base
    class CC,CH mid
    class OR adv
```

*Notice the clean dependency direction (bottom → top): data types are the foundation; the Runnable interface standardizes how things are called; components implement that interface; chains compose components; and LangGraph orchestrates when you need loops/state. Each layer only knows about the ones beneath it.*

## 💻 Code Examples

> 💡 Install the pieces first ([Environment Setup](./06-environment-setup.md)). Use a model that exists in your account.

### 1. The Runnable interface is the same across components

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Define {term} in one sentence.")
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
parser = StrOutputParser()

# Each of these is a Runnable — and supports the SAME methods:
prompt.invoke({"term": "LCEL"})          # → a PromptValue
model.invoke("hello")                    # → an AIMessage
parser.invoke(model.invoke("hello"))     # → a str

# Because the interface is uniform, they compose. The chain is ALSO a Runnable.
chain = prompt | model | parser
print(chain.invoke({"term": "LCEL"}))    # → "LCEL is LangChain's declarative way to..."
```

### 2. You get streaming, batching, and async for free

```python
# Same `chain` from above — no extra code needed for these:

# Stream chunks as they arrive:
for chunk in chain.stream({"term": "embeddings"}):
    print(chunk, end="", flush=True)

# Batch many inputs in parallel:
print(chain.batch([{"term": "RAG"}, {"term": "tokens"}, {"term": "agents"}]))

# Async (e.g. inside a web server):
# result = await chain.ainvoke({"term": "vector store"})

# Attach config — tags/metadata for tracing, concurrency caps for batch:
chain.invoke({"term": "Runnable"}, config={"tags": ["demo"], "run_name": "define"})
```

### 3. LCEL composition utilities (parallel + passthrough)

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# A toy "retriever" as a plain function, wrapped so it becomes a Runnable:
def fake_retrieve(question: str) -> str:
    return "LangChain is a framework for building LLM applications."  # pretend lookup

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using ONLY the context.\n\nContext:\n{context}"),
    ("human", "{question}"),
])

# RunnableParallel runs both branches on the same input and returns a dict.
# RunnablePassthrough forwards the original question unchanged.
chain = (
    RunnableParallel(
        context=RunnableLambda(fake_retrieve),
        question=RunnablePassthrough(),
    )
    | prompt
    | model
    | StrOutputParser()
)

print(chain.invoke("What is LangChain?"))
# The structure mirrors a real RAG pipeline — see section 02.
```

### 4. The core data types, made tangible

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# Messages: the conversation currency a chat model speaks.
conversation = [
    SystemMessage("You are concise."),
    HumanMessage("What is a Document in LangChain?"),
    AIMessage("It's text plus metadata used in retrieval."),
]
for m in conversation:
    print(type(m).__name__, "→", m.content)

# Document: the unit of retrieval — text + metadata.
doc = Document(page_content="LangGraph adds stateful, cyclic orchestration.",
               metadata={"source": "handbook", "section": "00-foundations"})
print(doc.page_content, "|", doc.metadata["source"])

# PromptValue: what a prompt emits — renders to messages OR a string.
pv = ChatPromptTemplate.from_template("Hi {name}").invoke({"name": "Ada"})
print(pv.to_messages())  # for chat models
print(pv.to_string())    # for text/completion models
```

*Notice in the last block how a single `PromptValue` can render **both** as messages and as a string — that dual-rendering is exactly why one prompt template can sit in front of either a chat model or a text model in a chain.*

## 🌍 Real-World Connection

When a team productionizes a RAG service, the package architecture quietly does a lot of work. They pin `langchain-core` (stable, rarely breaks) and pull provider packages — `langchain-anthropic`, `langchain-openai`, `langchain-chroma` — that update on *their own* cadences, so a vector-store client bump never forces a model-library upgrade. The retrieval pipeline is plain LCEL, so the same `retriever | format | prompt | model | parser` chain runs behind a `langserve` endpoint *and* gets traced by `langsmith` with no rewrite, because both operate on the Runnable interface. And when the team later needs an agent that loops and pauses for approval, they reach for `langgraph` — which speaks the same Messages data type their chains already use, so the migration is additive rather than a rebuild. The layering is invisible when it works, which is the point.

## ✅ Best Practices
- **Depend on `langchain-core` abstractions** (e.g. `BaseChatModel`) in shared code, and import concrete models from their **provider packages** at the edges. This keeps your code portable.
- **Install only the packages you use.** One provider package per integration; reach into `langchain-community` for the long tail.
- **Compose with LCEL** and lean on the free `invoke`/`stream`/`batch`/async you inherit, rather than hand-writing those behaviors.
- **Use the composition primitives** (`RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`) to express non-linear shapes cleanly instead of stuffing logic into one big function.
- **Pass `config`** (tags, metadata, `run_name`) so your runs are traceable in [LangSmith](../10-observability-and-evaluation/03-tracing.md) from day one.
- **Prefer modern import paths**; if a legacy symbol is missing, look in `langchain-classic` or find the LCEL replacement.

## ❌ Anti-Patterns
- **`pip install langchain` and expecting every integration** to be there. Integrations live in provider/community packages.
- **Importing models from the wrong place** (e.g. deprecated `langchain.llms`). Use `langchain_openai` / `langchain_anthropic` etc.
- **Bypassing the Runnable interface** by manually orchestrating components when LCEL would compose them cleanly.
- **Re-implementing streaming/batching/async** that the interface already provides.
- **Treating `langchain-community` as production-blessed for everything** — quality varies; prefer first-party provider packages where they exist.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: langchain_anthropic` | Provider package not installed | `pip install langchain-anthropic` (one per provider) |
| `from langchain.chains import LLMChain` fails | Legacy symbol moved/deprecated | Use a modern LCEL chain, or install `langchain-classic` and update the import |
| `chain.invoke("string")` errors with a prompt step | Prompt expects a **dict** of variables | Pass `{"var": ...}` matching the template placeholders |
| Streaming "doesn't stream" | A non-streaming step buffers the whole output | Ensure each step supports streaming; some parsers/aggregations buffer by design |
| Version conflicts after install | Mismatched `langchain` / `langchain-core` / provider versions | Pin compatible versions; upgrade together; read release notes |
| `RunnableParallel` returns a dict you didn't expect | Branch keys define the output dict shape | Name branches to match what the next step (e.g. the prompt) consumes |

## 🛠️ Exercise / Mini-Challenge

1. **Map your imports.** For a small chain you write (`prompt | model | parser`), note which **package** each import comes from (`langchain-core` vs a provider package). Explain why the model lives in a separate package.
2. **Exercise the interface.** Take one chain and call it four ways: `invoke`, `stream`, `batch` (3 inputs), and (if you can) `ainvoke`. Confirm you wrote *no* extra code to enable streaming/batching.
3. **Trace the data types.** Print the *type* of the value flowing out of each step: feed `{"term": "..."}` to the prompt and print `type(...)` of (a) the prompt's output, (b) the model's output, (c) the parser's output. Match them to PromptValue → AIMessage → str.

> **Solution sketch for #3:** the prompt emits a `PromptValue`; the chat model emits an `AIMessage`; the `StrOutputParser` emits a `str`. Those three are the edges of the chain in the LCEL diagram above.

## 🎯 Key Takeaways
- LangChain is split into **layered packages**: a tiny, stable **`langchain-core`** that everything depends on; the **`langchain`** main package; **independently versioned provider packages** (`langchain-anthropic`, `langchain-openai`, …); the **`langchain-community`** long tail; plus **`langgraph`**, **`langsmith`**, and **`langserve`** for orchestration, observability, and serving.
- The **`Runnable`** interface is the universal contract — `invoke` / `stream` / `batch` (+ async + `config`) — implemented by every component **and** by composed chains.
- **LCEL** composes Runnables with `|`; the result is itself a Runnable, so you inherit streaming, batching, and async for free, and can build parallel/passthrough shapes.
- The **core data types** — **Messages**, **Documents**, **PromptValue** — are the currency that flows between components and make composition "just work."
- Legacy functionality moved out of core (to **`langchain-classic`**); prefer modern import paths.

## 🔗 Related Topics
- [Why LangChain Exists](./02-why-langchain-exists.md) — the motivation behind this architecture.
- [LangGraph Architecture](./05-langgraph-architecture.md) — how `langgraph` layers on these primitives (read this next).
- [Environment Setup](./06-environment-setup.md) — installing exactly these packages.
- [Chains & LCEL](../01-langchain-core/06-chains-and-lcel.md) · [Chat Models](../01-langchain-core/02-chat-models.md) · [Prompts & Templates](../01-langchain-core/03-prompts-and-prompt-templates.md) · [Output Parsers](../01-langchain-core/04-output-parsers.md) — components in depth.
- [LangSmith](../10-observability-and-evaluation/01-langsmith.md) — observing Runnables.
- [LCEL Cheatsheet](../cheatsheets/lcel-cheatsheet.md) — quick reference for composition.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"What's the difference between `langchain-core`, `langchain`, and `langchain-community`?"* → `langchain-core` holds the stable base abstractions (Runnable, data types) with no third-party deps; `langchain` holds chains/retrieval/generic helpers; `langchain-community` holds the long tail of third-party integrations. Provider packages (`langchain-anthropic`, etc.) are separate and independently versioned.
- *"What is a Runnable and what methods does it expose?"* → The universal interface every component implements: `invoke`, `stream`, `batch`, their async counterparts (`ainvoke`/`astream`/`abatch`), and an optional `RunnableConfig`.
- *"What does LCEL's `|` operator produce?"* → A new Runnable representing the composed pipeline — so it also supports invoke/stream/batch and can be composed further.
- *"Name the core data types."* → Messages (System/Human/AI/Tool), Document (page_content + metadata), and PromptValue (renders to messages or a string).
- *"Why are provider integrations in separate packages?"* → To keep the core lean and stable and let volatile integration code version independently, so a provider SDK update doesn't force a core upgrade.

**Further reading:** the [LangChain architecture & packages docs](https://python.langchain.com/docs/concepts/architecture/) and the [conceptual guide on Runnables/LCEL](https://python.langchain.com/docs/concepts/runnables/).
