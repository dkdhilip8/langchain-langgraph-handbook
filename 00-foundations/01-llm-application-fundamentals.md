# LLM Application Fundamentals

> **Level:** 🟢 Beginner
> **Section:** 00-foundations · **Prerequisites:** comfortable reading/writing Python; no prior LLM experience needed
> **You'll be able to:** explain what an LLM really is from an application developer's perspective, and articulate why a single API call is not a system.

## 📌 What You'll Learn
- What a large language model *actually is* under the hood — a stateless, probabilistic next-token predictor.
- **Tokens, tokenization, and the context window** — the units and the budget your whole app lives inside.
- **Temperature & sampling** — why the same prompt can give different answers, and how to control that.
- Why LLMs being **stateless** changes everything about how you build apps.
- The **anatomy of an LLM application**: prompt → model → parse → act → observe.
- The five core challenges every real LLM system must engineer around: **nondeterminism, latency, cost, hallucination, context limits.**

---

## 🧠 Intuition First (Why This Exists)

Imagine the world's most well-read autocomplete. You give it some text, and it predicts what text should come next — one tiny chunk at a time — based on patterns it absorbed from a staggering amount of writing. That's it. That is the entire job of a large language model: **given a sequence of tokens, predict the next token.** Repeat until it decides to stop.

Everything that feels magical — answering questions, writing code, summarizing documents, "reasoning" — is an *emergent consequence* of doing that one thing extremely well at enormous scale. There is no database of facts it looks up, no little person inside reasoning about your request. There is a function:

> `next_token = model(all_the_text_so_far)`

Hold onto that mental model. It is the single most clarifying idea in this entire handbook, because almost every challenge you'll face — hallucination, statelessness, context limits, cost — falls directly out of *"it's a next-token predictor with a fixed input budget."*

**What life was like before frameworks.** When the first chat APIs appeared, building an "app" meant: write a string, POST it to an HTTP endpoint, get a string back, print it. That works for a demo. It falls apart the moment you need the model to remember the previous turn, consult your company's documents, call a real API, return structured data your code can use, or do any of this reliably across thousands of users. The gap between "I called the API once" and "I shipped a product" is exactly what the rest of this handbook is about. This lesson builds the foundation under that gap.

> 🧠 **Analogy:** An LLM is like a brilliant improv actor with no memory between scenes. Every time the curtain rises (every API call), they walk on stage knowing *nothing* about what happened before — unless you, the director, hand them a script summarizing it. They're fast, creative, occasionally make things up with total confidence, and forget everything the instant the scene ends. Your job as an application developer is to be a very good director: feed the right context, set the right constraints, and catch the mistakes.

---

## 🏗️ Mental Model

An LLM application is not "the model." The model is one component — a powerful, unreliable, stateless oracle — wrapped in a system that compensates for its weaknesses and amplifies its strengths.

```mermaid
flowchart LR
    U["User input"] --> P["Prompt<br/>(instructions + context + input)"]
    P --> M["LLM<br/>(stateless next-token predictor)"]
    M --> R["Raw text output"]
    R --> PA["Parse / validate<br/>(into something code can use)"]
    PA --> AC["Act<br/>(call tools, query data, render UI)"]
    AC --> O["Observe & loop<br/>(evaluate, log, retry, continue)"]
    O -.->|"feed results back"| P

    classDef model fill:#f8d7da,stroke:#c62828,color:#000
    classDef glue fill:#d4f4dd,stroke:#2e7d32,color:#000
    class M model
    class P,PA,AC,O glue
```

*Notice: the red box (the model) is the *only* part that "thinks" — everything green is engineering **you** own. The whole craft of building LLM apps is designing the green boxes well. Frameworks like LangChain give you batteries-included green boxes; LangGraph lets you control the dotted feedback loop.*

The model gives you raw *text*. Your application needs *behavior*: a decision, a structured record, an action taken in the world, a verified answer. The distance between "text" and "behavior" is the work.

---

## ⚙️ How It Works

### Tokens & tokenization

LLMs don't see characters or words. They see **tokens** — sub-word chunks produced by a tokenizer. Roughly, in English, **1 token ≈ 4 characters ≈ 0.75 words.** Common words are often a single token; rare words, code, and other languages fragment into many tokens.

```mermaid
flowchart LR
    T["'LangGraph is unstoppable'"] --> TK["Tokenizer"]
    TK --> A["['Lang']"]
    TK --> B["['Graph']"]
    TK --> C["[' is']"]
    TK --> D["[' unst']"]
    TK --> E["['oppable']"]
    A & B & C & D & E --> IDS["token IDs<br/>[19798, 17171, 374, 51217, 78224]"]
    IDS --> M["Model operates on IDs"]

    classDef tok fill:#fff3cd,stroke:#f57f17,color:#000
    class TK tok
```

*Notice: "LangGraph" — one "word" to you — became **two** tokens, and "unstoppable" became two more. The model never sees your text; it sees integer IDs. This is why token counts surprise people: code, JSON, URLs, and emoji are token-hungry.*

**Why tokens matter to you as a developer — three reasons:**

1. **Cost is per token.** You pay for input tokens *and* output tokens (output is usually 3–5× more expensive). A bloated prompt costs real money at scale.
2. **The context window is measured in tokens.** It's your total budget (see below).
3. **Latency scales with tokens.** More input to read and more output to generate = slower responses.

> 💻 **Count tokens, don't guess.** Use your provider's tokenizer. For Anthropic models, the API exposes a token-counting endpoint; for OpenAI, the `tiktoken` library matches their tokenizer. Never estimate token counts for one provider using another provider's tokenizer — they differ, sometimes by 15–20%.

### The context window

The **context window** is the maximum number of tokens the model can consider in a single call — *input plus output combined.* Think of it as the model's entire working memory for one request. Modern models range from ~8K tokens to **1M+ tokens**, but bigger is not automatically better: more context costs more, can be slower, and models can still "lose" information buried in the middle of a very long context (the "lost in the middle" effect).

```mermaid
flowchart TB
    subgraph CW["Context Window (e.g. 200,000 tokens — a hard ceiling)"]
        direction LR
        S["System prompt<br/>~500 tok"]
        H["Conversation history<br/>~4,000 tok"]
        RAG["Retrieved documents<br/>~8,000 tok"]
        Q["Current user question<br/>~200 tok"]
        OUT["...space reserved<br/>for the answer~"]
    end

    CW --> NOTE["Everything must fit.<br/>Overflow = truncation or an API error."]

    classDef warn fill:#f8d7da,stroke:#c62828,color:#000
    class NOTE warn
```

*Notice: the answer the model generates **competes for the same budget** as your prompt. If you stuff 195K tokens of documents into a 200K window, you've left almost no room for a response. Managing this budget is a first-class engineering concern — it's why [text splitters](../02-rag/04-text-splitters.md), [retrieval](../02-rag/05-retrievers.md), and [memory management](../04-memory-and-context/02-short-term-memory.md) exist.*

### Temperature & sampling — why answers vary

At each step the model produces a *probability distribution* over all possible next tokens. **Sampling** is how one token is chosen from that distribution, and **temperature** controls how adventurous that choice is.

```mermaid
flowchart TB
    M["Model emits a probability<br/>distribution over next tokens"] --> T0
    M --> T1

    subgraph T0["temperature = 0 (greedy / near-deterministic)"]
        G["Almost always picks the<br/>highest-probability token<br/>→ consistent, focused, repeatable"]
    end
    subgraph T1["temperature = 0.9 (creative)"]
        C["Samples more from the tail<br/>→ varied, surprising,<br/>sometimes off-track"]
    end

    classDef low fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef high fill:#fff3cd,stroke:#f57f17,color:#000
    class T0 low
    class T1 high
```

*Notice: temperature 0 is **not** a guarantee of identical output (floating-point and infrastructure details still introduce tiny variation), but it's as close to deterministic as you get. Use low temperature for extraction, classification, routing, and tool-calling; raise it for brainstorming and creative writing.*

| Knob | What it does | Typical use |
|---|---|---|
| `temperature` | Flattens (high) or sharpens (low) the distribution | `0` for structured/deterministic tasks; `0.7–1.0` for creative |
| `top_p` (nucleus) | Sample only from the smallest set of tokens whose probabilities sum to *p* | An alternative to temperature; tune **one**, not both |
| `max_tokens` | Hard cap on output length | Prevent runaway/expensive generations |
| `stop` sequences | Strings that force generation to halt | End an answer at a delimiter |

> 🐛 Some newer model families restrict or remove sampling parameters (for example, certain models only support an "adaptive" reasoning mode and reject `temperature`/`top_p`). Always check what *your* chosen model supports — the abstractions in [LangChain Core](../01-langchain-core/02-chat-models.md) help, but the model is the source of truth.

### The stateless truth (the big one)

**LLM APIs are stateless.** The model remembers *nothing* between calls. When a chatbot "remembers" your name from three messages ago, it is **not** because the model stored it. It's because your application **re-sent the entire conversation** on every single request.

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant App as Your Application
    participant LLM as LLM API (stateless)

    U->>App: "My name is Ada."
    App->>LLM: [system, "My name is Ada."]
    LLM-->>App: "Nice to meet you, Ada!"
    Note over App: App stores the turn in its own memory

    U->>App: "What's my name?"
    App->>LLM: [system, "My name is Ada.",<br/>"Nice to meet you, Ada!",<br/>"What's my name?"]
    Note over LLM: Sees the WHOLE history again —<br/>it never "kept" anything
    LLM-->>App: "Your name is Ada."
```

*Notice step 5: the application resends **the full prior conversation**. The model has no memory; the application provides the illusion of memory by managing and replaying state. This single fact is the seed of an entire discipline — [memory & context engineering](../04-memory-and-context/) — and a core reason [LangGraph](./03-why-langgraph-exists.md) exists (it makes managing that state durable and explicit).*

Two consequences fall straight out of statelessness:

1. **Conversations get expensive and eventually overflow.** Every turn re-sends a growing history; tokens (and cost) grow with the conversation. Eventually you hit the context window and must summarize, trim, or retrieve.
2. **You — not the model — own all persistence.** Sessions, threads, long-term user facts, agent scratchpads: your system holds them and decides what to replay.

### Why raw single API calls don't scale into real applications

A single call can do a single thing. Real products need **composition**. Here's what a single `model.invoke("...")` *cannot* do on its own — and the discipline each gap creates:

```mermaid
flowchart TD
    SINGLE["A single API call<br/>(text in → text out)"] --> GAPS{"Real apps also need..."}

    GAPS --> CHAIN["Multi-step pipelines<br/>(do X, then Y, then Z)"]
    GAPS --> RETR["External knowledge<br/>(answer from MY documents)"]
    GAPS --> TOOLS["Actions in the world<br/>(call an API, run code, query a DB)"]
    GAPS --> PARSE["Structured output<br/>(give me JSON my code can use)"]
    GAPS --> MEM["Memory across turns<br/>(remember the conversation)"]
    GAPS --> CTRL["Control flow & retries<br/>(loop, branch, recover from errors)"]

    CHAIN --> L1["→ Chains / LCEL"]
    RETR --> L2["→ RAG"]
    TOOLS --> L3["→ Tools & Agents"]
    PARSE --> L4["→ Output parsers / structured output"]
    MEM --> L5["→ Memory systems"]
    CTRL --> L6["→ LangGraph"]

    classDef gap fill:#fff3cd,stroke:#f57f17,color:#000
    classDef sol fill:#d4f4dd,stroke:#2e7d32,color:#000
    class CHAIN,RETR,TOOLS,PARSE,MEM,CTRL gap
    class L1,L2,L3,L4,L5,L6 sol
```

*Notice: every yellow gap maps to a green capability that LangChain/LangGraph provide. This diagram is essentially the table of contents of this whole handbook — and the reason the frameworks exist.*

---

## 💻 Code Examples

Let's make statelessness and the prompt→parse→act loop concrete. These use modern LangChain so the ideas connect to later lessons, but the *concepts* are framework-independent.

> 💡 Examples favor Anthropic Claude and OpenAI. Swap the import/model for whatever exists in *your* account. Set up your environment first — see [Environment Setup](./06-environment-setup.md).

### 1. Minimal: a single, stateless call

```python
# The simplest possible "app": text in, text out. Nothing more.
from dotenv import load_dotenv
load_dotenv()  # loads ANTHROPIC_API_KEY etc. from a .env file — never hard-code keys

from langchain_anthropic import ChatAnthropic

# temperature=0 → focused, repeatable answers (good default for most app logic)
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

response = model.invoke("In one sentence, what is a token in an LLM?")
print(response.content)
# → "A token is a sub-word chunk of text that a language model reads and
#    generates as its basic unit of input and output."
```

### 2. Proving statelessness — the model forgets

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# Call 1: tell it our name
model.invoke([HumanMessage("My name is Ada.")])

# Call 2: a BRAND-NEW call with no history — the model never stored "Ada"
forgot = model.invoke([HumanMessage("What is my name?")])
print(forgot.content)
# → "I don't have that information — you haven't told me your name."

# The fix: WE replay the history. Memory is the application's job.
remembered = model.invoke([
    HumanMessage("My name is Ada."),
    AIMessage("Nice to meet you, Ada!"),
    HumanMessage("What is my name?"),
])
print(remembered.content)
# → "Your name is Ada."
```

> 🎯 This is the whole lesson in 15 lines: the model is stateless, and *you* create the appearance of memory by managing and replaying the message list. Later, [conversation memory](../04-memory-and-context/04-conversation-memory.md) and [LangGraph checkpointers](./05-langgraph-architecture.md) automate exactly this.

### 3. Realistic: the full anatomy — prompt → model → parse → (act)

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# --- Define the STRUCTURE we want back (so our code can USE the output) ---
class Sentiment(BaseModel):
    """Structured result of a sentiment analysis."""
    label: str = Field(description="One of: positive, negative, neutral")
    confidence: float = Field(description="0.0 to 1.0")
    reason: str = Field(description="A short justification")

# --- PROMPT: instructions + the variable input ---
prompt = ChatPromptTemplate.from_messages([
    ("system", "You classify the sentiment of customer feedback. Be precise."),
    ("human", "Classify this feedback:\n\n{feedback}"),
])

# --- MODEL, asked to return our structured type instead of free text ---
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
structured_model = model.with_structured_output(Sentiment)

# --- COMPOSE the steps into one pipeline (this is LCEL — see lesson 04) ---
chain = prompt | structured_model

# --- RUN it. The output is a validated Python object, not a string. ---
result = chain.invoke({"feedback": "The app is fast but crashes on login."})
print(result.label)       # → "negative"  (or "neutral", model-dependent)
print(result.confidence)  # → 0.78
print(result.reason)      # → "Praises speed but reports a critical crash."

# --- ACT: now your code can branch on a real value ---
if result.label == "negative" and result.confidence > 0.7:
    print("→ Route to a human support agent.")  # a real ACTION your app takes
```

*This is the green boxes from the mental model, in code: a **prompt** carries instructions + input; the **model** generates; `with_structured_output` **parses** raw text into a validated object; and your `if` statement **acts**. That progression is the spine of nearly every LLM feature you'll build.*

### 4. Production-flavored: stream, and observe cost/latency

```python
import time
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# Streaming: show tokens as they arrive instead of waiting for the whole answer.
# This is the single biggest perceived-latency win in user-facing apps.
start = time.perf_counter()
first_token_at = None
chunks = []

for chunk in model.stream("Explain context windows to a new engineer."):
    if first_token_at is None:
        first_token_at = time.perf_counter()  # time-to-first-token (TTFT)
    chunks.append(chunk.content)
    print(chunk.content, end="", flush=True)

full = "".join(chunks)
print(f"\n\n[TTFT: {first_token_at - start:.2f}s | total: {time.perf_counter() - start:.2f}s]")
# Observability — tracing TTFT, total latency, and token usage — is a first-class
# production concern. See section 10 (Observability & Evaluation).
```

> 🧠 Streaming doesn't make the model faster — it makes the app *feel* faster by showing progress. That distinction (real vs. perceived latency) matters a lot for product quality.

---

## 🌍 Real-World Connection

A customer-support copilot built on these fundamentals looks like this in production: the **prompt** is assembled from a fixed system instruction + the user's last few turns (replayed because the model is stateless) + a few help-center articles fetched by [retrieval](../02-rag/06-rag-fundamentals.md). The **model** drafts a reply at a low temperature for consistency. The output is **parsed** to detect whether the model wants to escalate or call a refund **tool**. The system **acts** (drafts the reply, optionally triggers the refund API behind a human approval), and **observes** everything — latency, token cost, and whether a human edited the draft — to evaluate and improve. Notice that the LLM is maybe 10% of that system; the other 90% is the engineering this lesson described. That's why frameworks exist.

---

## ✅ Best Practices
- **Default to low temperature** (0 or near it) for any task where your code depends on the output. Save high temperature for genuinely creative work.
- **Budget your context window explicitly.** Know roughly how many tokens your system prompt, history, and retrieved context consume, and leave room for the answer.
- **Ask for structured output** when downstream code consumes the result — don't parse free-form prose with regex. (See [structured outputs](../01-langchain-core/05-structured-outputs.md).)
- **Stream user-facing responses** to cut perceived latency.
- **Measure tokens with the right tokenizer** for your provider; treat token cost as a real budget line.
- **Treat the model as fallible.** Build validation, retries, and human review into the system, not as afterthoughts.

## ❌ Anti-Patterns
- **Assuming the model remembers.** It doesn't. If you didn't send it, it doesn't know it.
- **Stuffing everything into the prompt** "just in case." It bloats cost, slows responses, and can *reduce* accuracy by burying the signal.
- **Trusting confident text as fact.** Fluency is not accuracy — see hallucination below.
- **Parsing free-text output with brittle string matching** when structured output is available.
- **Ignoring cost until the bill arrives.** Token cost compounds fast at scale.
- **Tuning `temperature` and `top_p` simultaneously.** Pick one lever.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "It forgot what I said last message." | LLM is stateless; you didn't replay history | Re-send prior turns each call; use [conversation memory](../04-memory-and-context/04-conversation-memory.md) |
| Same prompt, different answers each run | `temperature > 0` (sampling) | Set `temperature=0` for repeatable tasks |
| `context length exceeded` / truncated output | Prompt + history + retrieval overflow the window | Trim/summarize history, retrieve less, or use a bigger-context model |
| Output looks right but `json.loads()` fails | Asking for JSON in free text instead of structured output | Use `with_structured_output(...)` / a parser |
| Confidently wrong facts | Hallucination — the model predicts plausible text | Ground answers with [retrieval](../02-rag/06-rag-fundamentals.md); cite sources; verify |
| Surprisingly high bill | Bloated prompts; output tokens (3–5× pricier) underestimated | Audit token usage; cache; trim context; choose a cheaper model where adequate |
| Responses feel slow | Long input/output; no streaming | Stream output; reduce tokens; pick a faster model for the task |

---

## 🛠️ Exercise / Mini-Challenge

1. **Feel statelessness.** Write two scripts. Script A makes two *separate* `model.invoke([...])` calls — tell it a fact, then ask for it back. Watch it fail. Script B passes the history list. Watch it succeed. Explain in one sentence why.
2. **Watch temperature.** Run the same imaginative prompt (e.g. *"Invent a name for a coffee shop"*) five times at `temperature=0`, then five times at `temperature=1.0`. Count the distinct answers in each batch.
3. **Budget the window.** Take a 3-page text document. Estimate its token count (≈ characters ÷ 4). If your model's window is 8K tokens, how many such documents could you fit *and still leave 1K tokens for an answer*? What would you do if you had 100 documents? (Hint: that question is exactly why [RAG](../02-rag/06-rag-fundamentals.md) exists.)

> **Solution sketch for #1:** Separate calls share no state, so the model has no access to the earlier fact — it can only condition on the tokens in *this* request. Passing the history list puts the fact back into the input, so the model can attend to it.

---

## 🎯 Key Takeaways
- An LLM is a **stateless, probabilistic next-token predictor** over **tokens**, constrained by a fixed **context window**. Almost every challenge derives from that one sentence.
- **You own memory, persistence, and control** — the model owns only "predict the next token." Conversations *feel* continuous only because the app replays state.
- **Temperature/sampling** control variability; use low temperature when code depends on the output.
- A real LLM app is **prompt → model → parse → act → observe**, looped — the model is a small (if crucial) piece of a larger engineered system.
- The five forces to engineer around: **nondeterminism, latency, cost, hallucination, context limits.**
- A single API call is a feature demo; **composition** (chaining, retrieval, tools, parsing, memory, control flow) is what makes a product — and that's exactly what the next lessons enable.

---

## 🔗 Related Topics
- [Why LangChain Exists](./02-why-langchain-exists.md) — the framework that gives you the "green boxes."
- [Why LangGraph Exists](./03-why-langgraph-exists.md) — controlling the feedback loop, durably.
- [Environment Setup](./06-environment-setup.md) — get a working environment to run these snippets.
- [Chat Models](../01-langchain-core/02-chat-models.md) and [Structured Outputs](../01-langchain-core/05-structured-outputs.md) — the model and parsing pieces, in depth.
- [RAG Fundamentals](../02-rag/06-rag-fundamentals.md) — the "answer from my documents" gap.
- [Short-Term Memory](../04-memory-and-context/02-short-term-memory.md) and [Context Engineering](../04-memory-and-context/06-context-engineering.md) — managing the window and statelessness.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"Are LLMs stateful?"* → No. The API is stateless; the application replays conversation history to simulate memory.
- *"What is a token, and why does it matter?"* → A sub-word unit; it's the basis for cost, the context-window limit, and latency.
- *"What does temperature do?"* → Controls sampling randomness — low = focused/repeatable, high = creative/varied. Don't tune it together with `top_p`.
- *"Name the main challenges of building LLM apps."* → Nondeterminism, latency, cost, hallucination, context limits (and statelessness driving memory management).
- *"Why isn't a single API call enough for a product?"* → Real apps need chaining, retrieval, tools, structured output, memory, and control flow/retries — composition the model can't do alone.
- *"How do you reduce hallucination?"* → Ground the model with retrieved, cited context; ask for structured output; verify with evals and (where needed) human review.

**Further reading:** the official [LangChain docs](https://python.langchain.com/) conceptual guides on chat models and tokens, and your model provider's docs on context windows and pricing (the source of truth for *your* model's limits and supported parameters).
