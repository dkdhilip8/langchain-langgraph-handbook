# Prompts & Prompt Templates

> **Level:** 🟢 Beginner
> **Section:** 01-langchain-core · **Prerequisites:** [01 · Models & Providers](./01-models-and-providers.md), [02 · Chat Models](./02-chat-models.md)
> **You'll be able to:** turn dynamic inputs into reliable, reusable prompts; inject conversation history; pre-fill values; provide few-shot examples; and compose prompts from parts.

## 📌 What You'll Learn
- `PromptTemplate` (string) vs `ChatPromptTemplate` (messages) and when to use each.
- **`MessagesPlaceholder`** for injecting history and agent scratchpads.
- **Partial variables** — pre-filling some inputs ahead of time.
- **Few-shot** prompting with `FewShotChatMessagePromptTemplate`.
- **Composing** prompts (pipelining, concatenation) and pulling from the **prompt hub**.
- Concrete **prompt-design** best practices that actually move quality.

---

## 🧠 Intuition First (Why This Exists)

The fastest way to make an LLM app brittle is to build prompts with f-strings scattered across your code:

```python
prompt = f"You are a {tone} assistant. Summarize: {text}"   # ❌ fragile, unstructured, hard to reuse
```

That works for a demo and rots in production. The variables aren't validated, the structure isn't reusable, you can't separate *system* instructions from *user* data (hello, prompt injection), and every place that builds a prompt drifts out of sync. Worse, an f-string produces a flat **string**, but modern [chat models](./02-chat-models.md) want a list of **role-tagged messages**.

A **prompt template** is a *typed, reusable recipe* for building the model's input. You declare the variables once; the template produces a correctly structured **`PromptValue`** (which can become either a string or a message list). It validates that you supplied the variables. It cleanly separates the system instruction from the user input. And because a template is a **Runnable**, it pipes straight into a model: `prompt | model`.

> 🧠 **Mental model:** A prompt template is to a prompt what a function signature is to a function call. `template.invoke({"text": ...})` is calling that function with named arguments and getting back a fully-formed, validated prompt. Your application logic deals in *variables*; the template owns the *wording and structure*.

---

## 🏗️ Mental Model

```mermaid
flowchart LR
    VARS["Input variables<br/>{tone, text}"] --> T["Prompt Template<br/>(the recipe)"]
    T --> PV["PromptValue"]
    PV -->|".to_messages()"| MSGS["[SystemMessage, HumanMessage, ...]"]
    PV -->|".to_string()"| STR["plain string"]
    MSGS --> M["Chat Model"]
    STR --> M2["Text LLM (legacy)"]

    classDef in fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef tmpl fill:#fff3cd,stroke:#f57f17,color:#000
    classDef pv fill:#f3e5f5,stroke:#6a1b9a,color:#000
    classDef model fill:#d4f4dd,stroke:#2e7d32,color:#000
    class VARS in
    class T tmpl
    class PV,MSGS,STR pv
    class M,M2 model
```

*Notice the intermediate **`PromptValue`**: a provider-neutral container that can render as messages (for chat models) or a string (for legacy LLMs). The template doesn't care which model you ultimately use — that's the [provider abstraction](./01-models-and-providers.md) reaching all the way back to prompt construction.*

### Two template families

| | `PromptTemplate` | `ChatPromptTemplate` |
|---|---|---|
| Produces | a single **string** | a list of **messages** (with roles) |
| Use with | legacy text `LLM` | **chat models (your default)** |
| Placeholders | `{var}` in one string | `{var}` inside each message + `MessagesPlaceholder` |
| Roles? | No | Yes (system/human/ai/tool) |

Because you're using chat models throughout this handbook, **`ChatPromptTemplate` is your workhorse.** `PromptTemplate` still appears (sub-prompts, string fragments, legacy code), so we cover both.

---

## ⚙️ How It Works

### `PromptTemplate` — string templates

```python
from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template(
    "Write a {length} product description for: {product}"
)

# .invoke returns a PromptValue; .to_string() renders it
pv = template.invoke({"length": "one-sentence", "product": "noise-cancelling headphones"})
print(pv.to_string())
# -> "Write a one-sentence product description for: noise-cancelling headphones"

print(template.input_variables)   # ['length', 'product']  — declared & validated
```

If you forget a variable, you get a clear error instead of a silently malformed prompt — that validation is half the value.

### `ChatPromptTemplate` — message templates (the default)

Define the conversation structure once, with roles, and fill the variables per call:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {tone} assistant specializing in {domain}."),
    ("human", "{question}"),
])

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# The template is a Runnable — pipe it straight into the model (LCEL).
chain = prompt | model

answer = chain.invoke({
    "tone": "concise",
    "domain": "astronomy",
    "question": "Why is the sky blue?",
})
print(answer.content)
```

To *see* what the template produced (great for debugging), invoke the template alone:

```python
prompt.invoke({"tone": "concise", "domain": "astronomy", "question": "Why is the sky blue?"}).to_messages()
# [SystemMessage('You are a concise assistant specializing in astronomy.'),
#  HumanMessage('Why is the sky blue?')]
```

> ✅ **Roles matter for safety.** Put instructions in the `system` message and untrusted user text in the `human` message. Don't interpolate user input into the system message — that's a prompt-injection vector. See [Security Best Practices](../11-production/05-security-best-practices.md).

### `MessagesPlaceholder` — inject a list of messages

A `("human", "{question}")` slot holds *one* message. But you often need to drop in a *variable-length list* — conversation history, or an agent's tool-call scratchpad. That's `MessagesPlaceholder`:

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),   # <-- a whole list goes here
    ("human", "{question}"),
])

history = [
    HumanMessage(content="My name is Ada."),
    AIMessage(content="Nice to meet you, Ada!"),
]

msgs = prompt.invoke({"history": history, "question": "What's my name?"}).to_messages()
# [System, Human('My name is Ada.'), AI('Nice to meet you, Ada!'), Human("What's my name?")]
```

```mermaid
flowchart TD
    SYS["system: instructions"] --> PH["MessagesPlaceholder('history')"]
    PH --> EXP["expands to →<br/>Human, AI, Human, AI, ..."]
    EXP --> Q["human: {question}"]
    classDef fixed fill:#f3e5f5,stroke:#6a1b9a,color:#000
    classDef dyn fill:#e3f2fd,stroke:#1565c0,color:#000
    class SYS,Q fixed
    class PH,EXP dyn
```

*Notice: the placeholder expands to however many messages you pass — zero, two, or two hundred. This is exactly how chat memory and agents thread prior turns / scratchpads back into the prompt. Pair it with [`trim_messages`](./02-chat-models.md) to keep the expanded list under budget.*

### Partial variables — pre-fill some inputs now, the rest later

Sometimes a variable is known when you *build* the template (e.g. today's date, a fixed format instruction) and you don't want callers to supply it every time. `.partial()` binds it ahead of time:

```python
from datetime import date
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Today is {today}. You are a scheduling assistant."),
    ("human", "{request}"),
])

# Bind `today` once; callers now only supply `request`.
prompt = prompt.partial(today=str(date.today()))

prompt.invoke({"request": "What day is it?"})   # no need to pass `today`
```

A partial can also be a **callable** that's evaluated each render — perfect for "current time" so it's always fresh:

```python
prompt = prompt.partial(today=lambda: str(date.today()))
```

> ✅ Partials shine for **format instructions** from [output parsers](./04-output-parsers.md): `prompt.partial(format_instructions=parser.get_format_instructions())` injects the parser's required format once.

### Few-shot prompting — teach by example

When instructions alone don't pin down the behavior, **show** the model examples. `FewShotChatMessagePromptTemplate` formats a list of examples into message pairs and slots them in:

```python
from langchain_core.prompts import (
    ChatPromptTemplate, FewShotChatMessagePromptTemplate,
)

# 1. How a SINGLE example is rendered (as a human/ai exchange):
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# 2. The examples themselves
examples = [
    {"input": "2 🦜 3", "output": "5"},
    {"input": "10 🦜 4", "output": "14"},
    {"input": "1 🦜 1", "output": "2"},
]

# 3. Build the few-shot block
few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 4. Assemble the final prompt: system + examples + the real input
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "🦜 is a custom operator. Infer the rule from the examples."),
    few_shot,                       # expands into the 3 example exchanges
    ("human", "{input}"),
])

# The model infers 🦜 == addition from the examples:
# (final_prompt | model).invoke({"input": "8 🦜 9"})  -> "17"
```

```mermaid
flowchart LR
    EX["examples: list of dicts"] --> FS["FewShotChatMessagePromptTemplate"]
    FS --> BLK["renders →<br/>Human/AI, Human/AI, Human/AI"]
    SYS["system: the task"] --> FINAL["Final ChatPromptTemplate"]
    BLK --> FINAL
    REAL["human: the real {input}"] --> FINAL
    FINAL --> M["Model"]
    classDef ex fill:#fff3cd,stroke:#f57f17,color:#000
    classDef final fill:#d4f4dd,stroke:#2e7d32,color:#000
    class EX,FS,BLK ex
    class FINAL final
```

*Notice: examples enter the prompt as **prior turns**, demonstrating the input→output mapping. For large example pools you don't want to send them all — use an `example_selector` (e.g. semantic similarity via [embeddings](../02-rag/01-embeddings.md)) to pick the few most relevant per query.*

### Composing & pipelining prompts

Templates are composable. You can concatenate string prompts with `+`, or build a `ChatPromptTemplate` from reusable sub-pieces — useful when a base persona is shared across many prompts:

```python
from langchain_core.prompts import ChatPromptTemplate

base = ChatPromptTemplate.from_messages([("system", "You are precise and cite sources.")])
task = ChatPromptTemplate.from_messages([("human", "Summarize: {text}")])

combined = base + task          # message templates concatenate
combined.invoke({"text": "..."})
```

### The prompt hub — share & version prompts

LangChain Hub hosts versioned, named prompts you can pull at runtime, so prompts live as artifacts rather than buried in code (and can be updated without a redeploy):

```python
from langchain import hub

# Pull a community/your-org prompt by handle (network call; needs langchainhub + key)
prompt = hub.pull("rlm/rag-prompt")     # a popular RAG prompt template
# prompt is a normal ChatPromptTemplate — pipe it like any other
# chain = prompt | model | StrOutputParser()
```

> ✅ The hub is great for **standardizing** prompts across a team and for grabbing battle-tested starting points (RAG, ReAct). Pin versions in production so a remote change can't silently alter behavior. You can also `hub.push(...)` your own.

---

## 🧪 Prompt-Design Best Practices (the part that actually moves quality)

Templates structure prompts; **wording** determines quality. Concrete, high-leverage tactics:

1. **Assign a role and a goal.** "You are a senior tax accountant. Produce a compliant summary." beats a vague request — it conditions tone, depth, and vocabulary.
2. **State the output format explicitly.** "Reply with a JSON object: `{"answer": str, "confidence": 0-1}`." If you need a strict schema, prefer [structured outputs](./05-structured-outputs.md) over hoping.
3. **Put instructions first, data last** (or clearly delimited). Wrap user/document text in delimiters (```` ``` ````, XML tags) so the model can tell instructions from content — also a prompt-injection defense.
4. **Give examples (few-shot)** when the task is format-sensitive or subtly defined. Two or three good examples often beat a paragraph of rules.
5. **Decompose hard tasks.** "First list the steps, then execute them" (chain-of-thought) or split into multiple chained calls — see [Multi-Step Reasoning](../05-reasoning-patterns/01-multi-step-reasoning.md).
6. **Tell it what to do when unsure.** "If the context doesn't contain the answer, say 'I don't know.'" curbs hallucination — essential in [RAG](../02-rag/06-rag-fundamentals.md).
7. **Be specific about constraints.** Length ("≤ 3 sentences"), audience ("for a 10-year-old"), and exclusions ("don't mention pricing").
8. **Iterate empirically.** Treat prompts as code: version them, A/B them, and measure with [evaluation](../10-observability-and-evaluation/04-evaluation-frameworks.md). Vibes don't scale.

> 🐛 More words ≠ better. Bloated prompts add cost/latency and can *bury* the actual instruction. Be precise, then stop.

---

## 🌍 Real-World Connection

A documentation-assistant team keeps a single `ChatPromptTemplate` with a `system` persona ("answer only from the provided context; cite section titles; say 'not in the docs' otherwise"), a `MessagesPlaceholder("history")` for multi-turn chat, a partial that injects the retriever's [output parser](./04-output-parsers.md) format instructions, and a `{context}`/`{question}` pair filled by the [RAG](../02-rag/06-rag-fundamentals.md) chain. The prompt is pulled from their org's hub namespace and version-pinned, so the prompt team iterates on wording (measured via LangSmith evals) without the app team redeploying. One template, reused across every endpoint — exactly the maintainability the abstraction promises.

---

## ✅ Best Practices
- **Use `ChatPromptTemplate`** for chat models; reserve `PromptTemplate` for string fragments/legacy.
- **Separate roles:** instructions in `system`, untrusted input in `human`. Never interpolate user text into system instructions.
- **Use `MessagesPlaceholder`** for history and agent scratchpads; trim the expanded list to budget.
- **Pre-fill stable inputs with `.partial()`** (dates, format instructions) so callers pass less.
- **Reach for few-shot** when format/behavior is subtle; use an `example_selector` for large pools.
- **State the desired output format**; escalate to [structured outputs](./05-structured-outputs.md) when you need guarantees.
- **Version prompts** (hub or your repo) and evaluate changes empirically.

## ❌ Anti-Patterns
- ❌ Building prompts with scattered f-strings — unvalidated, unreusable, role-blind.
- ❌ Interpolating raw user input into the `system` message (injection risk).
- ❌ Using a single `("human", "{messages}")` slot when you actually need a `MessagesPlaceholder` list.
- ❌ Dumping every few-shot example into the prompt regardless of relevance or token cost.
- ❌ Hardcoding format instructions instead of `parser.get_format_instructions()` via a partial.
- ❌ Treating prompt wording as fixed — never measuring or versioning it.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `KeyError` / "missing variable" | Template expects a var you didn't pass | Check `prompt.input_variables`; pass all, or `.partial()` the known ones |
| Literal `{` / `}` breaks rendering | Curly braces treated as variables | Escape as `{{` and `}}` in the template text |
| History not appearing in the prompt | Used a plain `{var}` slot, not `MessagesPlaceholder` | Use `MessagesPlaceholder(variable_name="history")` and pass a message list |
| User input overriding instructions | Instructions placed after/inside user data | Put instructions first in `system`; delimit user content |
| Few-shot ignored or too costly | Too many/irrelevant examples; bad rendering | Use 2–5 relevant examples; add an `example_selector` |
| Prompt changed unexpectedly in prod | Pulling an unpinned hub prompt | Pin the version/commit when pulling from the hub |
| Output format inconsistent | Relying on prose instructions alone | Use [structured outputs](./05-structured-outputs.md) or an [output parser](./04-output-parsers.md) |

---

## 🛠️ Exercise / Mini-Challenge

1. **Chat template + inspect.** Build a `ChatPromptTemplate` with a `system` persona and a `human` `{question}`. Invoke the *template alone* and print `.to_messages()` to see the structure before sending it to a model.
2. **Add memory.** Insert a `MessagesPlaceholder("history")`. Pass a two-message history and a new question; confirm the model uses earlier context (e.g. recalls a name).
3. **Partial a date.** Add `Today is {today}.` to the system message and bind it with `.partial(today=lambda: str(date.today()))`. Verify callers no longer pass `today`.
4. **Few-shot a format.** Use `FewShotChatMessagePromptTemplate` to teach the model to output ALL-CAPS one-word sentiment (`POSITIVE`/`NEGATIVE`/`NEUTRAL`) from three examples, then classify a new sentence.

*Hint:* for (4), keep the system message tiny ("Classify sentiment as one of POSITIVE/NEGATIVE/NEUTRAL") and let the examples carry the format.

## 🎯 Key Takeaways
- Prompt templates are **typed, reusable recipes** that produce a `PromptValue` (→ messages or string) and validate inputs.
- **`ChatPromptTemplate`** is the default for chat models; it preserves roles, which matters for quality *and* safety.
- **`MessagesPlaceholder`** injects variable-length message lists (history, scratchpads); **`.partial()`** pre-fills stable variables.
- **Few-shot** templates teach by example; use selectors to keep them relevant and cheap.
- Templates **compose** and pipe into models (`prompt | model`); the **hub** lets you version and share them.
- Structure comes from templates; **quality comes from wording** — design it deliberately and measure it.

## 🔗 Related Topics
- Previous: [Chat Models](./02-chat-models.md) — the message lists templates produce.
- Next: [Output Parsers](./04-output-parsers.md) — `format_instructions` pair naturally with prompt partials.
- [Structured Outputs](./05-structured-outputs.md) — when "ask nicely for a format" isn't enough.
- [Context Engineering](../04-memory-and-context/06-context-engineering.md) · [Prompting Cheatsheet](../cheatsheets/prompting-cheatsheet.md)
- [RAG Fundamentals](../02-rag/06-rag-fundamentals.md) — prompts that ground answers in retrieved context.

## 📚 Interview Notes / Further Reading
- **Q: `PromptTemplate` vs `ChatPromptTemplate`?** String output (legacy LLMs) vs role-tagged message list (chat models). Use the latter by default.
- **Q: What problem do prompt templates solve over f-strings?** Reuse, input validation, role separation (injection safety), and provider-neutral `PromptValue` rendering.
- **Q: When few-shot vs fine-tuning?** Few-shot for fast, cheap, low-volume behavior shaping; fine-tuning when you have many examples and need consistent behavior at scale/lower latency.
- **Q: How do you keep prompts maintainable across a team?** Version them (repo or hub), pin in prod, and evaluate changes with LangSmith rather than eyeballing.
- Docs: [Prompt templates](https://python.langchain.com/docs/concepts/prompt_templates/) · [Few-shot](https://python.langchain.com/docs/how_to/few_shot_examples_chat/) · [Hub](https://docs.smith.langchain.com/hub)
