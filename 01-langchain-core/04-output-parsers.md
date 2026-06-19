# Output Parsers

> **Level:** 🟡 Intermediate
> **Section:** 01-langchain-core · **Prerequisites:** [02 · Chat Models](./02-chat-models.md), [03 · Prompts & Prompt Templates](./03-prompts-and-prompt-templates.md)
> **You'll be able to:** convert a model's raw text into typed Python objects, inject format instructions into prompts, auto-repair malformed output, and parse while streaming.

## 📌 What You'll Learn
- *Why* parsing exists and where it sits in the pipeline.
- `StrOutputParser`, `JsonOutputParser`, and **Pydantic** parsers.
- The **`format_instructions`** pattern — and its real limitations.
- **`OutputFixingParser`** and **`RetryOutputParser`** for self-repair.
- **Streaming-compatible** parsing.
- When to stop parsing and use [structured outputs](./05-structured-outputs.md) instead.

---

## 🧠 Intuition First (Why This Exists)

A chat model returns an `AIMessage` whose `.content` is **text** — even when you asked for "JSON." Your program, though, wants a `dict`, a `float`, a list of objects, a validated record. Something has to bridge "free-form text the model produced" and "the typed value my code consumes." That bridge is an **output parser**.

Two jobs, really:
1. **Extract** — pull a string out of the `AIMessage`, or carve structured data (JSON, fields) out of prose.
2. **Coerce & validate** — turn it into the right Python type and (optionally) check it against a schema, so a malformed response fails loudly *here* instead of corrupting data three functions downstream.

Before parsers, every team hand-rolled `json.loads(response.content.strip("```json"))` with ad-hoc cleanup and prayed. Parsers standardize that, compose into the pipeline as Runnables (`prompt | model | parser`), can **inject the format instructions** into the prompt so the model knows what shape to emit, and can even **retry** when the model gets it wrong.

> 🧠 **Mental model:** A parser is the *return-type adapter* of your LLM call. The model's wire format is "text"; the parser turns it into the type your function signature promises. `prompt | model | StrOutputParser()` is a function that returns `str`; `... | parser_for(MySchema)` is a function that returns `MySchema`.

> ⚖️ **Big-picture heads-up:** for *structured* data, the modern preferred tool is [`with_structured_output`](./05-structured-outputs.md), which makes the **model** emit structure via tool/JSON-mode (no fragile text parsing). Output parsers are still essential for plain strings, for streaming transforms, for providers without structured-output support, and for understanding what's happening under the hood. This lesson teaches parsers; the next teaches when to graduate past them.

---

## 🏗️ Mental Model

```mermaid
flowchart LR
    P["Prompt<br/>(+ format_instructions)"] --> M["Chat Model"]
    M -->|"AIMessage.content<br/>(text)"| PARSE["Output Parser"]
    PARSE -->|"valid"| OUT["Typed Python<br/>str · dict · Pydantic"]
    PARSE -->|"invalid"| ERR["OutputParserException"]
    ERR -.->|"optional self-repair"| FIX["Fixing / Retry parser"]
    FIX --> OUT

    classDef prompt fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef model fill:#fff3cd,stroke:#f57f17,color:#000
    classDef parse fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef err fill:#f8d7da,stroke:#c62828,color:#000
    class P prompt
    class M model
    class PARSE,FIX,OUT parse
    class ERR err
```

*Notice the feedback edge: when parsing fails, a fixing/retry parser can route the bad output (or the error) back to the model for a correction. The format instructions flow **into** the prompt — the parser tells the model what shape it wants, then enforces it on the way out.*

---

## ⚙️ How It Works

### `StrOutputParser` — the one you'll use most

It simply extracts `.content` from the `AIMessage` as a plain `str`. Tiny, but it's what makes a chain *return text* instead of an `AIMessage` object — essential for clean composition and for streaming string chunks.

```python
from dotenv import load_dotenv; load_dotenv()
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
prompt = ChatPromptTemplate.from_messages([("human", "Give a one-line tip about {topic}.")])

chain = prompt | model | StrOutputParser()
print(chain.invoke({"topic": "sleep"}))   # -> "Keep a consistent sleep schedule, even on weekends."
# Without StrOutputParser you'd get an AIMessage and have to read .content yourself.
```

### `JsonOutputParser` — text → `dict`

Parses the model's text into a Python `dict`/`list`. Robust to common noise like ```` ```json ```` code fences. Optionally bind it to a Pydantic schema so it can generate matching format instructions.

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_messages([
    ("system", "Respond ONLY with a JSON object. {format_instructions}"),
    ("human", "Give me a person named {name} with their age as an integer."),
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | model | parser
print(chain.invoke({"name": "Ada"}))   # -> {'name': 'Ada', 'age': 36}  (a real dict)
```

### Pydantic parser — text → validated object

The most useful for real apps: define a **Pydantic** model, and the parser both (a) generates format instructions from your schema and (b) parses+validates the output into a typed object. Field types, descriptions, and constraints are enforced.

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Movie(BaseModel):
    title: str = Field(description="The film's title")
    year: int = Field(description="Release year, 4-digit")
    genres: list[str] = Field(description="One or more genres")

parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract movie info.\n{format_instructions}"),
    ("human", "{query}"),
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | model | parser
movie = chain.invoke({"query": "Tell me about the movie Inception."})
print(movie.title, movie.year)        # Inception 2010
print(type(movie))                    # <class '__main__.Movie'> — a real, validated object
```

> 🧠 `get_format_instructions()` serializes your schema into prose-plus-JSON-schema that gets injected (via a [prompt partial](./03-prompts-and-prompt-templates.md)) so the model knows the exact shape to produce. **This is the "format instructions in the prompt" pattern** — the classic way to coax structure out of any model.

### Other built-in parsers (good to know)

- `CommaSeparatedListOutputParser` → `list[str]` from `a, b, c`.
- `DatetimeOutputParser` → `datetime`.
- `EnumOutputParser` → a Python `Enum` member.
- `XMLOutputParser` → nested `dict` from XML (handy for models that emit XML reliably, e.g. some Claude prompting styles).
- `MarkdownListOutputParser`, `YamlOutputParser`, etc.

They all share the same interface: `get_format_instructions()` + `.invoke(text)`.

---

## ⚠️ The Limits of "Format Instructions in the Prompt"

This pattern is powerful but **fundamentally a request, not a guarantee**. You're *asking nicely* via the prompt and *hoping* the model complies. It frequently does — and sometimes doesn't:

- The model wraps JSON in prose: `"Sure! Here's the JSON: {...} Hope that helps!"` → `json.loads` chokes.
- It emits invalid JSON: trailing commas, single quotes, unescaped newlines.
- It hallucinates fields or wrong types (`"age": "thirty-six"`).
- Larger/more-detailed schemas degrade compliance, especially on smaller models.

```mermaid
flowchart TD
    ASK["Prompt: 'please output JSON like X'"] --> GEN["Model generates text"]
    GEN --> OK{"Valid & matches schema?"}
    OK -->|"often ✅"| GOOD["Parses fine"]
    OK -->|"sometimes ❌"| BAD["Prose around JSON · bad types ·<br/>invalid syntax · missing fields"]
    BAD --> THROW["OutputParserException 💥"]
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    class GOOD good
    class BAD,THROW bad
```

*Notice: prompt-based formatting has **no enforcement at generation time** — the model can produce anything, and you only find out at parse time. Two responses to this: (1) **self-repair** with a fixing/retry parser, or (2) move to [structured outputs](./05-structured-outputs.md), where tool/JSON-mode constrains generation so the structure is far more reliable.*

---

### `OutputFixingParser` — auto-repair malformed output

Wrap any parser. On a parse failure, it sends the broken text **plus the error** to an LLM and asks it to fix the formatting, then re-parses. Great for "the JSON was *almost* right."

```python
from langchain.output_parsers import OutputFixingParser

base = PydanticOutputParser(pydantic_object=Movie)
fixing = OutputFixingParser.from_llm(parser=base, llm=model)

# If the model returns malformed JSON, `fixing` asks an LLM to repair it, then re-parses:
movie = fixing.parse("Here you go! {'title': 'Inception', 'year': 2010, genres: ['sci-fi']}")
# single quotes + unquoted key would break json — the fixing parser repairs and returns a Movie
```

### `RetryOutputParser` — repair *with the original prompt as context*

`OutputFixingParser` only sees the bad *output*. `RetryOutputParser` also gets the **original prompt**, so it can fix errors that require knowing what was asked (e.g. a missing field the output omitted entirely). It re-queries the model with that fuller context.

```python
from langchain.output_parsers import RetryOutputParser

retry = RetryOutputParser.from_llm(parser=base, llm=model)
# Use retry.parse_with_prompt(bad_output, prompt_value) — it passes the original prompt back in.
```

```mermaid
sequenceDiagram
    participant Chain
    participant P as Base Parser
    participant Fixer as Fixing/Retry Parser
    participant LLM

    Chain->>P: parse(text)
    alt valid
        P-->>Chain: typed object ✅
    else invalid
        P-->>Fixer: OutputParserException
        Fixer->>LLM: "this output is malformed: <text> (+ error / + original prompt). Fix it."
        LLM-->>Fixer: corrected text
        Fixer->>P: re-parse(corrected)
        P-->>Chain: typed object ✅ (or raise after N tries)
    end
```

*Notice the cost: a fix is **another LLM call** (latency + tokens). Use repair parsers as a safety net, not a crutch — if you're repairing constantly, fix the prompt or switch to [structured outputs](./05-structured-outputs.md). And cap retries so you don't loop on a pathological input.*

> 🐛 Repair parsers are **not** a security boundary. They make malformed output well-formed; they don't make wrong content correct. Validate semantics separately.

---

### Streaming-compatible parsing

Some parsers can transform a **stream** of chunks, not just a finished string. `StrOutputParser` streams trivially (it passes content through). `JsonOutputParser` is special: it streams **partial JSON** — yielding the dict as it's progressively completed — so you can update a UI before the full object arrives.

```python
parser = JsonOutputParser()
chain = prompt | model | parser

for partial in chain.stream({"name": "Ada"}):
    print(partial)   # {} -> {'name': 'Ada'} -> {'name': 'Ada', 'age': 36}  (grows as it streams)
```

```mermaid
flowchart LR
    M["model.stream()"] -->|"chunks"| JP["JsonOutputParser (streaming)"]
    JP --> S1["{}"]
    JP --> S2["{'name': 'Ada'}"]
    JP --> S3["{'name': 'Ada', 'age': 36}"]
    classDef s fill:#d4f4dd,stroke:#2e7d32,color:#000
    class S1,S2,S3 s
```

*Notice: the `JsonOutputParser` emits a growing, always-valid partial dict. Not every parser supports this — a strict `PydanticOutputParser` generally needs the **complete** output to validate, so it won't yield useful partials. Pick streaming-friendly parsers when live partial structure matters.*

---

## 💻 Putting It Together (production-flavored)

A robust extraction chain: Pydantic schema for validation, format instructions injected via a partial, and a fixing parser as a safety net.

```python
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.output_parsers import OutputFixingParser
from langchain_anthropic import ChatAnthropic

class Ticket(BaseModel):
    category: str = Field(description="one of: billing, technical, account")
    priority: int = Field(description="1 (low) to 5 (urgent)")
    summary: str = Field(description="<= 20 words")

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
base = PydanticOutputParser(pydantic_object=Ticket)
parser = OutputFixingParser.from_llm(parser=base, llm=model)   # net for the occasional bad JSON

prompt = ChatPromptTemplate.from_messages([
    ("system", "You triage support tickets. {format_instructions}"),
    ("human", "{ticket_text}"),
]).partial(format_instructions=base.get_format_instructions())

chain = prompt | model | parser

result = chain.invoke({"ticket_text": "I was charged twice this month and I'm furious!"})
print(result.category, result.priority, result.summary)
# billing 4 'Customer double-charged this month and upset'
```

> ✅ For *this* exact use case, [`model.with_structured_output(Ticket)`](./05-structured-outputs.md) is usually the better tool — it makes the model emit the structure natively, no format-instruction prose, no parse step. The parser approach shines when your model/provider lacks structured-output support, or when you want streaming partials.

---

## 🌍 Real-World Connection

A pipeline that turns messy user reviews into analytics rows uses a `PydanticOutputParser` (schema: `sentiment`, `topics: list[str]`, `score: float`) so every row is validated before it touches the warehouse — a malformed model response raises an `OutputParserException` and is dead-lettered, never silently inserted as `NULL`. They wrap it in an `OutputFixingParser` to recover the ~2% of responses that come back with stray prose, which cut their dead-letter rate dramatically for one extra cheap LLM call on failures only. For the live "summarize this thread" feature, a plain `StrOutputParser` streams tokens straight to the UI.

---

## ✅ Best Practices
- **Always end string-producing chains with `StrOutputParser`** for clean composition and streaming.
- **Use a Pydantic parser when you need validation**, not just a loose dict — fail loudly on bad data.
- **Inject `get_format_instructions()`** via a [prompt partial](./03-prompts-and-prompt-templates.md) so the model knows the target shape.
- **Add a fixing/retry parser as a safety net**, with a retry cap — not as a substitute for a good prompt.
- **Prefer `JsonOutputParser` over `PydanticOutputParser` when you need streaming partials.**
- **Reach for [structured outputs](./05-structured-outputs.md)** when the provider supports it and you want generation-time reliability.

## ❌ Anti-Patterns
- ❌ `json.loads(response.content)` with manual fence-stripping everywhere — reinventing a brittle parser.
- ❌ Returning a raw `AIMessage` from a chain when the caller wants a `str`/`dict`.
- ❌ Relying on prompt-based JSON for critical paths with no validation or repair.
- ❌ Using a fixing parser to mask a chronically bad prompt (you're paying double for every call).
- ❌ Expecting a strict Pydantic parser to yield meaningful streaming partials.
- ❌ Treating repaired output as *semantically* correct (it's only well-formed).

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `OutputParserException: invalid JSON` | Model wrapped JSON in prose / used bad syntax | Strengthen system prompt ("ONLY JSON"); add `OutputFixingParser`; or use structured output |
| Chain returns `AIMessage`, not text | Forgot `StrOutputParser` | Append `| StrOutputParser()` |
| Pydantic `ValidationError` | Right JSON, wrong types/missing fields | Add `Field(description=...)`; consider structured output for stricter typing |
| Format instructions ignored | Not injected, or buried by user text | `partial(format_instructions=parser.get_format_instructions())`; put them in `system` |
| Streaming yields nothing useful | Strict parser needs full output | Use `JsonOutputParser` for partials; or stream the string and parse at the end |
| Fixing parser loops / slow | Pathological input; uncapped retries | Cap retries; log & dead-letter persistent failures |
| Costs spiked | Repairing on most calls | Fix the root prompt or switch to `with_structured_output` |

---

## 🛠️ Exercise / Mini-Challenge

1. **String chain.** Build `prompt | model | StrOutputParser()` and confirm `.invoke` returns a `str` (not an `AIMessage`). Then `.stream` it and watch chunks print.
2. **Validated extraction.** Define a Pydantic `Recipe(name: str, ingredients: list[str], minutes: int)`. Wire up a `PydanticOutputParser` with injected format instructions and extract a recipe from a free-text request. Print `type(result)`.
3. **Break it, then fix it.** Feed `parser.parse(...)` deliberately malformed JSON (single quotes, trailing comma). Confirm it raises, then wrap with `OutputFixingParser.from_llm(...)` and show it recovers.
4. **Compare.** Re-implement (2) using [`model.with_structured_output(Recipe)`](./05-structured-outputs.md). Note that you no longer need format instructions or a parse step — and reflect on which you'd ship.

*Hint:* for (3), the fixing parser needs an `llm=` to do the repair; reuse your `model`.

## 🎯 Key Takeaways
- Parsers **bridge model text → typed Python**, doing extraction *and* validation.
- `StrOutputParser` (text), `JsonOutputParser` (dict, streams partials), and **Pydantic** parsers (validated objects) cover most needs.
- The **format-instructions-in-the-prompt** pattern is a *request*, not a guarantee — it has no generation-time enforcement.
- **`OutputFixingParser` / `RetryOutputParser`** self-repair malformed output via an extra LLM call — a net, not a crutch; cap retries.
- For reliable structure on supporting providers, prefer [`with_structured_output`](./05-structured-outputs.md).
- Some parsers (notably `JsonOutputParser`) are **streaming-friendly**; strict Pydantic parsers generally are not.

## 🔗 Related Topics
- Previous: [Prompts & Prompt Templates](./03-prompts-and-prompt-templates.md) — where format instructions live.
- Next: [Structured Outputs](./05-structured-outputs.md) — the modern, more reliable alternative.
- [Chains & LCEL](./06-chains-and-lcel.md) — parsers as Runnables in a pipeline; `RunnableLambda` for custom parsing.
- [Self-Correction](../05-reasoning-patterns/04-self-correction.md) — repair loops at the agent level.
- [Error Reference](../troubleshooting/error-reference.md) for `OutputParserException`.

## 📚 Interview Notes / Further Reading
- **Q: Why not just `json.loads` the content?** Models add prose/fences/invalid syntax; parsers standardize extraction, validate against a schema, generate format instructions, and can self-repair — and they compose as Runnables.
- **Q: Parser vs `with_structured_output`?** Parsers operate *after* generation on text (works with any model, supports streaming partials); structured output constrains *generation* via tool/JSON mode (more reliable when supported). Prefer the latter for structure.
- **Q: `OutputFixingParser` vs `RetryOutputParser`?** Fixing sees only the malformed output; retry also sees the original prompt, so it can correct omissions that need the question's context.
- **Q: Are fixing parsers safe to trust?** They ensure well-formedness, not correctness — validate semantics separately and cap retries.
- Docs: [Output parsers](https://python.langchain.com/docs/concepts/output_parsers/) · [Structured output](https://python.langchain.com/docs/how_to/structured_output/)
