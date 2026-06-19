# Structured Outputs

> **Level:** 🟡 Intermediate
> **Section:** 01-langchain-core · **Prerequisites:** [04 · Output Parsers](./04-output-parsers.md), [02 · Chat Models](./02-chat-models.md)
> **You'll be able to:** make a model return validated, typed objects directly with `with_structured_output`, choose the right underlying method, model rich schemas (nested/optional/enum), and make extraction robust.

## 📌 What You'll Learn
- What `with_structured_output` does and why it's the **modern default** for structured data.
- The **three underlying methods**: tool/function calling, JSON mode, and `json_schema`.
- Defining schemas with **Pydantic** and **TypedDict** (and raw JSON schema).
- **Validation**, **nested/optional** fields, and **enums**.
- When structured output **fails** and how to make it **robust**.
- A clear comparison: **structured outputs vs [output parsers](./04-output-parsers.md)**.

---

## 🧠 Intuition First (Why This Exists)

In [Output Parsers](./04-output-parsers.md) we coaxed structure out of a model by *asking nicely in the prompt* and parsing whatever text came back. That works, but it's hope-based: the model can wrap JSON in prose, invent fields, or emit invalid syntax, and you only discover it at parse time.

**Structured outputs flip the control.** Instead of parsing text *after* generation, you constrain the model *during* generation so the response is shaped correctly by construction. Modern providers expose mechanisms for this — **tool/function calling**, **JSON mode**, and **JSON-schema-constrained decoding** — and `with_structured_output` is LangChain's one-line, provider-agnostic front door to all of them.

You hand it a schema (a Pydantic model, a `TypedDict`, or a JSON schema). It returns a **new Runnable** that, when invoked, gives you back an **instance of that schema** — already typed, already validated — instead of an `AIMessage` you have to dissect.

> 🧠 **Mental model:** `with_structured_output(Schema)` turns your model into a *typed function* `prompt → Schema`. The provider does the heavy lifting of conforming to the shape; you get a clean object. It's the difference between "ask for JSON and pray" and "the API contract guarantees the shape."

This is also the **same machinery as [tool calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md)** — extracting structured data *is* calling a (synthetic) tool whose arguments are your schema. Learn it here; it pays off again with agents.

---

## 🏗️ Mental Model

```mermaid
flowchart TD
    SCHEMA["Your Schema<br/>Pydantic · TypedDict · JSON schema"] --> WSO["model.with_structured_output(Schema)"]
    PROMPT["Prompt / messages"] --> WSO
    WSO --> METHOD{"Underlying method<br/>(auto-chosen per provider)"}
    METHOD -->|"function_calling"| TC["Model 'calls a tool'<br/>whose args = your schema"]
    METHOD -->|"json_mode"| JM["Model emits valid JSON"]
    METHOD -->|"json_schema"| JS["Decoding constrained<br/>to the schema"]
    TC --> OBJ["Validated Schema instance<br/>(Pydantic obj or dict)"]
    JM --> OBJ
    JS --> OBJ

    classDef schema fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef core fill:#fff3cd,stroke:#f57f17,color:#000
    classDef out fill:#d4f4dd,stroke:#2e7d32,color:#000
    class SCHEMA,PROMPT schema
    class WSO,METHOD core
    class OBJ out
```

*Notice: you specify **what** (the schema) and let LangChain pick **how** (the method) based on the provider's capabilities. The output is a structured object, not text — there's no separate parse step in your code.*

---

## ⚙️ How It Works

### The basic call — Pydantic schema

```python
from dotenv import load_dotenv; load_dotenv()
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic

class Person(BaseModel):
    """Information about a person."""           # the docstring helps the model understand intent
    name: str = Field(description="Full name")
    age: int | None = Field(default=None, description="Age in years, if stated")
    hobbies: list[str] = Field(default_factory=list, description="Listed hobbies")

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
structured_model = model.with_structured_output(Person)

result = structured_model.invoke(
    "Hi, I'm Ada Lovelace, 36, and I enjoy mathematics and music."
)
print(type(result))   # <class '__main__.Person'> — a validated object, NOT an AIMessage
print(result.name, result.age, result.hobbies)   # Ada Lovelace 36 ['mathematics', 'music']
```

No `format_instructions`, no `json.loads`, no parser. The schema's field names, types, and descriptions are sent to the provider as the contract, and you receive a `Person`.

### Schema option B — `TypedDict` (lighter, returns a dict)

If you don't want a Pydantic dependency/instance, a `TypedDict` works and yields a `dict`:

```python
from typing import Annotated, Optional, TypedDict

class Person(TypedDict):
    name: Annotated[str, ..., "Full name"]
    age: Annotated[Optional[int], None, "Age in years, if stated"]
    hobbies: Annotated[list[str], [], "Listed hobbies"]

structured_model = model.with_structured_output(Person)
result = structured_model.invoke("I'm Ada, 36, into math and music.")
print(result)   # {'name': 'Ada', 'age': 36, 'hobbies': ['math', 'music']}  — a dict
```

> 🧠 **Pydantic vs TypedDict:** Pydantic gives you **runtime validation** (raises on type mismatch), default-factory logic, validators, and a real object with methods — pick it when correctness matters. TypedDict is lighter, has **no runtime validation**, and returns a plain dict — fine for trusted, simple shapes. You can also pass a **raw JSON schema** dict for full control or dynamic schemas.

### The three underlying methods

`with_structured_output` supports a `method=` argument. LangChain defaults sensibly per provider, but knowing the options helps you debug and tune.

```mermaid
flowchart TD
    START["Need structured output"] --> Q1{"Provider supports<br/>json_schema /<br/>strict decoding?"}
    Q1 -->|"yes"| JS["method='json_schema'<br/>strongest guarantee:<br/>decoding constrained to schema"]
    Q1 -->|"no"| Q2{"Provider has<br/>tool/function calling?"}
    Q2 -->|"yes (most)"| TC["method='function_calling'<br/>default; very reliable;<br/>supports rich nested schemas"]
    Q2 -->|"no, but has JSON mode"| JM["method='json_mode'<br/>valid JSON, but you must<br/>describe the shape in the prompt"]
    Q2 -->|"none"| OP["Fall back to an<br/>OUTPUT PARSER (04)"]

    classDef best fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef ok fill:#fff3cd,stroke:#f57f17,color:#000
    classDef weak fill:#ffe0b2,stroke:#e65100,color:#000
    classDef fallback fill:#f8d7da,stroke:#c62828,color:#000
    class JS best
    class TC ok
    class JM weak
    class OP fallback
```

*Notice the hierarchy: `json_schema` (constrained decoding) ≥ `function_calling` (tool-args) > `json_mode` (valid-but-unconstrained JSON) > prompt+parser. Choose the strongest your provider supports; let LangChain default unless you have a reason.*

| Method | How it works | Strengths | Watch-outs |
|---|---|---|---|
| **`function_calling`** | Model "calls a tool" whose argument schema *is* your schema; LangChain reads the tool args | Default on most providers; handles **nested/complex** schemas; widely supported | Model may decline to "call" on adversarial input; needs tool-calling support |
| **`json_mode`** | Provider guarantees output is **syntactically valid JSON** | Simple; available where function calling isn't | Guarantees valid JSON, **not** your schema — you must describe the shape in the prompt and validate |
| **`json_schema`** | Decoding is constrained to your JSON schema (a.k.a. "structured outputs"/"strict") | **Strongest** conformance; output *can't* violate the schema | Newer; provider/model-specific support; some schema features may be unsupported in strict mode |

```python
# Explicitly pick a method when you need to:
structured = model.with_structured_output(Person, method="json_schema")     # strongest, if supported
structured = model.with_structured_output(Person, method="function_calling") # robust default
structured = model.with_structured_output(Person, method="json_mode")        # describe shape in prompt!
```

> 🐛 With `json_mode` you **must** still tell the model what fields you want (in the prompt). It only promises *valid JSON*, not *your JSON*. `function_calling` and `json_schema` send the schema for you.

### Tool-calling-based extraction, step by step

Under `function_calling`, extraction is literally a constrained tool call. Seeing the sequence demystifies it (and connects to [agents](../03-tools-and-agents/04-agents.md)):

```mermaid
sequenceDiagram
    participant App
    participant SM as structured_model
    participant M as ChatModel
    participant API as Provider

    App->>SM: invoke("I'm Ada, 36...")
    SM->>M: messages + tool=Person(schema) + tool_choice=force
    M->>API: chat request (must call Person)
    API-->>M: AIMessage with tool_calls=[Person(name='Ada', age=36, ...)]
    SM->>SM: read tool-call args → validate vs schema
    SM-->>App: Person(name='Ada', age=36, hobbies=[...])
```

*Notice: `with_structured_output` **forces** the synthetic tool, reads its arguments, and validates them into your schema — all hidden behind one call. This is the same mechanism agents use to call real tools; here the "tool" is just your data shape.*

### Getting the raw response too

Sometimes you want the parsed object **and** the underlying `AIMessage` (for token usage, or to detect a parsing miss). Use `include_raw=True`:

```python
structured = model.with_structured_output(Person, include_raw=True)
out = structured.invoke("I'm Ada, 36.")
out["parsed"]        # Person(...) — or None if parsing failed
out["raw"]           # the AIMessage (usage_metadata, etc.)
out["parsing_error"] # the exception, if any (instead of raising)
```

> ✅ `include_raw=True` is the production-safe form: instead of throwing, it hands you `parsing_error`, so you can decide how to handle a miss (retry, fallback, dead-letter).

---

## 🧱 Rich Schemas: Nested, Optional, Enums, Lists

Structured output handles real-world shapes, not just flat records.

```python
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

class Priority(str, Enum):                 # enum → model must pick one of these values
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class Address(BaseModel):                  # nested object
    city: str
    country: str

class Customer(BaseModel):
    """A customer extracted from a support message."""
    name: str = Field(description="Customer's name")
    priority: Priority = Field(description="Inferred urgency")
    address: Optional[Address] = Field(default=None, description="If mentioned")
    open_issues: list[str] = Field(default_factory=list, description="Distinct issues raised")

structured = model.with_structured_output(Customer)
c = structured.invoke(
    "Hi, this is Lin from Berlin, Germany. URGENT: my app crashes and I was double-charged."
)
print(c.priority)        # Priority.HIGH
print(c.address.city)    # Berlin
print(c.open_issues)     # ['app crashes', 'double-charged']
```

```mermaid
flowchart TD
    C["Customer"] --> N["name: str"]
    C --> P["priority: Priority<br/>{low|medium|high}"]
    C --> A["address?: Address (optional)"]
    A --> CI["city: str"]
    A --> CO["country: str"]
    C --> OI["open_issues: list[str]"]
    classDef obj fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef field fill:#d4f4dd,stroke:#2e7d32,color:#000
    class C,A obj
    class N,P,CI,CO,OI field
```

*Notice: **enums** constrain a field to a fixed set (no more free-text "kinda urgent"), **optional** fields let the model omit unknowns instead of hallucinating, and **nested models** capture hierarchy. Rich `Field(description=...)` text is your best lever for accuracy — it's effectively per-field instructions.*

> 🧠 **Tip:** model "the model couldn't find it" explicitly. An `Optional[...]= None` field, or a dedicated `notes: Optional[str]` for caveats, beats forcing the model to invent a value. For classification, an enum (or `Literal[...]`) prevents off-menu answers.

---

## ⚠️ When Structured Output Fails — and How To Be Robust

It's far more reliable than prompt+parse, but not magic:

- **Model declines / wrong field** on adversarial or empty input (especially with `json_mode`).
- **Schema too large/deep** degrades accuracy; deeply nested or huge schemas strain smaller models.
- **Unsupported schema features** under strict `json_schema` mode (varies by provider).
- **Validation errors** when a value doesn't fit (e.g. a string where an int is required) — Pydantic raises.
- **Provider lacks support** entirely (some local/older models) → you must fall back to a [parser](./04-output-parsers.md).

Robustness toolkit:

```python
# 1) Capture failures instead of crashing:
structured = model.with_structured_output(Customer, include_raw=True)
out = structured.invoke(text)
if out["parsing_error"] is not None:
    ...  # retry, log, or fall back

# 2) Add resilience with the Runnable wrappers (see Chains & LCEL):
robust = (
    model.with_structured_output(Customer)
         .with_retry(stop_after_attempt=2)            # retry transient failures
         .with_fallbacks([                            # fall back to another model/method
             backup_model.with_structured_output(Customer)
         ])
)

# 3) Keep schemas tight, fields well-described, temperature=0 for extraction.
```

> ✅ Treat extraction like any API call: validate, retry, fall back, and log. `temperature=0` improves determinism for extraction/classification. Keep schemas as small as the task allows.

---

## 🔁 Structured Outputs vs Output Parsers — the decision

```mermaid
flowchart TD
    Q{"Do you need a typed/validated<br/>structure (not just a string)?"}
    Q -->|"no, plain text"| STR["Use StrOutputParser (04)"]
    Q -->|"yes"| Q2{"Does your provider support tool calling /<br/>json_mode / json_schema?"}
    Q2 -->|"yes (most modern)"| WSO["✅ with_structured_output (this lesson)"]
    Q2 -->|"no (older/local model)"| PARSE["Output parser + format_instructions (04),<br/>optionally OutputFixingParser"]
    WSO --> Q3{"Need streaming PARTIAL structure?"}
    Q3 -->|"yes"| JSONP["Consider JsonOutputParser for partials (04)"]
    Q3 -->|"no"| DONE["Done"]
    classDef best fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef alt fill:#fff3cd,stroke:#f57f17,color:#000
    class WSO,STR best
    class PARSE,JSONP alt
```

| | `with_structured_output` (this lesson) | Output parser (lesson 04) |
|---|---|---|
| Where structure is enforced | **During generation** (tool/JSON mode) | **After generation**, on text |
| Reliability | High on supporting providers | Depends on prompt compliance |
| Provider requirement | Tool calling / JSON mode / json_schema | **Any** model (works everywhere) |
| Validation | Yes (Pydantic) | Yes (Pydantic parser) |
| Streaming partial structure | Limited | `JsonOutputParser` streams partials |
| Self-repair on failure | `with_retry`/`with_fallbacks`/`include_raw` | `OutputFixingParser`/`RetryOutputParser` |
| Best for | Extraction, classification, tool args | Plain text, unsupported providers, streaming JSON |

> 🎯 **Rule of thumb:** need structure + provider supports it → `with_structured_output`. Need plain text → `StrOutputParser`. Provider can't do it, or you need streaming partial JSON → output parser.

---

## 🌍 Real-World Connection

An invoice-processing service extracts a deeply nested `Invoice` schema (vendor, line items as a list of nested `LineItem`s, totals, a `Currency` enum) from OCR'd PDFs. They use `with_structured_output(Invoice, method="json_schema")` for the strongest conformance their provider offers, run at `temperature=0`, and call it with `include_raw=True` so a parsing miss is routed to a human-review queue instead of crashing the batch. A cheaper model with `function_calling` is wired in via `.with_fallbacks` for cost control on simple invoices. Because the schema is Pydantic, every extracted invoice is validated before it hits accounting — the type system is the guardrail. This is the same tool-calling machinery their [agents](../03-tools-and-agents/04-agents.md) use, so the team only learned it once.

---

## ✅ Best Practices
- **Default to `with_structured_output`** for any typed/structured result when the provider supports it.
- **Use Pydantic** when you want runtime validation and a real object; **TypedDict** for light, trusted shapes.
- **Write rich `Field(description=...)`** text and a class **docstring** — these are per-field instructions that boost accuracy.
- **Model "unknown" explicitly** with `Optional[...] = None`; use **enums/`Literal`** for fixed choice sets.
- **Use `include_raw=True`** in production to capture `parsing_error` and token usage instead of crashing.
- **Add `.with_retry()` / `.with_fallbacks()`** and `temperature=0` for robust extraction.
- **Keep schemas as small as the task allows** — big/deep schemas hurt accuracy.

## ❌ Anti-Patterns
- ❌ Using prompt+`json.loads` when the provider supports structured output natively.
- ❌ Giving fields no descriptions, then blaming the model for guessing.
- ❌ Forcing required fields the model often can't know (causing hallucinated values) instead of `Optional`.
- ❌ Free-text where an **enum/Literal** belongs (classification with unbounded outputs).
- ❌ Letting `.invoke` throw on parse failure in a batch job with no `include_raw`/fallback.
- ❌ Assuming `json_mode` enforces your schema — it only enforces valid JSON.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `NotImplementedError` / unsupported | Provider/model lacks structured output | Use a supporting model, or fall back to an [output parser](./04-output-parsers.md) |
| Pydantic `ValidationError` | Value doesn't fit the schema type | Loosen/clarify field; add `Optional`; improve descriptions; `include_raw` to inspect |
| Fields empty/wrong | Vague descriptions; schema too complex | Add `Field(description=...)`, class docstring; simplify/flatten schema |
| `json_mode` returns valid-but-wrong shape | JSON mode doesn't enforce schema | Describe shape in prompt; prefer `function_calling`/`json_schema` |
| Model refuses on empty/odd input | Forced tool call with nothing to extract | Make fields `Optional`; use `include_raw` and handle `parsing_error` |
| Hallucinated values for missing data | Required fields with no "unknown" path | Add `Optional[...] = None` or a `notes` field |
| Inconsistent results run-to-run | `temperature > 0` | Set `temperature=0` for extraction/classification |

---

## 🛠️ Exercise / Mini-Challenge

1. **Pydantic vs TypedDict.** Define a `Book(title, author, year, tags: list[str])` as both a Pydantic model and a `TypedDict`. Extract from "Dune by Frank Herbert, 1965, sci-fi classic" with each; note one returns an object, the other a dict.
2. **Enums & optionals.** Add a `Format(Enum)` field `{hardcover, paperback, ebook}` and an `Optional[str] pages`. Feed input that omits the page count; confirm `pages is None` rather than a made-up number.
3. **Nested.** Add a nested `Publisher(name, country)` to the schema and extract it from a richer sentence.
4. **Robust path.** Re-invoke with `include_raw=True`; print `out["parsed"]`, `out["raw"].usage_metadata`, and (on a deliberately impossible input) `out["parsing_error"]`. Then wrap the structured model with `.with_retry(stop_after_attempt=2)`.
5. **Compare to parsers.** Implement (1) with a `PydanticOutputParser` ([lesson 04](./04-output-parsers.md)) and reflect on which you'd ship and why.

*Hint:* use `temperature=0` everywhere here for reproducibility.

## 🎯 Key Takeaways
- `with_structured_output(Schema)` makes the **model emit structure**, returning a validated object/dict — no manual parsing.
- It's the **modern default** for structured data; it constrains generation, unlike prompt+parse which hopes and checks.
- Three methods sit underneath: **`json_schema`** (strongest) ≥ **`function_calling`** (robust default) > **`json_mode`** (valid JSON only).
- Use **Pydantic** for validation, **TypedDict** for light dicts; rich **descriptions/enums/optionals** drive accuracy and prevent hallucination.
- Make it robust with **`include_raw`**, **`with_retry`**, **`with_fallbacks`**, small schemas, and `temperature=0`.
- It's the **same tool-calling mechanism** as [agents](../03-tools-and-agents/01-tool-calling-and-function-calling.md) — extraction is a constrained tool call.

## 🔗 Related Topics
- Previous: [Output Parsers](./04-output-parsers.md) — the after-generation alternative; full comparison above.
- [Tool Calling & Function Calling](../03-tools-and-agents/01-tool-calling-and-function-calling.md) — the underlying mechanism, used by agents.
- [Chains & LCEL](./06-chains-and-lcel.md) — `with_retry` / `with_fallbacks` / `include_raw` in context.
- [Prompts & Prompt Templates](./03-prompts-and-prompt-templates.md) — prompts still shape the extraction.
- [Guardrails](../10-observability-and-evaluation/05-guardrails.md) — schemas as a validation guardrail.

## 📚 Interview Notes / Further Reading
- **Q: How does `with_structured_output` actually work?** It typically registers your schema as a forced tool (function calling), reads the tool-call arguments, and validates them into your schema — or uses JSON mode / json_schema where supported.
- **Q: `json_mode` vs `function_calling` vs `json_schema`?** JSON mode guarantees valid JSON only; function calling sends your schema as tool args (robust, nested-friendly); json_schema constrains decoding to the schema (strongest). Pick the strongest your provider supports.
- **Q: When use a parser instead?** When the provider can't do structured output, or you need streaming *partial* structure (`JsonOutputParser`), or just plain text.
- **Q: How do you make extraction production-robust?** `temperature=0`, tight well-described schemas, `include_raw=True` to capture errors, plus `with_retry`/`with_fallbacks`.
- Docs: [Structured output](https://python.langchain.com/docs/concepts/structured_outputs/) · [How-to](https://python.langchain.com/docs/how_to/structured_output/)
