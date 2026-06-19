# Tools

> **Level:** 🟢 Beginner → 🟡 Intermediate
> **Section:** 03-tools-and-agents · **Prerequisites:** [01 · Tool Calling](./01-tool-calling-and-function-calling.md), [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md)
> **You'll be able to:** define robust, well-described tools with validated inputs and graceful error handling.

## 📌 What You'll Learn
- The `@tool` decorator and `StructuredTool` — two ways to turn a function into a tool.
- **Why docstrings and type hints are not optional** — they literally *become* the schema the model reads.
- Defining precise input schemas with **Pydantic**, and returning **content vs. artifacts**.
- Error handling so a bad call **teaches the model** instead of crashing the app (`ToolException`, `handle_tool_errors`).
- **Async** tools, and **injected/runtime args** the model must *not* fill in (`InjectedState`, `InjectedToolArg`, `ToolRuntime`).

---

## 🧠 Intuition First (Why This Exists)

In [Tool Calling](./01-tool-calling-and-function-calling.md) we saw the *protocol*: the model emits a request, your app runs the function. This file is about the **other half** — the function itself, and the **description** wrapped around it.

Here's the part beginners underestimate: **the model never sees your code.** It cannot read the function body. The *only* thing it knows about a tool is its **name, its description, and its argument schema** — a little JSON contract. The model decides whether and how to call your tool based *entirely* on that contract.

> 🧠 **The analogy.** A tool's schema is like the label on a button in a cockpit. The pilot (the model) can't see the wiring behind the panel; they press the button labeled *"Deploy landing gear — use only below 200 knots"* based on the **label alone**. If your label says *"do_thing"* with no description, the pilot is guessing. A `@tool` with a vague docstring is a button labeled with a smudge.

So defining a tool is really two jobs: (1) write a function that does the work, and (2) write a *contract* clear enough that a model picks the right tool with the right arguments at the right time. LangChain's `@tool` decorator does both at once by **reading your function's signature and docstring** and generating the JSON schema automatically. That's why a one-line docstring change can flip a tool from "never called" to "called perfectly."

---

## 🏗️ Mental Model — Anatomy of a Tool

```mermaid
flowchart LR
    subgraph Code["What you write (Python)"]
        F["def get_weather(city: str, units: str = 'C') -> str:<br/>'''Get current weather for a city.'''<br/>...body the model never sees..."]
    end
    subgraph Schema["What the MODEL sees (auto-generated contract)"]
        N["name: get_weather"]
        D["description: 'Get current weather for a city.'  ← from docstring"]
        A["args: { city: string (required),<br/>units: string (default 'C') }  ← from type hints + defaults"]
    end
    F -->|"@tool extracts"| N
    F -->|docstring| D
    F -->|signature| A

    classDef code fill:#dcfce7,stroke:#15803d,color:#000
    classDef schema fill:#dbeafe,stroke:#1d4ed8,color:#000
    class F code
    class N,D,A schema
```
*Notice the boundary: the function **body** stays private; only the **name, docstring, and typed signature** cross over to the model. Your docstring and type hints **are** the API. Treat them as prompt engineering, because they are.*

A tool, then, is the pair: **(callable, schema)**. LangChain bundles both into a `BaseTool` object that knows how to (a) advertise itself to a model and (b) execute when invoked with validated args.

---

## ⚙️ How It Works

### The `@tool` decorator

The fastest way to make a tool. The decorator inspects the function and builds the schema:

```python
from langchain_core.tools import tool

@tool
def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Free-text search terms to look for.
        limit: Maximum number of results to return.
    """
    return f"Found {limit} results for '{query}'"

# Inspect what the model will actually see:
print(search_database.name)         # 'search_database'  (the function name)
print(search_database.description)  # the first line of the docstring
print(search_database.args)         # {'query': {...str...}, 'limit': {...int, default 10...}}
```

> 🧠 **Type hints are *required*, not decorative.** They define the input schema. Without `query: str`, LangChain can't tell the model what type `query` is, validation can't run, and some providers will reject the malformed schema. The docstring becomes the description; the `Args:` lines become per-parameter descriptions. Both feed directly into the model's decision.

> 🐛 **Prefer `snake_case` tool names** (`web_search`, not `Web Search`). Some providers reject names with spaces or special characters. Stick to letters, digits, underscores, and hyphens.

### Customizing name and description

```python
@tool("web_search", parse_docstring=True)   # override the name explicitly
def _search_impl(query: str) -> str:
    """Search the public web.

    Args:
        query: The search query string.
    """
    ...
```

`parse_docstring=True` asks LangChain to parse a Google-style docstring into per-argument descriptions (rather than treating the whole docstring as one blob). Worth it for multi-argument tools.

### `StructuredTool` and explicit Pydantic schemas

For full control — or when you can't put the schema in a signature — define a Pydantic model and attach it. The `Field(description=...)` text is shown to the model per argument:

```python
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class SearchInput(BaseModel):
    """Search the product catalog."""
    query: str = Field(description="What the user is looking for, in natural language.")
    max_results: int = Field(default=5, ge=1, le=50, description="How many results to return (1–50).")
    in_stock_only: bool = Field(default=False, description="If true, only return items currently in stock.")

@tool(args_schema=SearchInput)
def search_catalog(query: str, max_results: int = 5, in_stock_only: bool = False) -> str:
    """Search the product catalog and return matching items."""
    # `ge`/`le` constraints are ENFORCED before your body runs: if the model
    # sends max_results=999, Pydantic raises a validation error automatically.
    return f"Top {max_results} matches for '{query}' (in_stock_only={in_stock_only})"
```

Equivalent via the `StructuredTool` factory (useful when wrapping an existing function you don't own):

```python
from langchain_core.tools import StructuredTool

def _raw_search(query: str, max_results: int = 5) -> str:
    return f"results for {query}"

search_tool = StructuredTool.from_function(
    func=_raw_search,
    name="search_catalog",
    description="Search the product catalog and return matching items.",
    args_schema=SearchInput,
)
```

> ✅ **Pydantic schemas buy you free input validation.** The model *generates* arguments — they can be wrong. Constraints like `ge=1, le=50` reject bad values *before* your code runs, and the validation error is fed back so the model can correct itself. This is your first line of defense against a confused or adversarial model.

### Content vs. artifact returns

By default a tool returns **content** — a string the model reads. But sometimes a tool produces a big or non-textual payload (a DataFrame, an image, 10 MB of rows) that you want to keep in your app **without dumping it into the model's context**. Use `response_format="content_and_artifact"` and return a `(content, artifact)` tuple:

```python
@tool(response_format="content_and_artifact")
def run_query(sql: str) -> tuple[str, list[dict]]:
    """Run a read-only SQL query and return a short summary; full rows are kept as an artifact."""
    rows = [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Linus"}]  # imagine 10,000 rows
    # content -> goes to the MODEL (kept small & cheap):
    # artifact -> stays in your app / state, NOT shown to the model:
    return f"Query returned {len(rows)} rows.", rows
```

The resulting `ToolMessage` carries `content="Query returned 2 rows."` (what the model sees) and `artifact=[...]` (what your code can use downstream — render a table, attach to state, etc.).

```mermaid
flowchart LR
    T["Tool returns<br/>(content, artifact)"] --> C["content → ToolMessage.content<br/>🧠 model reads this (small)"]
    T --> A["artifact → ToolMessage.artifact<br/>🖥️ app keeps this (large/binary)"]
    classDef m fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef app fill:#dcfce7,stroke:#15803d,color:#000
    class C m
    class A app
```
*Notice: artifacts let you keep heavy data out of the context window — cheaper tokens, and the model isn't distracted by 10,000 rows it can't use.*

---

## 🧯 Error Handling — make failures *teach* the model

Tools touch the messy real world: networks time out, APIs return 500s, the model passes a malformed argument. The question is what happens when a tool *raises*.

```mermaid
flowchart TD
    Call["Model calls tool"] --> Run{"Tool runs"}
    Run -->|success| OK["ToolMessage(content=result)"]
    Run -->|"raises ToolException"| Handled["Caught → ToolMessage(content=error text)<br/>🧠 model sees the error & can retry/adjust"]
    Run -->|"raises other Exception (unhandled)"| Crash["💥 propagates → run aborts"]
    OK --> Model["Model continues"]
    Handled --> Model
    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    classDef warn fill:#fef3c7,stroke:#b45309,color:#000
    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#000
    class OK good
    class Handled warn
    class Crash bad
```
*Notice the middle path: a **handled** error becomes a normal `ToolMessage` the model reads — so the model can apologize, fix its arguments, or try a different tool, instead of the whole run crashing.*

### `ToolException` + handling at the tool node

Raise `ToolException` for *expected, recoverable* failures you want the model to react to:

```python
from langchain_core.tools import tool, ToolException

@tool
def get_stock_price(ticker: str) -> str:
    """Get the latest price for a stock ticker (e.g. 'AAPL')."""
    valid = {"AAPL", "MSFT", "GOOG"}
    if ticker not in valid:
        # Expected, recoverable: tell the MODEL what went wrong so it can correct.
        raise ToolException(f"Unknown ticker '{ticker}'. Known tickers: {sorted(valid)}.")
    return f"{ticker}: $42.00"
```

When this tool runs inside an agent's tool node, you control how the exception is turned into a `ToolMessage`. With LangGraph's [`ToolNode`](./06-react-agents.md), pass `handle_tool_errors`:

```python
from langgraph.prebuilt import ToolNode

# True  -> a generic error string is returned to the model
# str   -> that fixed message is returned
# callable(exc) -> you format the message from the exception
def format_err(exc: Exception) -> str:
    return f"Tool error: {exc}. Please double-check the arguments and try again."

tool_node = ToolNode([get_stock_price], handle_tool_errors=format_err)
```

> 🧠 **Handle the errors the model can *act on*; let the rest bubble up.** A bad argument (the model can retry) → catch it and return a helpful message. A genuine bug in your code, a missing credential, or a network outage your retry layer should own → let it raise. Swallowing *everything* hides real failures behind a model that keeps "trying" forever.

> 🧩 **Version note (LangChain v1.0+).** In v1.0, error handling moves to **agent middleware**: a `@wrap_tool_call` hook wraps execution in `try/except` and returns a `ToolMessage` on failure. The mental model is identical — *catch the recoverable error, hand the model a useful message* — only the wiring differs. The v0.3 `ToolNode(handle_tool_errors=...)` approach above is current for the LangGraph prebuilt this handbook teaches.

---

## ⚡ Async Tools

Real tools are usually I/O-bound (HTTP, DB, disk). Define them `async` so an agent can run many concurrently without blocking the event loop:

```python
import httpx
from langchain_core.tools import tool

@tool
async def fetch_url(url: str) -> str:
    """Fetch the text content at a URL."""
    # Because this is async, the agent can await several fetch_url calls
    # concurrently (see parallel tool calls in 01-tool-calling).
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.text[:2000]

# Call it with .ainvoke (NOT .invoke):
# result = await fetch_url.ainvoke({"url": "https://example.com"})
```

> ✅ A tool can define **both** sync and async paths. If you only define `async def`, call it with `.ainvoke`; calling `.invoke` on an async-only tool will error. Prebuilt agents pick the right one automatically when you run them with `.ainvoke`/`.astream`.

---

## 🔒 Injected / Runtime Arguments — args the model must NOT fill

Some arguments should come from **your application**, not the model: the current `user_id`, a DB connection, the live graph state, the tool-call id. You do *not* want these in the schema (the model would hallucinate a `user_id`, or worse, let a user spoof one). LangChain lets you **hide** such parameters from the model while still passing them at runtime.

```mermaid
flowchart LR
    subgraph Visible["Visible to model (schema)"]
        Q["query: str"]
    end
    subgraph Hidden["Hidden / injected at runtime"]
        S["state (InjectedState)"]
        UID["user_id (InjectedToolArg)"]
        CID["tool_call_id (InjectedToolCallId)"]
    end
    Model["Model fills only:"] --> Q
    App["Runtime injects:"] --> S
    App --> UID
    App --> CID
    classDef vis fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef hid fill:#dcfce7,stroke:#15803d,color:#000
    class Q vis
    class S,UID,CID hid
```
*Notice: the model only generates `query`. Everything in the "hidden" box is supplied by your framework/runtime and is **stripped from the schema the model sees** — so it can neither set nor spoof those values.*

```python
from typing import Annotated
from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState   # injects the live graph state

@tool
def search_user_orders(
    query: str,                                   # ← model fills this
    user_id: Annotated[str, InjectedToolArg],     # ← injected by your app, hidden from model
    state: Annotated[dict, InjectedState],        # ← injected live graph state, hidden
) -> str:
    """Search the current user's orders. The user is determined by the session, not the input."""
    # `query` came from the model; `user_id` and `state` came from your runtime.
    return f"orders for {user_id} matching '{query}'"
```

`InjectedToolCallId` is similar — it injects the current call's id so a tool can emit a `ToolMessage`/state update tied to itself (common when a tool needs to write back into graph state via a `Command`).

> 🧩 **Version note (LangChain v1.0+).** v1.0 unifies these behind a single **`ToolRuntime`** parameter: add `runtime: ToolRuntime` to your tool and read `runtime.state`, `runtime.context`, `runtime.store`, `runtime.tool_call_id`. It's hidden from the model just like the injected annotations. The older `InjectedState`/`InjectedToolArg`/`InjectedToolCallId` shown above remain valid in v0.3 and still work; `ToolRuntime` is the forward-looking, tidier API. Note also that `config` and `runtime` are **reserved** parameter names — don't use them as model-facing tool arguments.

---

## 💻 Putting It Together — a small, production-flavored tool

```python
from pydantic import BaseModel, Field
from langchain_core.tools import tool, ToolException

class RefundInput(BaseModel):
    """Issue a refund for an order."""
    order_id: str = Field(description="The order identifier, e.g. 'ORD-10293'.")
    amount: float = Field(gt=0, description="Refund amount in USD; must be positive.")
    reason: str = Field(description="Short reason for the refund (for the audit log).")

@tool(args_schema=RefundInput, response_format="content_and_artifact")
def issue_refund(order_id: str, amount: float, reason: str) -> tuple[str, dict]:
    """Issue a refund for an order. Use only after confirming the order exists and is eligible."""
    if amount > 1000:
        # Recoverable policy violation → model should ask for approval / lower the amount.
        raise ToolException("Refunds over $1000 require manager approval; do not auto-issue.")
    receipt = {"order_id": order_id, "amount": amount, "reason": reason, "status": "refunded"}
    # content (model-facing summary), artifact (structured record your app logs)
    return f"Refunded ${amount:.2f} for {order_id}.", receipt
```

This single tool demonstrates the whole toolkit: a **clear description** (so the model calls it correctly), a **validated schema** (`gt=0` blocks negative refunds), **recoverable errors** via `ToolException` (over-limit refunds become a message, not a crash), and **content/artifact** separation (the model sees a sentence; your audit log gets a structured record).

---

## 🌍 Real-World Connection

In a support copilot, tools *are* the product surface: `lookup_order`, `check_warranty`, `issue_refund`, `escalate_to_human`. The team's hardest, most iterated-on artifact isn't the agent prompt — it's the **tool descriptions and schemas**, because that's what determines whether the model picks `escalate_to_human` instead of wrongly auto-refunding. Injected args keep the `customer_id` authoritative (from the authenticated session, never model-supplied), and `ToolException` turns "ineligible order" into a graceful "I can't refund that because…" instead of a 500. When something misbehaves, the fix is almost always *"sharpen the schema/description"* — not *"add another tool."*

---

## ✅ Best Practices
- **Write the docstring for the model, not for humans.** State *what it does* and *when to use it*. One crisp sentence beats a paragraph.
- **Always add type hints**, and use **Pydantic `Field(description=...)`** for any non-obvious argument.
- **Validate with constraints** (`ge`, `le`, `gt`, enums, regex). Reject bad args *before* side effects.
- **Use `ToolException` for recoverable errors** so the model can self-correct; let real bugs propagate.
- **Inject `user_id`, connections, and state** — never let the model supply identity or credentials.
- **Return artifacts** for large/binary payloads to keep the context window small and cheap.
- **Make I/O tools `async`** so agents can parallelize them.

## ❌ Anti-Patterns
- ❌ **No / vague docstring** (`"""does stuff"""`). The model is now guessing whether to call it.
- ❌ **Untyped arguments.** Breaks schema generation and validation.
- ❌ **`except: pass` inside the tool.** A silently-swallowed error makes the model think it succeeded; it then reasons over garbage.
- ❌ **Returning a 10,000-row dump as content.** Blows the context window and the bill — use an artifact + a summary.
- ❌ **Putting `user_id`/`api_key` in the model-facing schema.** Invites spoofing and hallucination; inject them instead.
- ❌ **One mega-tool with a `mode: str` switch.** Models route better to *several* small, single-purpose tools.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model never calls the tool | Weak/missing description; name unclear | Rewrite the docstring to say *what + when*; rename to a clear `verb_noun` |
| Provider rejects the tool schema | Missing type hints, or spaces/special chars in the name | Add type hints; use `snake_case` names |
| Model passes wrong/garbage args | No validation; ambiguous arg names | Add a Pydantic `args_schema` with constraints and `Field(description=...)` |
| Whole run crashes on a bad input | Tool raised an unhandled exception | Raise `ToolException` for recoverable cases; set `handle_tool_errors` on the tool node |
| Context window blows up / costs spike | Returning huge payloads as content | Use `response_format="content_and_artifact"`; return a short summary + artifact |
| `RuntimeError`/"coroutine never awaited" | Calling an async tool with `.invoke` | Use `.ainvoke`, or define a sync path too |
| Model tries to fill `user_id` itself | Sensitive arg is in the visible schema | Mark it `InjectedToolArg`/use `ToolRuntime` so it's hidden and injected |

---

## 🛠️ Exercise / Mini-Challenge

1. Build a `convert_currency(amount: float, from_currency: str, to_currency: str)` tool with a Pydantic schema. Add constraints: `amount` must be `> 0`; currency codes must be 3-letter uppercase (hint: `Field(pattern=r"^[A-Z]{3}$")`).
2. Raise a `ToolException` if a currency isn't in a small supported set, telling the model which codes are valid.
3. Bind it to a model and ask *"Convert 100 dollars to euros"* and *"Convert -5 USD to JPY"*. Observe how the second is rejected by validation **before** your body runs.
4. **Stretch:** convert it to an `async` tool that "calls" a fake rates API with `asyncio.sleep(0.2)`, and add an injected `request_id: Annotated[str, InjectedToolArg]` you log but the model can't set.

<details>
<summary>💡 Solution sketch</summary>

```python
from pydantic import BaseModel, Field
from langchain_core.tools import tool, ToolException

RATES = {("USD", "EUR"): 0.92, ("USD", "JPY"): 157.0}

class FxInput(BaseModel):
    """Convert an amount between two ISO currency codes."""
    amount: float = Field(gt=0, description="Amount to convert; must be positive.")
    from_currency: str = Field(pattern=r"^[A-Z]{3}$", description="3-letter source code, e.g. USD.")
    to_currency: str = Field(pattern=r"^[A-Z]{3}$", description="3-letter target code, e.g. EUR.")

@tool(args_schema=FxInput)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert money between two currencies using current rates."""
    rate = RATES.get((from_currency, to_currency))
    if rate is None:
        raise ToolException(f"No rate for {from_currency}->{to_currency}. Supported: {list(RATES)}")
    return f"{amount} {from_currency} = {amount * rate:.2f} {to_currency}"
```
Asking "Convert -5 USD to JPY" trips the `gt=0` constraint — the validation error is returned to the model *without* your function body ever executing. That's the schema doing your input-guarding for free.
</details>

---

## 🎯 Key Takeaways
- A tool is **(callable, schema)**. The model sees only the **name, docstring, and typed signature** — so those *are* your API.
- **`@tool`** is the fast path; **`StructuredTool` + Pydantic `args_schema`** is the control path with **free input validation**.
- Return **content** for the model and **artifacts** for your app to keep context small and cheap.
- Use **`ToolException`** for recoverable errors so failures *teach* the model; let genuine bugs propagate.
- **Inject** identity/state/connections (`InjectedToolArg`/`InjectedState`/`ToolRuntime`) — the model must never supply them.

## 🔗 Related Topics
- ← [01 · Tool Calling](./01-tool-calling-and-function-calling.md) — how these tools get invoked.
- → [03 · Toolkits](./03-toolkits.md) — bundling related tools.
- → [06 · ReAct Agents](./06-react-agents.md) — `ToolNode`, `handle_tool_errors` in context.
- ↔ [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md) — Pydantic schemas reused for outputs.
- → [05 · Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md) — gating dangerous tools behind approval.

## 📚 Interview Notes / Further Reading
- **Q: Why do docstrings and type hints matter so much?** *They are compiled into the JSON schema the model sees. The model has no access to the function body, so the description and typed signature are the entire basis for whether and how it calls the tool.*
- **Q: How do you stop a tool from crashing the whole agent on bad input?** *Validate inputs with a Pydantic `args_schema`, and raise `ToolException` for recoverable failures so the error returns as a `ToolMessage` the model can react to. Configure `handle_tool_errors` on the tool node.*
- **Q: What are content vs. artifact returns?** *Content is the string the model reads; an artifact is structured/large data kept in your app or graph state and hidden from the model — set `response_format="content_and_artifact"` and return `(content, artifact)`.*
- **Q: How do you pass data to a tool without exposing it to the model?** *Mark the parameter as injected (`InjectedToolArg`, `InjectedState`, or use `ToolRuntime` in v1.0). It's stripped from the model-facing schema and supplied at runtime.*
- Official docs: [LangChain — Tools](https://python.langchain.com/docs/concepts/tools/), [How to create tools](https://python.langchain.com/docs/how_to/custom_tools/), [Tool error handling](https://python.langchain.com/docs/how_to/tools_error/).
