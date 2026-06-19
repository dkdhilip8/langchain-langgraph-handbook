# 📕 Error Reference

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** troubleshooting · **Prerequisites:** [debugging-guide.md](./debugging-guide.md)
> **You'll be able to:** look up a concrete exception or error message and jump straight to cause + fix.

A lookup table of the **exceptions and provider errors** you'll actually hit, grouped by area. For silent misbehavior (no exception), use [common-pitfalls.md](./common-pitfalls.md); for the debugging method, see [debugging-guide.md](./debugging-guide.md).

```mermaid
flowchart TD
    E["Exception / message"] --> A{Which area?}
    A --> LG["LangGraph state/loops"]
    A --> MD["Model / provider"]
    A --> TL["Tools / parsing"]
    A --> CFG["Config / imports"]
    classDef k fill:#f8d7da,stroke:#c62828,color:#000
    class LG,MD,TL,CFG k
```
*Notice: identify the area first, then scan that section's table.*

---

## 🕸️ LangGraph: State & Loops

| Error | Cause | Fix |
|---|---|---|
| `GraphRecursionError: Recursion limit of 25 reached without hitting a stop condition` | Graph/agent loops without reaching `END` | Fix the routing so a branch leads to `END`; add a step counter; only then raise `recursion_limit` |
| `InvalidUpdateError: At key 'x': Can receive only one value per step` | Two parallel nodes write the same key with no reducer | Add a reducer to that key (`Annotated[list, operator.add]`, `add_messages`, or custom) |
| `InvalidUpdateError: Expected dict, got ...` | A node returned the wrong type (not a state-shaped dict / `Command`) | Return `{"key": value}` matching the state schema, or a `Command(update=...)` |
| `ValueError: Checkpointer requires ... thread_id` / state not persisting | Used checkpointed features without a `thread_id` | Pass `config={"configurable": {"thread_id": "..."}}` |
| `interrupt` doesn't pause / resume fails | No checkpointer compiled in | `compile(checkpointer=MemorySaver())`; resume with `Command(resume=value)` |
| Resume restarts the node | Passed new input instead of `None` | `graph.invoke(None, config)` to continue from checkpoint |
| `KeyError` for a node name in conditional edges | Router returned a value not in the `path_map` | Make the router's return values match the `path_map` keys (and include `END`) |

```python
# GraphRecursionError — diagnose with stream_mode="updates" to see the cycle:
for chunk in graph.stream(inp, config, stream_mode="updates"):
    print(chunk)        # which node fires repeatedly?

# Fix the real cause (missing exit), not the symptom:
def route(state):
    if state.get("steps", 0) > 12:
        return END
    return "tools" if state["messages"][-1].tool_calls else END
```
See [common-pitfalls #2, #6](./common-pitfalls.md) and [langgraph-cheatsheet](../cheatsheets/langgraph-cheatsheet.md).

---

## 🤖 Model / Provider Errors

| Error / message | Cause | Fix |
|---|---|---|
| `context_length_exceeded` / "maximum context length is N tokens" | Prompt + history + context too big | Trim/summarize history (`trim_messages`), retrieve fewer/smaller chunks, use a larger-context model |
| `max_tokens` truncated output (stop_reason `length`/`max_tokens`) | Output cut off by the token cap | Raise `max_tokens`; ask for shorter output; stream and detect early stop |
| `RateLimitError` / HTTP `429` | Too many requests/tokens per minute | `.with_retry(wait_exponential_jitter=True)`; lower `max_concurrency`; request quota increase |
| `APITimeoutError` / read timeout | Slow response / network | Raise `timeout`; add retry; stream to fail faster |
| `APIConnectionError` | Network / DNS / proxy | Check connectivity, proxy/firewall, base URL |
| `AuthenticationError` / `401` / "invalid api key" | Missing/wrong key, not loaded | `load_dotenv()`; verify `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` env var is set & correct |
| `PermissionDeniedError` / `403` | Key lacks access to that model | Use a model your account/org is entitled to |
| `NotFoundError` / "model not found" | Wrong/retired model ID | Use a current model ID available in your account |
| `BadRequestError` / `400` | Malformed request (e.g. bad message order, empty content) | Check message sequence (system→human→ai→tool), non-empty content |
| `overloaded_error` / `529` (Anthropic) | Provider temporarily overloaded | Retry with backoff; add a fallback model |
| `content_filter` / refusal | Safety filter or refusal | Rephrase prompt; handle refusal path; check provider policy |

```python
# Rate limits / transient errors — retry then degrade:
robust = (
    model.with_retry(stop_after_attempt=4, wait_exponential_jitter=True)
         .with_fallbacks([cheaper_model])
)
```

```python
# Context length — trim history before it overflows:
from langchain_core.messages import trim_messages
trimmed = trim_messages(messages, max_tokens=8000, token_counter=model, strategy="last")
```
See [04-cost-optimization](../11-production/04-cost-optimization.md) and [lcel-cheatsheet](../cheatsheets/lcel-cheatsheet.md).

---

## 🛠️ Tools & Output Parsing

| Error | Cause | Fix |
|---|---|---|
| `OutputParserException: Could not parse output` | Model returned non-conforming text (prose/markdown around JSON) | Prefer `with_structured_output`; if parsing, add `OutputFixingParser`/retry; lower temperature |
| `ValidationError` (Pydantic) on structured output | Model output violates the schema | Use `include_raw=True` and handle `parsing_error`; tighten `Field` descriptions |
| `ToolException` / tool raised | The tool function itself errored | Add error handling in the tool; `ToolNode(..., handle_tool_errors=True)` |
| "tool_call_id ... not found" / message-order error | A tool call wasn't answered with a matching `ToolMessage` | Append one `ToolMessage(tool_call_id=call["id"])` per tool call before the next model turn |
| Model emits invalid tool args | Weak arg schema / ambiguous docstring | Use Pydantic `args_schema` with typed fields + `Field(description=...)` |
| `KeyError: 'context'` (or any var) in a chain | Prompt template variable missing from input | Provide all `{vars}` in the input dict, or `.partial()` constants; escape literals as `{{ }}` |

```python
# OutputParserException — robust structured output instead of brittle parsing:
res = model.with_structured_output(MySchema, include_raw=True).invoke(text)
if res["parsing_error"]:
    ...   # retry / fallback
obj = res["parsed"]

# Tool errors handled gracefully in the loop:
from langgraph.prebuilt import ToolNode
tools_node = ToolNode(tools, handle_tool_errors=True)   # returns error as ToolMessage
```
See [common-pitfalls #14–20](./common-pitfalls.md) and [agents-cheatsheet](../cheatsheets/agents-cheatsheet.md).

---

## 📦 Config, Imports & Deprecation

| Error / warning | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'langchain_openai'` | Provider package not installed | `pip install langchain-openai` (each provider is a separate package) |
| `ImportError: cannot import name 'ChatOpenAI' from 'langchain.chat_models'` | Old import path | `from langchain_openai import ChatOpenAI` |
| `LangChainDeprecationWarning: LLMChain ... deprecated` | Legacy chain class | Use LCEL: `prompt | model | StrOutputParser()` |
| `LangChainDeprecationWarning: ConversationChain / memory deprecated` | Legacy memory | Use LangGraph checkpointer for memory |
| `ImportError` for `initialize_agent` / `AgentExecutor` paths | Legacy agent API | Use `create_react_agent` / `StateGraph` |
| `ValidationError: ... api_key` at model construction | Key not in env when the client is built | `load_dotenv()` **before** constructing the model; or pass `api_key=` explicitly |
| `pydantic` v1/v2 mismatch errors | Mixing pydantic v1 models with v2 stack | Use `from pydantic import BaseModel` (v2); avoid `langchain_core.pydantic_v1` in new code |

```python
# ❌ legacy → ✅ modern
# from langchain.chat_models import ChatOpenAI        # old
from langchain_openai import ChatOpenAI                # new
# from langchain.chains import LLMChain                # old
chain = prompt | model | StrOutputParser()             # new
```
See [common-pitfalls #24–25](./common-pitfalls.md) and [00-foundations/06-environment-setup](../00-foundations/06-environment-setup.md).

---

## 🧩 How to Use This Reference

```mermaid
flowchart LR
    M["Read the FULL message"] --> N["Note the exception class<br/>+ the key phrase"]
    N --> T["Find it in the matching table"]
    T --> F["Apply the fix"]
    F --> V["Reproduce at temperature=0<br/>to confirm it's resolved"]
    classDef k fill:#d4f4dd,stroke:#2e7d32,color:#000
    class M,N,T,F,V k
```
*Notice: the **exception class** (e.g. `InvalidUpdateError`, `RateLimitError`) plus one key phrase is usually enough to land on the right row.*

> 💡 Provider SDK errors (e.g. `anthropic.RateLimitError`, `openai.AuthenticationError`) propagate through LangChain mostly unchanged — search this page by the **HTTP status** (`401`, `429`, `400`, `529`) or the class name.

---

## 🎯 Key Takeaways
- **LangGraph:** `GraphRecursionError` = missing exit; `InvalidUpdateError` = missing reducer; no memory/HITL = missing checkpointer.
- **Provider:** `429`→retry+backoff, `401`→key/env, `context_length_exceeded`→trim/retrieve less, `length` stop→raise `max_tokens`.
- **Parsing:** `OutputParserException`/`ValidationError` → use `with_structured_output(..., include_raw=True)`.
- **Imports:** `ModuleNotFound`/deprecation → provider packages + LCEL/LangGraph, not legacy chains.

## 🔗 Related Topics
- [common-pitfalls.md](./common-pitfalls.md) · [debugging-guide.md](./debugging-guide.md)
- [cheatsheets](../cheatsheets/) · [11-production](../11-production/) · [00-foundations](../00-foundations/)
