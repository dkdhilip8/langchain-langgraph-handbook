# Tool Calling & Function Calling

> **Level:** 🟢 Beginner
> **Section:** 03-tools-and-agents · **Prerequisites:** [01 · Chat Models](../01-langchain-core/02-chat-models.md), [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md)
> **You'll be able to:** explain the tool-calling protocol end-to-end and hand-write the model→tool→model execution loop.

## 📌 What You'll Learn
- What "tool calling" / "function calling" actually *is* — and why the two terms mean the same thing.
- The four-beat protocol: **model requests → app executes → result returned as a `ToolMessage` → model continues**.
- How to attach tools to a model with `bind_tools`, and what a tool-call object looks like on the wire.
- **Parallel tool calls**, forcing tools with `tool_choice`, and streaming partial tool calls.
- The manual tool-calling loop, written out by hand, so the "magic" in an agent stops being magic.

---

## 🧠 Intuition First (Why This Exists)

A language model is a function: text in, text out. That is its entire universe. It cannot read a file, hit an API, or even reliably multiply two large numbers — it can only *predict the next token*. Ask "What's the weather in Paris right now?" and the honest answer is that the model has no idea; its training data is frozen and it has no live connection to anything.

So how do production assistants answer that question? They don't make the model *do* the work. They let the model **ask for** the work to be done.

> 🧠 **The core analogy.** Think of the model as a brilliant analyst locked in a windowless room with a phone. It can't look outside, but it can pick up the phone and say *"Please call `get_weather` with `city='Paris'` and read me the answer."* You — the application — are the assistant outside the room who actually dials, gets the number, and reads it back through the door. The model then continues its sentence as if it had known all along.

That phone call is **tool calling**. The model emits a *structured request* ("call this function with these arguments"), your code runs the real function, and you hand the result back. The model never executes anything itself — it just decides *what* to call and *with what arguments*, then *interprets the result*.

**Life before tool calling** was brittle prompt-hacking: "Reply ONLY with JSON like `{action: ..., input: ...}` and I'll parse it." Models drifted off-format constantly, and you wrote fragile regex to recover. Modern models are **fine-tuned for tool calling** — the provider exposes a first-class API where you describe tools as schemas and the model returns clean, validated, structured calls. This single capability is the foundation of *every* agent.

> 📛 **"Function calling" vs "tool calling" — same idea, different label.** OpenAI originally shipped this as **function calling**. Anthropic and the broader ecosystem call it **tool calling**. LangChain uses **tool calling** as the umbrella term and treats the words as interchangeable. There is no technical difference for your purposes — a "tool" is just "a function plus a description the model can read." Wherever you see one term, mentally substitute the other.

---

## 🏗️ Mental Model

```mermaid
flowchart LR
    subgraph Box["🧠 Model (in the box)"]
        D["Decide: do I need a tool?<br/>If so, which + what args?"]
    end
    subgraph App["🖥️ Your Application (the loop)"]
        E["Execute the real function"]
        R["Wrap result as ToolMessage"]
    end
    W["🌍 Real world<br/>APIs · DBs · code · files"]

    U["User message"] --> D
    D -- "tool call: get_weather(city='Paris')" --> E
    E --> W
    W -- "raw result" --> E
    E --> R
    R -- "ToolMessage back into context" --> D
    D -- "no more tools needed" --> A["Final natural-language answer"]

    classDef model fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef app fill:#dcfce7,stroke:#15803d,color:#000
    classDef world fill:#fef3c7,stroke:#b45309,color:#000
    class D model
    class E,R app
    class W world
```
*Notice the split of responsibilities: the **model decides** but never acts; **your app acts** but never decides. The loop closes when the model produces a normal answer instead of another tool call. An **[agent](./04-agents.md)** is literally this loop, automated.*

The mental shift: tool calling is a **conversation about actions**, carried inside the normal message list. A tool request is just a special kind of `AIMessage`; a tool result is just a special kind of message (`ToolMessage`) appended to the history. The model "sees" tool results the same way it sees user turns — as more context to reason over.

---

## ⚙️ How It Works — The Protocol

There are **four beats** to a single round of tool calling:

1. **Bind & ask.** You attach tool *schemas* to the model (`bind_tools`) and send the conversation. The schemas tell the model what tools exist, what they do, and what arguments they take.
2. **Model requests.** Instead of (or in addition to) text, the model returns an `AIMessage` whose `.tool_calls` list contains one or more structured requests: `{name, args, id}`.
3. **App executes.** Your code looks at each tool call, runs the matching real function with `args`, and captures the output.
4. **Return & continue.** You wrap each output in a `ToolMessage` (tagged with the matching `tool_call_id`), append it to the history, and call the model again. Now it can use the results to answer — or request *more* tools.

### Sequence diagram — one full round

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant App as App (LangChain)
    participant M as Model (LLM)
    participant T as Tool (get_weather)

    U->>App: "What's the weather in Paris?"
    App->>M: messages + bound tool schemas
    Note over M: Model decides it needs live data
    M-->>App: AIMessage(tool_calls=[{name:"get_weather",<br/>args:{city:"Paris"}, id:"call_1"}])
    App->>T: get_weather.invoke({city:"Paris"})
    T-->>App: "Paris: 18°C, light rain"
    App->>M: append ToolMessage(content="Paris: 18°C...",<br/>tool_call_id="call_1") + history
    Note over M: Now it has the fact
    M-->>App: AIMessage("It's 18°C and lightly raining in Paris.")
    App-->>U: "It's 18°C and lightly raining in Paris."
```
*Notice step 3: the model **stops mid-task** and hands control back. Nothing runs until your app runs it. Notice step 6: the `tool_call_id` is the thread that ties the result to the request — with parallel calls this is how the model knows which answer is which.*

### Anatomy of a tool call on the wire

When the model decides to use a tool, you get an `AIMessage` with an empty (or partial) `.content` and a populated `.tool_calls`:

```python
# What model_with_tools.invoke(...) returns when it wants a tool:
AIMessage(
    content="",                       # often empty when the turn is "just a tool call"
    tool_calls=[
        {
            "name": "get_weather",    # which tool to run
            "args": {"city": "Paris"},# arguments, already parsed into a dict
            "id": "call_abc123",      # unique id — pair the result back to THIS call
            "type": "tool_call",
        }
    ],
)
```

And the result you send back is a `ToolMessage`:

```python
ToolMessage(
    content="Paris: 18°C, light rain",  # what the tool returned (as a string)
    tool_call_id="call_abc123",          # MUST match the call's id
)
```

> 🧠 **The `tool_call_id` is load-bearing.** It is the only thing linking a result to its request. Get it wrong (or omit it) and providers will reject the request or the model will misattribute results — especially when several tools ran in parallel.

---

## 💻 Code Examples

### 1. Minimal — bind a tool and see the call

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

# A "tool" is just a function + a description. The @tool decorator turns a
# plain function into something the model can be told about. (Full details
# on defining tools live in 02-tools.md — here we only care about CALLING.)
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    # In real life this hits a weather API. We fake it to stay runnable.
    return f"{city}: 18°C, light rain"

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# bind_tools attaches the tool SCHEMAS to the model. It returns a NEW runnable;
# it does NOT mutate `model`. The model can now choose to call get_weather.
model_with_tools = model.bind_tools([get_weather])

ai_msg = model_with_tools.invoke("What's the weather in Paris?")

print(ai_msg.content)      # often "" — the model chose to call a tool, not talk
print(ai_msg.tool_calls)   # the structured request(s)
# -> [{'name': 'get_weather', 'args': {'city': 'Paris'}, 'id': 'call_...', 'type': 'tool_call'}]
```

Two things to internalize: `bind_tools` returns a **new** runnable (functional style — your base `model` is untouched), and the model **chose** to call the tool — it could also have just answered if the question hadn't needed one.

### 2. The manual tool-calling loop — written out by hand

This is the single most important snippet in the section. An agent is *this loop, automated*. Understand it once and agents stop being mysterious.

```python
from langchain_core.messages import HumanMessage, ToolMessage

# Keep a registry so we can look up the real function by the name the model uses.
tools_by_name = {"get_weather": get_weather}

# 1) Seed the conversation.
messages = [HumanMessage("What's the weather in Paris and in Tokyo?")]

# 2) Ask the model. With two cities, a capable model emits TWO tool calls.
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)  # the AIMessage carries the tool_calls — keep it in history!

# 3) Execute every tool the model requested, in order, and collect results.
for call in ai_msg.tool_calls:
    fn = tools_by_name[call["name"]]      # look up the real function
    result = fn.invoke(call["args"])      # run it with the model's arguments
    # Wrap the result, tagged with the SAME id so the model can match it up.
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

# 4) Call the model again — now it has the tool results and can answer.
final = model_with_tools.invoke(messages)
print(final.content)
# -> "It's 18°C with light rain in Paris and 22°C and clear in Tokyo."
```

> 🐛 **The #1 beginner bug:** forgetting `messages.append(ai_msg)`. If you drop the `AIMessage` that *contains* the tool calls, the follow-up `ToolMessage` references an `id` the model never saw — and the provider errors with something like *"tool_call_id … has no corresponding tool_calls."* The history must read: `Human → AI(tool_calls) → Tool(result) → Tool(result) → AI(answer)`.

#### A cleaner execution helper

`fn.invoke(call["args"])` returns a raw value; passing the **whole** tool-call dict instead lets LangChain build a correctly-tagged `ToolMessage` for you — less boilerplate, fewer id mistakes:

```python
# Passing the full tool-call dict makes the tool return a ready-made ToolMessage,
# already stamped with the right tool_call_id. Prefer this.
for call in ai_msg.tool_calls:
    fn = tools_by_name[call["name"]]
    tool_message = fn.invoke(call)        # returns a ToolMessage, not a raw string
    messages.append(tool_message)
```

### 3. Parallel tool calls

When a request needs several *independent* lookups, capable models emit **multiple** tool calls in a single `AIMessage` — so you can run them concurrently instead of in slow serial round-trips.

```mermaid
sequenceDiagram
    autonumber
    participant M as Model
    participant T1 as get_weather("Paris")
    participant T2 as get_weather("Tokyo")

    Note over M: One question, two independent lookups
    par Parallel tool calls (one AIMessage)
        M-->>T1: call_1
        M-->>T2: call_2
    end
    par Execute concurrently
        T1-->>M: ToolMessage(call_1)
        T2-->>M: ToolMessage(call_2)
    end
    Note over M: Combines both results into one answer
```
*Notice both calls arrive in a **single** `AIMessage.tool_calls` list. They are independent, so you can `asyncio.gather` them — latency is one round-trip, not two.*

```python
ai_msg = model_with_tools.invoke("Weather in Paris and Tokyo?")
print(len(ai_msg.tool_calls))   # -> 2 (one per city)
# [{'name': 'get_weather', 'args': {'city': 'Paris'}, 'id': 'call_1', ...},
#  {'name': 'get_weather', 'args': {'city': 'Tokyo'}, 'id': 'call_2', ...}]
```

Running them concurrently with async (real tools usually do I/O, so this matters):

```python
import asyncio

async def run_calls_concurrently(ai_msg):
    # Kick off every tool at once; await them together. With network-bound tools
    # this turns N sequential round-trips into ~1 round-trip of wall-clock time.
    coros = [tools_by_name[c["name"]].ainvoke(c) for c in ai_msg.tool_calls]
    return await asyncio.gather(*coros)   # list[ToolMessage]

tool_messages = asyncio.run(run_calls_concurrently(ai_msg))
```

**Disabling** parallel calls (some providers, e.g. OpenAI/Anthropic, let you force one-at-a-time — useful when tools have side effects that must be ordered):

```python
# Force the model to request at most one tool per turn.
model_serial = model.bind_tools([get_weather], parallel_tool_calls=False)
```

### 4. `tool_choice` — steering or forcing the decision

By default the model decides freely whether and which tool to call (`"auto"`). Sometimes you want to **force** a tool — e.g., you're using a single tool purely to extract structured data and a plain-text answer is never acceptable.

```python
# Force the model to call SOME tool (it may pick which):
m_any = model.bind_tools([get_weather], tool_choice="any")   # OpenAI calls this "required"

# Force a SPECIFIC tool by name:
m_one = model.bind_tools([get_weather], tool_choice="get_weather")

# Default behavior (the model decides) — equivalent to omitting the argument:
m_auto = model.bind_tools([get_weather], tool_choice="auto")
```

| `tool_choice` | Meaning | Use when |
|---|---|---|
| `"auto"` (default) | Model decides: maybe a tool, maybe plain text | Normal agents — let it reason |
| `"any"` / `"required"` | Model **must** call *some* tool | You always need a structured action |
| `"<tool_name>"` | Model **must** call *that* tool | Single-tool extraction; deterministic step |
| `"none"` | Model may **not** call tools this turn | Force a plain-text summary at the end |

> 🧠 **Forcing a single tool is the engine behind `with_structured_output`.** That convenience method (see [Structured Outputs](../01-langchain-core/05-structured-outputs.md)) is, under the hood, often *"bind one tool whose schema is your Pydantic model, force it with `tool_choice`, and return the parsed args."* Tool calling and structured output are the same machinery wearing different hats.

### 5. Streaming tool calls

When you stream, tool calls arrive *progressively* as `tool_call_chunks` (the args JSON shows up token-by-token). Accumulate chunks to rebuild the complete call:

```python
gathered = None
for chunk in model_with_tools.stream("Weather in Paris?"):
    # Add chunks together; LangChain merges the partial tool-call fragments.
    gathered = chunk if gathered is None else gathered + chunk

print(gathered.tool_calls)   # fully assembled once the stream completes
# -> [{'name': 'get_weather', 'args': {'city': 'Paris'}, 'id': 'call_...'}]
```

> 🐛 Don't try to `json.loads` a *partial* `args` string mid-stream — it's incomplete and will raise. Accumulate first, parse once.

---

## 🌍 Real-World Connection

Every assistant you've used that does something beyond chatting runs this loop. A travel bot that says "I found 3 flights" called a `search_flights` tool. A coding copilot that edits your file called a `write_file` tool. A customer-support agent that issues a refund called `process_refund(order_id=...)` — and a well-built one **forced human approval** before executing it (see [Human-in-the-Loop](../05-reasoning-patterns/05-human-in-the-loop.md)).

At scale, the patterns here become operational concerns: parallel calls cut p95 latency; `tool_choice` enforces deterministic steps in a pipeline; and the `tool_call_id` bookkeeping is exactly what your tracing system ([LangSmith](../10-observability-and-evaluation/01-langsmith.md)) uses to render the "the agent called X, got Y" timeline you debug with.

---

## ✅ Best Practices
- **Always append the `AIMessage` *and* the `ToolMessage`(s)** to history, in order. The conversation must stay internally consistent or the next call fails.
- **Match `tool_call_id` exactly.** Prefer `tool.invoke(call_dict)` so LangChain stamps the id for you.
- **Run independent tool calls concurrently** (`asyncio.gather`) — most real tools are I/O-bound.
- **Reach for `tool_choice="any"` / a specific tool** when a plain-text answer is never valid (extraction, forced routing).
- **Keep the tool list short and distinct.** A model picks better from 5 sharp tools than 30 overlapping ones (see [Tools › pitfalls](./02-tools.md)).
- **Loop with a cap.** When you build this yourself, bound the number of rounds so a confused model can't spin forever (this is exactly what executors do — [05](./05-agent-executors.md)).

## ❌ Anti-Patterns
- ❌ **Hand-rolling JSON prompting** ("reply ONLY as `{action, input}`") when the model supports native tool calling. You're reinventing a fragile version of a solved problem.
- ❌ **Executing tool calls the model didn't actually request.** Iterate `ai_msg.tool_calls`; never assume a fixed tool ran.
- ❌ **Blindly trusting `args`.** The model *generates* them — they can be malformed or malicious. Validate (Pydantic schemas do this for you — see [02](./02-tools.md)) before touching a database or shell.
- ❌ **Calling the model only once** and treating the first `tool_calls` response as the final answer. You must feed results back for a real answer.
- ❌ **Looping with no limit.** A model that keeps re-calling the same failing tool will burn tokens until your budget alarm fires.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Provider error: `tool_call_id ... has no corresponding tool_calls` | You appended a `ToolMessage` without first appending the `AIMessage` that requested it | Append the full `AIMessage`, then each `ToolMessage`, in order |
| `ai_msg.tool_calls` is always empty | Tools never bound, or the query didn't actually need a tool | Confirm you used `model.bind_tools([...])` (the returned runnable!), and test with a query that clearly needs the tool |
| Model answers from "knowledge" instead of calling the tool | Weak tool description, or model thinks it already knows | Improve the tool's docstring ([02](./02-tools.md)); or force it with `tool_choice` |
| `KeyError` looking up the tool to run | Registry keyed differently than the tool's actual `.name` | Build the map from `tool.name`, not a hard-coded string |
| Parallel results attributed to the wrong call | Reused/blank `tool_call_id`s | Always carry through each call's own `id`; prefer `tool.invoke(call_dict)` |
| `JSONDecodeError` while streaming | Parsing a partial `args` fragment | Accumulate `tool_call_chunks` first, parse once at the end |

---

## 🛠️ Exercise / Mini-Challenge

**Goal:** prove you understand the loop by writing it without an agent framework.

1. Define two tools — `add(a: float, b: float)` and `multiply(a: float, b: float)` — with `@tool`.
2. Bind both to a model and ask: *"What is (12 + 7) multiplied by 3?"*
3. Implement the manual loop **as a `while` loop** that keeps going *as long as the latest `AIMessage` has `tool_calls`*, executing each call and appending `ToolMessage`s, until the model returns a plain-text answer. Cap it at 5 iterations.
4. Print the running message list after each round so you can watch the conversation grow.

<details>
<summary>💡 Solution sketch</summary>

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

tools = [add, multiply]
registry = {t.name: t for t in tools}
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools(tools)

messages = [HumanMessage("What is (12 + 7) multiplied by 3?")]

for step in range(5):                      # hard cap = no infinite loops
    ai = model.invoke(messages)
    messages.append(ai)
    if not ai.tool_calls:                  # plain text => we're done
        print("FINAL:", ai.content)
        break
    for call in ai.tool_calls:
        messages.append(registry[call["name"]].invoke(call))  # auto-tagged ToolMessage
    print(f"after round {step}: {len(messages)} messages")
```
The model will typically call `add(12, 7)` → 19, then `multiply(19, 3)` → 57, then answer "57". This `while`-with-a-cap *is* the agent loop — you've now built the heart of [04 · Agents](./04-agents.md) by hand.
</details>

---

## 🎯 Key Takeaways
- **Tool calling = function calling.** Same mechanism, different vendor vocabulary. A "tool" is a function plus a model-readable description.
- The protocol is a **four-beat loop**: bind & ask → model requests (`AIMessage.tool_calls`) → app executes → return as `ToolMessage` → model continues.
- The model **decides**; your app **acts**. The `tool_call_id` ties each result to its request — critical for **parallel** calls.
- `tool_choice` lets you steer (`"auto"`) or force (`"any"`/specific) the decision; forcing one tool underpins structured output.
- An **[agent](./04-agents.md) is simply this loop automated** with a stopping condition. Build it by hand once and the rest of this section is downhill.

## 🔗 Related Topics
- → [02 · Tools](./02-tools.md) — define the functions you bind here (schemas, errors, async).
- → [04 · Agents](./04-agents.md) — automate this loop.
- → [06 · ReAct Agents](./06-react-agents.md) — the prebuilt that runs the loop for you.
- ← [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md) — built on the very same tool-calling machinery.
- ← [01 · Chat Models](../01-langchain-core/02-chat-models.md) — messages, `AIMessage`, `.invoke`/`.stream`.

## 📚 Interview Notes / Further Reading
- **Q: What's the difference between function calling and tool calling?** *None of substance — different vendor names for the same capability: the model emits a structured request to invoke a named function with arguments; the app executes it and returns the result. LangChain uses "tool calling" as the umbrella term.*
- **Q: Does the model execute the tool?** *No. It only emits the request. Your application runs the function and returns the output as a `ToolMessage`. This separation is what makes tools safe to gate, mock, and audit.*
- **Q: Why does a `ToolMessage` need a `tool_call_id`?** *To pair a result with the specific request that produced it — essential when multiple tools are called in parallel, and required by providers for a valid message sequence.*
- **Q: How do parallel tool calls work?** *A single `AIMessage` can contain multiple independent tool calls; you execute them (ideally concurrently) and append one `ToolMessage` per call before the next model turn.*
- Official docs: [LangChain — Tool calling](https://python.langchain.com/docs/concepts/tool_calling/), [How to use chat models to call tools](https://python.langchain.com/docs/how_to/tool_calling/).
