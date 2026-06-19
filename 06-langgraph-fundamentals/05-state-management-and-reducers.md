# State Management & Reducers

> **Level:** 🟡 Intermediate
> **Section:** 06-langgraph-fundamentals · **Prerequisites:** [State Graphs](./01-state-graphs.md), [Nodes](./02-nodes.md), [Edges](./03-edges.md)
> **You'll be able to:** design state correctly — understand channels and the default overwrite behavior, use and write **reducers** (`add_messages`, `operator.add`, custom), avoid concurrent-write conflicts in parallel branches, and choose between `TypedDict`, Pydantic, and dataclass state with input/output schema separation.

## 📌 What You'll Learn
- State as **channels**: how each key in the schema is an independent slot with its own merge rule.
- The **default behavior** (overwrite) vs. a **reducer** (a custom merge function).
- The two reducers you'll use constantly: **`add_messages`** and **`operator.add`**.
- How to **write a custom reducer** and the rules it must obey.
- Why **parallel branches** can cause **concurrent-write conflicts** — and how reducers fix them.
- Choosing a state type: **`TypedDict` vs Pydantic vs dataclass**.
- **Input/output schema separation** and private channels.

## 🧠 Intuition First (Why This Exists)

You've seen reducers in passing since [lesson 01](./01-state-graphs.md). Now we make them the main character — because **reducers are the subtlest and most consequential concept in LangGraph**, and the source of most "why is my state weird?" bugs.

Here's the problem they solve. A node returns a *partial update* — say `{"messages": [new_msg]}`. But what should the framework *do* with that update? Two reasonable answers:

- **Replace** the old value with the new one (overwrite). Good for a scalar like `turn_count` — the new count *is* the value.
- **Combine** the new value with the old one (merge). Essential for `messages` — you want to *append* the new message to the conversation, not throw away the history.

There's no single right answer; it depends on the channel. So LangGraph lets you specify, **per channel**, *how updates merge*. That merge function is a **reducer**.

> 🧠 **Analogy — an inbox vs. a whiteboard.** Some state channels are like an **inbox**: every new message is *added* to the pile; you never want to lose the old ones. That's an *appending* reducer (`add_messages`). Other channels are like a **single whiteboard cell**: when you write a new value, it *replaces* whatever was there. That's the *overwrite* (default) behavior. A reducer is simply your declaration, per channel, of which kind of slot it is — an inbox you append to, a whiteboard you overwrite, or something fancier (a set you union, counters you sum, a dict you deep-merge).

**Why this is load-bearing.** Reducers do two critical jobs. (1) They let nodes return tiny partial updates and trust the framework to accumulate correctly — without `add_messages`, every node would have to manually copy the full message list and append, and one slip would wipe the conversation. (2) They make **parallel** execution *safe*: when two [fan-out branches](./03-edges.md) write the same channel in one superstep, the reducer defines how their writes combine. Get the reducer right and parallelism "just works"; get it wrong and you get a concurrent-write error or silent data loss.

## 🏗️ Mental Model — State Is a Set of Channels

```mermaid
flowchart TB
    subgraph STATE["State = a set of independent CHANNELS"]
        direction TB
        C1["messages<br/>reducer: add_messages → APPEND"]
        C2["sources<br/>reducer: operator.add → APPEND (lists)"]
        C3["turn_count<br/>(no reducer) → OVERWRITE"]
        C4["scratchpad<br/>custom reducer → MERGE your way"]
    end

    NODE["a node returns<br/>{messages:[m], sources:[s], turn_count:4}"] --> APPLY{"for each key,<br/>apply ITS reducer"}
    APPLY -->|append m| C1
    APPLY -->|append s| C2
    APPLY -->|replace with 4| C3

    classDef ch fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef node fill:#fff3cd,stroke:#f57f17,color:#000
    classDef route fill:#e1bee7,stroke:#6a1b9a,color:#000
    class C1,C2,C3,C4 ch
    class NODE node
    class APPLY route
```

*Notice the state is **not** one monolithic blob — it's a collection of independent **channels**, each with its own reducer. When a node returns an update touching several channels, LangGraph applies **each channel's own reducer** to **its** slice of the update: `messages` and `sources` append, `turn_count` overwrites, all from the **same** returned dict. The reducer is a property of the *channel* (declared in the schema), not of the node. This per-channel independence is the entire mental model.*

> 🎯 **The rule:** `new_channel_value = reducer(old_channel_value, update_for_that_channel)`. The default reducer is "return the update" (overwrite). `add_messages` and `operator.add` append. You can supply any function with that shape.

## ⚙️ How It Works

### Channels and the default reducer (overwrite)

Every key in your state schema is a **channel**. If you *don't* attach a reducer, the channel uses the **default reducer**, which simply **replaces** the old value with the update:

```python
from typing import TypedDict

class State(TypedDict):
    foo: int          # default reducer → overwrite
    bar: list[str]    # default reducer → overwrite (the WHOLE list is replaced!)
```

```mermaid
flowchart LR
    subgraph OW["Default reducer = OVERWRITE"]
        O1["state: foo=1"] -->|"node returns {foo: 2}"| O2["state: foo=2"]
        O3["state: bar=['a']"] -->|"node returns {bar: ['b']}"| O4["state: bar=['b']  ❌ 'a' is gone"]
    end
    classDef ch fill:#f8d7da,stroke:#c62828,color:#000
    class O2,O4 ch
```

*Notice the trap on `bar`: with the default reducer, returning `{"bar": ["b"]}` **replaces the entire list** — the previous `["a"]` is lost. If you wanted to *accumulate* into `bar`, you needed a reducer. Overwrite is correct for values that are fully recomputed each step (a counter, a status flag, the latest draft); it's wrong for anything you mean to grow.*

### Attaching a reducer with `Annotated`

You attach a reducer by annotating the channel's type with `Annotated[<type>, <reducer_fn>]`:

```python
from typing import Annotated, TypedDict
import operator
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # APPEND messages (smart)
    sources: Annotated[list[str], operator.add]          # APPEND lists (concatenate)
    turn_count: int                                       # OVERWRITE (no reducer)
```

The two reducers you'll reach for constantly:

**`operator.add`** — the standard library's `+`. For lists it concatenates (`["a"] + ["b"] == ["a", "b"]`); for ints it sums; for strings it joins. A general-purpose "append/accumulate" reducer.

**`add_messages`** — purpose-built for conversation history. It does more than append:

```mermaid
flowchart TB
    AM["add_messages(existing, update)"] --> R1["• APPENDS new messages<br/>to the running list"]
    AM --> R2["• gives messages stable IDs<br/>if they lack one"]
    AM --> R3["• UPDATES in place if an<br/>incoming message reuses an ID<br/>(edit/replace, not duplicate)"]
    AM --> R4["• coerces dict/tuple forms<br/>into Message objects"]
    classDef r fill:#d4f4dd,stroke:#2e7d32,color:#000
    class R1,R2,R3,R4 r
```

*Notice `add_messages` is smarter than `operator.add` for messages: besides appending, it assigns IDs and will **replace** an existing message if a new one carries the same ID (how you edit history) — and it normalizes shorthand message formats. Always use `add_messages` for the conversation channel; use `operator.add` for plain lists.* This is so common that LangGraph ships a prebuilt state:

```python
from langgraph.graph import MessagesState

# MessagesState is just: TypedDict with messages: Annotated[list[AnyMessage], add_messages]
class State(MessagesState):     # subclass to ADD your own channels
    summary: str
    sources: Annotated[list[str], operator.add]
```

> ✅ Subclass `MessagesState` to get the correctly-reduced `messages` channel for free, then add your own channels. It saves you from re-declaring the annotation and getting it subtly wrong.

### Writing a custom reducer

When neither default-overwrite nor `operator.add` fits, write your own. A reducer is **any function `(current_value, update) -> new_value`**. Examples:

```python
from typing import Annotated, TypedDict

# 1) Set union — accumulate UNIQUE items (dedup automatically).
def merge_unique(current: list, update: list) -> list:
    seen = list(current)
    for item in update:
        if item not in seen:
            seen.append(item)
    return seen

# 2) Dict deep-merge — combine partial dict updates (last write wins per key).
def merge_dicts(current: dict, update: dict) -> dict:
    return {**(current or {}), **(update or {})}

# 3) Keep the MAX — useful for a "highest confidence so far" channel.
def keep_max(current: float, update: float) -> float:
    return max(current if current is not None else float("-inf"), update)

class State(TypedDict):
    tags: Annotated[list[str], merge_unique]
    metadata: Annotated[dict, merge_dicts]
    best_score: Annotated[float, keep_max]
```

```mermaid
flowchart LR
    subgraph CR["Custom reducer: merge_unique"]
        A["current: ['x','y']"] --> M{"merge_unique(current, update)"}
        B["update: ['y','z']"] --> M
        M --> C["result: ['x','y','z']<br/>(deduped)"]
    end
    classDef ch fill:#d4f4dd,stroke:#2e7d32,color:#000
    class C ch
```

**Rules a reducer must obey:**

- **Signature `(current, update) -> new`.** It receives the channel's current value and the node's update, returns the merged value.
- **Handle the empty/initial case.** On the first write, `current` may be the channel's default (often `None` or `[]`) — guard for it (note the `current or []` patterns above).
- **Be pure and deterministic.** No side effects, no randomness, no `datetime.now()` / `uuid4()` *inside* the reducer. (Reducers can be invoked during state reconstruction/replay, so non-determinism there causes inconsistencies — attach stable IDs *upstream*, in the node, not in the reducer.)
- **Be associative/order-tolerant for parallel writes.** When multiple parallel branches write the channel in one superstep, the reducer combines them; the result shouldn't depend on a fragile ordering. (`+`, set-union, max, and dict-merge all qualify.)

> 🐛 **Don't put ID/timestamp generation in a reducer.** A reducer may run again when LangGraph rebuilds the channel from its persisted writes (during replay/time-travel). Anything non-deterministic there (a fresh UUID, `now()`) produces different results on each reconstruction and breaks durability. Generate such values in the *node* and pass them in the update.

### Concurrent writes in parallel branches — the conflict and the fix

This is *the* reason reducers are non-negotiable once you use [parallel fan-out](./03-edges.md). When several nodes run in the **same superstep** and write the **same channel**, what happens?

```mermaid
flowchart TB
    SP["split (fan-out)"] --> B1["branch A → returns {results: ['a']}"]
    SP --> B2["branch B → returns {results: ['b']}"]
    SP --> B3["branch C → returns {results: ['c']}"]

    B1 --> MERGE{"two writes to the SAME channel<br/>in ONE superstep"}
    B2 --> MERGE
    B3 --> MERGE

    MERGE -->|"channel has OVERWRITE reducer"| BAD["❌ InvalidUpdateError<br/>'can receive only one value per step'<br/>(which write wins? ambiguous → error)"]
    MERGE -->|"channel has operator.add (or custom merge)"| GOOD["✅ ['a','b','c']<br/>all writes combined safely"]

    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    class BAD bad
    class GOOD good
```

*Notice the fork. With the **default overwrite** reducer, three parallel writes to one channel are **ambiguous** — LangGraph can't know which should win, so it raises `InvalidUpdateError` ("can receive only one value per step"). This is the framework *protecting* you from a silent race condition. With a **merging reducer** (`operator.add`, or a custom one), the three writes are **combined** deterministically, and parallelism is safe. The lesson: **any channel written by parallel branches must have a merging reducer.***

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    results: Annotated[list[str], operator.add]   # merging reducer → parallel-safe

def split(state): return {}
def a(state): return {"results": ["a"]}
def b(state): return {"results": ["b"]}
def c(state): return {"results": ["c"]}

builder = StateGraph(State)
for n, f in [("split", split), ("a", a), ("b", b), ("c", c)]:
    builder.add_node(n, f)
builder.add_edge(START, "split")
for n in ["a", "b", "c"]:
    builder.add_edge("split", n)   # fan-out: a, b, c run in ONE superstep
    builder.add_edge(n, END)
graph = builder.compile()

print(sorted(graph.invoke({"results": []})["results"]))  # → ['a', 'b', 'c']
# Change `results` to a plain list (no operator.add) → InvalidUpdateError on this same run.
```

> 🧠 **Dynamic fan-out with `Send`.** For *data-dependent* parallelism — e.g. "spawn one worker per item in a list" (map-reduce) — LangGraph offers `Send` from `langgraph.types`: a routing function returns `[Send("worker", {"item": x}) for x in state["items"]]`, dispatching a parallel copy of `worker` per item. Each worker writes to a channel with a merging reducer (the "reduce" step). This is the advanced cousin of static fan-out; see [workflow orchestration](../07-langgraph-advanced/04-workflow-orchestration.md).

### Choosing a state type: `TypedDict` vs Pydantic vs dataclass

LangGraph accepts three shapes for your state schema. They behave the same at runtime (channels + reducers via `Annotated`); they differ in validation and ergonomics.

```mermaid
flowchart TB
    TD["TypedDict<br/>(the default)"] --> TDp["✅ lightest, fastest<br/>✅ idiomatic for LangGraph<br/>⚠️ NO runtime validation<br/>⚠️ access via state['key']"]
    PD["Pydantic BaseModel"] --> PDp["✅ runtime VALIDATION of inputs<br/>✅ defaults & coercion<br/>✅ attribute access state.key<br/>⚠️ a bit heavier"]
    DC["dataclass"] --> DCp["✅ attribute access, defaults<br/>✅ stdlib, no deps<br/>⚠️ no validation (like TypedDict)"]

    classDef a fill:#d4f4dd,stroke:#2e7d32,color:#000
    class TD,PD,DC a
```

```python
# 1) TypedDict — the default. Reducers via Annotated. Dict access.
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
class StateTD(TypedDict):
    messages: Annotated[list, add_messages]
    count: int

# 2) Pydantic — validates inputs at the graph boundary; attribute access.
from pydantic import BaseModel, Field
class StatePD(BaseModel):
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    count: int = 0
    # If a caller passes count="oops", Pydantic raises a clear validation error.

# 3) dataclass — stdlib, attribute access, no validation.
from dataclasses import dataclass, field
@dataclass
class StateDC:
    messages: Annotated[list, add_messages] = field(default_factory=list)
    count: int = 0
```

> ✅ **Recommendation.** Use **`TypedDict`** by default — it's the idiomatic, lightweight choice and what you'll see in nearly all examples (including the rest of this handbook). Reach for **Pydantic** when you want **runtime validation** of the graph's inputs (e.g. a public-facing graph where bad input should fail loudly with a clear message) or richer defaults/coercion. **dataclasses** are a fine middle ground if you like attribute access without a Pydantic dependency. Reducers work identically across all three via `Annotated`.

### Input/output schema separation (and private channels)

By default a graph has one schema: every node reads and writes the same channels, and `invoke` returns the whole state. But you can **separate** the *input* schema, the *output* schema, and an *internal/overall* schema — useful to (a) constrain and validate what callers pass in, (b) return only the relevant result, and (c) keep internal "scratch" channels private from the public contract.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class InputState(TypedDict):     # what callers may pass
    question: str

class OutputState(TypedDict):    # what invoke() returns
    answer: str

class OverallState(InputState, OutputState):  # the FULL internal state (union)
    scratch: str                              # an internal/private channel

def think(state: OverallState) -> dict:
    return {"scratch": f"reasoning about: {state['question']}"}

def answer(state: OverallState) -> dict:
    return {"answer": f"Answer derived from [{state['scratch']}]"}

builder = StateGraph(OverallState, input_schema=InputState, output_schema=OutputState)
builder.add_node("think", think)
builder.add_node("answer", answer)
builder.add_edge(START, "think")
builder.add_edge("think", "answer")
builder.add_edge("answer", END)
graph = builder.compile()

print(graph.invoke({"question": "What is LangGraph?"}))
# → {'answer': 'Answer derived from [reasoning about: What is LangGraph?]'}
# Notice: `scratch` and `question` are NOT in the returned dict — output is filtered
# to OutputState. But nodes could freely read/write `scratch` internally.
```

```mermaid
flowchart LR
    IN["InputState<br/>{question}"] -->|"validated input"| G["Graph (OverallState)<br/>question · scratch · answer"]
    G -->|"filtered output"| OUT["OutputState<br/>{answer}"]
    G -.->|"internal only"| PRIV["scratch<br/>(not exposed by invoke)"]
    classDef io fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef priv fill:#fff3cd,stroke:#f57f17,color:#000
    class IN,OUT io
    class PRIV priv
```

*Notice the three roles: **`InputState`** narrows (and validates) what enters, **`OutputState`** filters what `invoke` returns, and **`OverallState`** is the full internal workspace including private channels like `scratch`. A node can write to any channel in the overall state, even one not in its input schema. This keeps a graph's public contract clean while letting nodes use scratch space internally.*

> 🐛 **Private channels aren't hidden from `stream`.** Input/output schemas filter what `invoke` *returns*; they do **not** redact channels from `stream(stream_mode="values")`, which emits all channels by default. To restrict streamed values to specific channels, pass `output_keys=[...]`, or use `stream_mode="updates"` to see only per-step changes.

## 💻 Code Examples

> 💡 Requires `langgraph` (a model is optional here) — see [Environment Setup](../00-foundations/06-environment-setup.md).

### 1. Overwrite vs. append, side by side

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    overwritten: int                              # default → overwrite
    appended: Annotated[list[int], operator.add]  # reducer → append

def n1(state): return {"overwritten": 1, "appended": [1]}
def n2(state): return {"overwritten": 2, "appended": [2]}
def n3(state): return {"overwritten": 3, "appended": [3]}

builder = StateGraph(State)
for name, fn in [("n1", n1), ("n2", n2), ("n3", n3)]:
    builder.add_node(name, fn)
builder.add_edge(START, "n1")
builder.add_edge("n1", "n2")
builder.add_edge("n2", "n3")
builder.add_edge("n3", END)
graph = builder.compile()

print(graph.invoke({"overwritten": 0, "appended": []}))
# → {'overwritten': 3, 'appended': [1, 2, 3]}
# `overwritten` kept only the LAST write (3); `appended` ACCUMULATED all three.
```

### 2. A custom reducer (running max + dedup set)

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

def keep_max(current, update):
    return max(current if current is not None else float("-inf"), update)

def union(current, update):
    return list(dict.fromkeys((current or []) + (update or [])))  # order-preserving dedup

class State(TypedDict):
    best: Annotated[float, keep_max]
    tags: Annotated[list[str], union]

def a(state): return {"best": 0.4, "tags": ["x", "y"]}
def b(state): return {"best": 0.9, "tags": ["y", "z"]}
def c(state): return {"best": 0.7, "tags": ["z"]}

builder = StateGraph(State)
for n, f in [("a", a), ("b", b), ("c", c)]:
    builder.add_node(n, f)
builder.add_edge(START, "a"); builder.add_edge("a", "b")
builder.add_edge("b", "c"); builder.add_edge("c", END)
graph = builder.compile()

print(graph.invoke({"best": None, "tags": []}))
# → {'best': 0.9, 'tags': ['x', 'y', 'z']}   (max kept; tags deduped & merged)
```

### 3. Pydantic state with input validation

```python
from typing import Annotated
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(BaseModel):
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    max_tokens: int = 256   # validated: must be an int

def node(state: State) -> dict:
    return {"max_tokens": state.max_tokens * 2}  # attribute access on Pydantic state

builder = StateGraph(State)
builder.add_node("node", node)
builder.add_edge(START, "node")
builder.add_edge("node", END)
graph = builder.compile()

print(graph.invoke({"max_tokens": 100}))   # ok → max_tokens 200
# graph.invoke({"max_tokens": "lots"})      # ← Pydantic raises a validation error
```

## 🌍 Real-World Connection

Reducer design is where production graphs are won or lost. A research agent fans out to a dozen parallel search tools; if its `sources` channel used the default overwrite reducer, eleven of the twelve results would be lost (or the run would crash with a concurrent-write error). With `operator.add` — or a custom `merge_unique` that also **deduplicates** overlapping hits and a `keep_max` for a per-document relevance score — the parallel writes accumulate into a clean, deduped evidence set. The conversation rides in a `messages` channel reduced by `add_messages`, so multi-turn history accumulates correctly and a corrected message (same ID) *replaces* rather than duplicates. The team validates the public input with a Pydantic schema (rejecting malformed requests loudly), keeps a verbose `scratch` channel private from the output schema, and returns only a clean `{report, citations}`. None of this is exotic — it's just the right reducer per channel. Get it wrong and you get races, lost data, and ballooning context; get it right and the graph is correct *and* fast. The [agentic RAG](../02-rag/08-agentic-rag.md) and [research agent](../12-projects/04-research-agent.md) builds depend on exactly these choices.

## ✅ Best Practices
- **Decide the reducer for every channel deliberately.** For each key ask: should a new value *replace* or *accumulate*? Default-overwrite is fine for scalars and "latest value" fields; appending channels need a reducer.
- **Use `add_messages` for the conversation channel** (or subclass `MessagesState`) — never a plain list, or you'll lose history and ID handling.
- **Any channel written by parallel branches must have a merging reducer.** This is the rule that makes fan-out safe.
- **Keep custom reducers pure, deterministic, and order-tolerant.** No randomness, IDs, or timestamps inside them — generate those in the node.
- **Default to `TypedDict`;** use **Pydantic** when you need input validation at the graph boundary.
- **Separate input/output schemas** to give a graph a clean public contract and keep scratch channels private.
- **Store raw data in state, format on demand in nodes.** Don't bake prompt strings into state; keep structured data and format inside the node that needs it.

## ❌ Anti-Patterns
- **A plain `list` for the messages channel.** Returning `{"messages": [m]}` then *overwrites* the history. Use `add_messages`.
- **Fanning out into an overwrite channel.** Guaranteed concurrent-write error or data loss — add a merging reducer.
- **Side effects, randomness, or `now()`/`uuid4()` inside a reducer.** Breaks deterministic replay; do it in the node instead.
- **Cramming everything into one giant overwrite dict channel** and manually merging in every node. Let per-channel reducers do the work.
- **Putting evolving conversation data in `config`** (it's for static per-run context) or static context in state. Keep the split clean ([nodes lesson](./02-nodes.md)).
- **Assuming input/output schemas hide channels from `stream`** — they don't; use `output_keys` or `stream_mode="updates"`.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Conversation history disappears | `messages` is a plain list (overwrite) | Use `Annotated[list, add_messages]` / subclass `MessagesState` |
| `InvalidUpdateError`: "can receive only one value per step" | Parallel branches write a channel with the overwrite reducer | Add a merging reducer (`operator.add` / custom) to that channel |
| Appended list keeps getting *replaced* | Channel has no reducer (default overwrite) | Annotate with `operator.add` or a custom append reducer |
| Custom reducer crashes on first write | Didn't handle the initial `None`/empty `current` | Guard: `current or []` / `current if current is not None else default` |
| Time-travel/replay produces different state | Reducer uses randomness/`uuid4()`/`now()` | Make the reducer pure; generate IDs/timestamps in the node |
| `invoke` returns extra internal keys | No output schema set | Pass `output_schema=...`; or filter with `output_keys` when streaming |
| Pydantic state errors on valid-looking input | Type mismatch caught by validation | Fix the input type, or relax the field type if intended |

## 🛠️ Exercise / Mini-Challenge

1. **Overwrite vs append.** Recreate example 1 and predict the output before running. Then swap the reducers (make `overwritten` append and `appended` overwrite) and predict again. Run to confirm.
2. **Write a custom reducer.** Implement a `bounded_append` reducer that appends to a list but keeps only the **last N** items (a sliding window — useful for capping message history). Use it on a channel and verify it never grows past N.
3. **Force and fix a conflict.** Build a fan-out of three nodes all writing a `notes` channel. First use a plain `list` and observe the `InvalidUpdateError`. Then switch to `operator.add` and confirm all three notes accumulate.
4. **Clean contract.** Build a graph with `InputState={"text"}`, `OutputState={"summary"}`, and an overall state that also has a private `tokens` channel. Confirm `invoke` returns only `summary` and that nodes can still use `tokens` internally.

> **Solution sketch for #2:** `def bounded_append(cur, upd, n=10): return (list(cur) + list(upd))[-n:]`. Since reducers take only `(current, update)`, fix `n` via `functools.partial(bounded_append, n=5)` and annotate `Annotated[list, partial(bounded_append, n=5)]`.

## 🎯 Key Takeaways
- State is a set of independent **channels**; each channel has a **reducer** that defines `new = reducer(old, update)`.
- The **default reducer overwrites** (replaces the value). Attach a reducer via **`Annotated[type, reducer_fn]`** to merge instead.
- **`add_messages`** appends messages (and handles IDs/edits/coercion); **`operator.add`** appends/concatenates plain lists. Subclass **`MessagesState`** to get a correct `messages` channel for free.
- **Custom reducers** are any pure `(current, update) -> new` function — handle the initial empty case, and keep them deterministic (no IDs/`now()`/randomness inside).
- **Parallel branches that write the same channel REQUIRE a merging reducer**; otherwise LangGraph raises a concurrent-write error. This is the #1 parallelism rule.
- Choose **`TypedDict`** by default; use **Pydantic** for input validation, **dataclass** for attribute access. Use **input/output schemas** to give a clean public contract and keep scratch channels private.

## 🔗 Related Topics
- [Edges](./03-edges.md) — where parallel fan-out creates the concurrent-write situation reducers solve.
- [Nodes](./02-nodes.md) — nodes return the partial updates that reducers merge; state-vs-config split.
- [Conditional Edges](./04-conditional-edges.md) — `Command.update` is merged by reducers too.
- [State Graphs](./01-state-graphs.md) — the channels-and-supersteps foundation.
- [Building Your First Graph](./06-building-your-first-graph.md) — these reducers in the capstone.
- [Memory Architectures](../07-langgraph-advanced/03-memory-architectures.md) · [Context Engineering](../04-memory-and-context/06-context-engineering.md) — managing what accumulates in state.
- [Workflow Orchestration](../07-langgraph-advanced/04-workflow-orchestration.md) — `Send` and dynamic map-reduce fan-out.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"What is a reducer in LangGraph?"* → A per-channel function `(current, update) -> new` that decides how a node's update merges into the state. The default overwrites; `add_messages`/`operator.add` append.
- *"Why does the messages channel need `add_messages`?"* → So returning `{"messages": [m]}` *appends* to history (and handles message IDs/edits/coercion) instead of overwriting and losing prior turns.
- *"What happens when two parallel nodes write the same channel?"* → If the channel overwrites, LangGraph raises a concurrent-write error (`InvalidUpdateError`). With a merging reducer (`operator.add`/custom), the writes are combined safely. Parallel-written channels must have a merging reducer.
- *"Rules for a custom reducer?"* → Signature `(current, update) -> new`; handle the empty initial value; be pure and deterministic (no randomness/IDs/timestamps inside — those go in the node) and order-tolerant for parallel writes.
- *"TypedDict vs Pydantic for state?"* → `TypedDict` is the lightweight default; Pydantic adds runtime input validation and coercion at the graph boundary. Both support reducers via `Annotated`.
- *"How do input/output schemas work?"* → `StateGraph(Overall, input_schema=In, output_schema=Out)` validates/narrows input and filters what `invoke` returns; nodes can still read/write any channel in the overall state (including private ones).

**Further reading:** the LangGraph docs on [state, channels, and reducers](https://langchain-ai.github.io/langgraph/concepts/low_level/#state), [`add_messages`](https://langchain-ai.github.io/langgraph/reference/graphs/#langgraph.graph.message.add_messages), and [multiple / input-output schemas](https://langchain-ai.github.io/langgraph/how-tos/graph-api/#define-input-and-output-schemas).
