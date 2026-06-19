# 🔬 Debugging Guide (Systematic)

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** troubleshooting · **Prerequisites:** [10-observability-and-evaluation](../10-observability-and-evaluation/), [cheatsheets](../cheatsheets/)
> **You'll be able to:** make invisible LLM behavior visible — read traces, flip debug flags, inspect graph state, isolate chain steps, and tame non-determinism.

LLM apps fail *silently*: a confident wrong answer leaves no stack trace. Debugging is therefore mostly about **making the system observable** and then **binary-searching the pipeline** to the failing layer. This guide is the *how*; [common-pitfalls.md](./common-pitfalls.md) is the *what*, and [error-reference.md](./error-reference.md) is for actual exceptions.

```mermaid
flowchart TD
    S["Bug report"] --> O["1. Make it observable<br/>(trace / set_debug)"]
    O --> R["2. Reproduce deterministically<br/>(temperature=0, fixed input)"]
    R --> I["3. Isolate the layer<br/>(print intermediates / run steps alone)"]
    I --> H["4. Inspect that layer<br/>(prompts, docs, state, messages)"]
    H --> F["5. Fix ONE thing"]
    F --> V["6. Verify across inputs + add guard"]
    V -->|still wrong| I
    classDef step fill:#d4f4dd,stroke:#2e7d32,color:#000
    class O,R,I,H,F,V step
```
*Notice: the loop returns to "isolate," not "fix" — if a change doesn't help, re-localize.*

---

## 1️⃣ Reading Traces (LangSmith)

LangSmith records the **full call tree**: every prompt actually sent, every raw model response, token counts, latency, tool calls, and errors. It's the single highest-leverage debugging tool.

```bash
# .env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=ls-...
LANGSMITH_PROJECT=my-app-debug
```

```python
from dotenv import load_dotenv
load_dotenv()                      # tracing auto-attaches to all LangChain/LangGraph runs
chain.invoke({"text": "..."})      # now visible at smith.langchain.com
```

What to look at in a trace, in order:
1. **The final prompt string** — is it what you intended? (Variables filled? Context present?)
2. **Retrieved documents** — relevant? empty? duplicated?
3. **Tool calls** — right tool, right args? Did the result feed back?
4. **Token counts** — near the context window? truncated?
5. **Latency per step** — where's the time going?

```python
# Tag/name runs so they're easy to find:
chain.invoke(inp, config={"run_name": "rag-debug", "tags": ["bug-1234"],
                          "metadata": {"user": "dev@propelup.ai"}})
```
See [01-langsmith](../10-observability-and-evaluation/01-langsmith.md) and [03-tracing](../10-observability-and-evaluation/03-tracing.md).

---

## 2️⃣ `set_debug` / `set_verbose` (no LangSmith needed)

```python
from langchain.globals import set_debug, set_verbose

set_verbose(True)   # human-readable: which step ran, inputs/outputs (lighter)
set_debug(True)     # everything: full payloads for every Runnable (noisy but complete)
```

| Flag | Output | Use when |
|---|---|---|
| `set_verbose(True)` | concise step log | quick "what ran in what order" |
| `set_debug(True)` | full inputs/outputs of every step | deep dive into exact payloads |
| LangSmith trace | structured UI, persistent, shareable | anything non-trivial / team debugging |

> 💡 Turn these **off** in production — `set_debug` floods logs and can leak prompt contents.

---

## 3️⃣ Inspecting LangGraph State

The most powerful LangGraph debugging tools. They require a **checkpointer** and a `thread_id`.

```python
config = {"configurable": {"thread_id": "debug-1"}}
graph.invoke(inp, config)

snap = graph.get_state(config)
print(snap.values)     # the full state dict right now
print(snap.next)       # tuple of node(s) about to run ('' / () means done)
print(snap.tasks)      # pending tasks, incl. any interrupts
```

```python
# Time travel: walk every checkpoint (newest → oldest)
for s in graph.get_state_history(config):
    print(s.config["configurable"]["checkpoint_id"], "->", s.next, "|", list(s.values))
```

```python
# Patch state and resume — great for testing "what if the value were X":
graph.update_state(config, {"plan": ["corrected step"]})
graph.invoke(None, config)        # None = continue from the checkpoint
```

| Call | Reveals |
|---|---|
| `get_state(config)` | current values + `.next` node + `.tasks` |
| `get_state_history(config)` | every checkpoint (replay / time travel) |
| `update_state(config, patch)` | manually edit state mid-run |
| `invoke(None, config)` | resume from checkpoint without new input |

See [langgraph-cheatsheet](../cheatsheets/langgraph-cheatsheet.md) and [02-persistence](../07-langgraph-advanced/02-persistence.md).

---

## 4️⃣ Printing Messages Cleanly

```python
result = agent.invoke({"messages": [("user", "weather in Paris?")]})
for m in result["messages"]:
    m.pretty_print()          # readable role + content + tool calls
```

```python
# Inspect tool calls on the last AI message:
ai = result["messages"][-1]
print(ai.tool_calls)          # [{'name':..., 'args':..., 'id':...}]
print(ai.usage_metadata)      # token usage
```
`pretty_print()` is the fastest way to see *exactly* what role said what, including tool requests and `ToolMessage` results — the heart of agent debugging.

---

## 5️⃣ Isolating Chain Steps

Binary-search the pipeline by running each Runnable **alone** with the same input.

```python
# Instead of debugging the whole RAG chain, test each stage:
docs = retriever.invoke("my question")          # is retrieval good?
print(len(docs), [d.page_content[:80] for d in docs])

formatted = format_docs(docs)                    # is formatting right?
msgs = prompt.invoke({"context": formatted, "question": "my question"})
print(msgs.to_string())                          # is the prompt right?

answer = model.invoke(msgs)                       # does the model answer correctly given a GOOD prompt?
```

```python
# Inspect the wiring itself:
chain.get_graph().print_ascii()
chain.input_schema.model_json_schema()           # what input does it expect?
```

```python
# Per-step event stream (which model ran, tokens, tool calls):
async for ev in chain.astream_events({"text": "hi"}, version="v2"):
    print(ev["event"], ev.get("name"))
```

> 💡 The classic finding: the prompt and model are fine; **retrieval was returning garbage**. Always test retrieval in isolation before touching the prompt. See [common-pitfalls #9–13](./common-pitfalls.md).

---

## 6️⃣ Reproducing Non-Determinism

LLMs are stochastic. To debug reliably:

```python
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)   # most determinism
```

| Technique | Purpose |
|---|---|
| `temperature=0` | minimize sampling variance (not a guarantee of identical output) |
| Fixed input + saved trace | compare runs against a known-good baseline |
| **Run N times** | for flaky bugs, quantify failure rate before/after a fix |
| Pin model version | provider model updates change behavior — pin exact IDs |
| Snapshot retrieved docs | rule out retrieval variance vs. generation variance |

```python
# Quantify flakiness so you can prove a fix worked:
fails = sum(1 for _ in range(20) if not is_valid(chain.invoke(inp)))
print(f"{fails}/20 failures")
```

> 🐛 "It worked yesterday" is often a **provider model update** or a changed retrieval index — not your code. Pin versions and snapshot inputs.

---

## 🗂️ Common Error Categories (where to look)

```mermaid
flowchart LR
    E["Failure"] --> C["Config<br/>(keys, env, imports)"]
    E --> RET["Retrieval<br/>(empty/irrelevant docs)"]
    E --> PR["Prompt<br/>(unfilled vars, format)"]
    E --> TL["Tools<br/>(schema, ToolMessage)"]
    E --> ST["State/Graph<br/>(reducers, edges, checkpointer)"]
    E --> MD["Model limits<br/>(tokens, rate, refusal)"]
    classDef k fill:#f8d7da,stroke:#c62828,color:#000
    class C,RET,PR,TL,ST,MD k
```
*Notice: match the failure to a category, then open the matching isolation step above. Hard exceptions → [error-reference.md](./error-reference.md).*

| Category | First check |
|---|---|
| Config | env vars loaded, correct provider package installed |
| Retrieval | `retriever.invoke(q)` output |
| Prompt | `prompt.invoke(vars).to_string()` |
| Tools | `ai.tool_calls` + that each has a `ToolMessage` |
| State/Graph | `get_state(config).values` + `.next` |
| Model limits | `usage_metadata`, `response_metadata` (stop reason) |

---

## 🧰 Debugging Recipes

```python
# A) "Why is my agent looping?" — watch updates step by step:
for chunk in graph.stream(inp, config, stream_mode="updates"):
    print(chunk)        # each node's delta; spot the cycle

# B) "Is the context actually in the prompt?" — render it:
print(prompt.invoke({"context": ctx, "question": q}).to_string())

# C) "Did the model truncate?" — check stop reason + tokens:
r = model.invoke(msgs)
print(r.response_metadata.get("stop_reason"), r.usage_metadata)

# D) "Where did state go wrong?" — replay history:
for s in graph.get_state_history(config):
    print(s.next, s.values.get("plan"))
```

---

## ✅ Best Practices
- **Tracing on in dev**, off in prod. It pays for itself the first hour.
- Reproduce at `temperature=0` before changing anything.
- **Isolate steps**; never debug the whole chain at once.
- Inspect `get_state` / `get_state_history` for any LangGraph weirdness.
- Change **one** variable, then verify across several inputs.

## ❌ Anti-Patterns
- Tweaking the prompt when retrieval is the culprit (check retrieval first).
- Raising `recursion_limit` instead of fixing the loop's exit.
- Leaving `set_debug(True)` on in production (log spam + prompt leakage).
- "Fixing" a flaky bug from a single run without measuring the failure rate.

## 🎯 Key Takeaways
- Make it observable (**trace / `set_debug`**), then **binary-search the layers**.
- LangGraph: `get_state`, `get_state_history`, `update_state`, resume with `None`.
- `pretty_print()` and isolated `.invoke` calls expose what each step really did.
- Tame non-determinism with `temperature=0`, pinned models, and N-run failure rates.

## 🔗 Related Topics
- [common-pitfalls.md](./common-pitfalls.md) · [error-reference.md](./error-reference.md)
- [10-observability-and-evaluation](../10-observability-and-evaluation/) · [langgraph-cheatsheet](../cheatsheets/langgraph-cheatsheet.md)
