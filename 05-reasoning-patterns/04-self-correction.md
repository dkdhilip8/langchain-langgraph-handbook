# Self-Correction

> **Level:** 🟡 Intermediate
> **Section:** 05-reasoning-patterns · **Prerequisites:** [05 · Reflection](./03-reflection.md), [05 · Multi-Step Reasoning](./01-multi-step-reasoning.md), [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md), [03 · Tools](../03-tools-and-agents/02-tools.md)
> **You'll be able to:** build a validate → repair loop driven by *grounded* feedback (tests, compilers, schema, tool errors), and explain why self-correction with an external signal works while pure self-critique often doesn't.

## 📌 What You'll Learn
- Self-correction with **grounded feedback**: validate an output, and feed *real errors* back for a retry.
- The decisive distinction: **self-correction with an external signal (works well)** vs **pure self-correction without a signal (often doesn't)**.
- Three canonical, runnable examples: **fixing code via test failures**, **fixing JSON via schema errors**, **fixing SQL via DB errors**.
- The **validate → repair** cycle as a LangGraph loop, with retry budgets and escalation.
- Forward pointer to the production version: [07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md) and [07 · Evaluation Loops](../07-langgraph-advanced/06-evaluation-loops.md).

## 🧠 Intuition First (Why This Exists)

[Reflection](./03-reflection.md) asked the model to grade its own work — and we ended on a warning: a model often *can't reliably find its own errors*, because the critic shares the generator's blind spots. Self-correction is the fix for that fix: **don't ask the model whether it's right — go check, in the real world, and tell it exactly what broke.**

The shift is from *opinion* to *evidence*. Instead of "is this code correct? are you sure?", you **run the code**. Instead of "is this JSON valid?", you **validate it against the schema**. Instead of "is this SQL right?", you **execute it against the database**. The world answers — with a stack trace, a validation error, a DB exception — and *that error message* is the feedback you hand back to the model for a precise, grounded repair.

> 🧠 **The analogy.** Reflection is proofreading your own essay — you'll miss the typos your brain auto-corrects. Self-correction is **running the spell-checker**: an external tool points at the *exact* word, line, and reason. You're no longer guessing what's wrong; reality told you. A model is excellent at *fixing a specifically-located error* ("line 7: `NameError: 'reuslt' is not defined`") even when it's bad at *finding* errors unprompted.

This is the difference between a self-improvement loop that genuinely works in production and one that quietly burns tokens:

```mermaid
flowchart LR
    subgraph UNGROUNDED["⚠️ Pure self-correction (no signal)"]
        A1["Output"] --> A2["'Are you sure?<br/>find mistakes'"]
        A2 --> A3["Revised<br/>(maybe better,<br/>maybe worse)"]
    end
    subgraph GROUNDED["✅ Grounded self-correction"]
        B1["Output"] --> B2["RUN A VALIDATOR<br/>test / compiler / schema / DB"]
        B2 -->|"pass"| B3["✅ done"]
        B2 -->|"fail: exact error"| B4["Repair using the error"]
        B4 --> B2
    end

    classDef bad fill:#fde2e4,stroke:#b91c1c,color:#000
    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    class A1,A2,A3 bad
    class B1,B2,B3,B4 good
```
*Notice the only structural difference: where the feedback comes from. The left loop's "critic" is the model itself (subjective, shares blind spots). The right loop's "critic" is a **deterministic external tool** that produces a concrete error. That single change is the difference between unreliable and reliable. This is the central lesson of the whole [reasoning-patterns section](./README.md): **the best loops are closed by something outside the model.***

## 🏗️ Mental Model — The Validate → Repair Cycle

```mermaid
stateDiagram-v2
    [*] --> Generate
    Generate --> Validate: produce candidate
    Validate --> [*]: ✅ passes
    Validate --> Repair: ❌ fails (capture exact error)
    Repair --> Validate: regenerate using the error
    Repair --> Escalate: retries exhausted
    Escalate --> [*]

    note right of Validate
      The GROUNDED check:
      run tests / compile /
      schema-validate / hit DB.
      Produces a real error
      string on failure.
    end note
    note right of Repair
      Feed BACK: original task +
      bad output + EXACT error.
      Bounded by a retry budget.
    end note
```
*Notice the loop pivots entirely on `Validate`. It's a real program — a test runner, a JSON Schema validator, a SQL executor — not an LLM. On failure it captures the **exact error**, which `Repair` feeds back. The loop exits on success or after a retry budget (then `Escalate`: surface to a human, return a safe fallback, or fail loudly). Compare with the [reflection loop](./03-reflection.md) — same skeleton, but `Validate` is a deterministic tool instead of an LLM critic.*

The three ingredients, in order of importance:

1. **A validator that emits a precise, actionable error.** "Invalid" is useless; `line 12: expected ',' got '}'` is gold. The richer the error, the better the repair.
2. **A feedback loop** that hands the error back with the original output and task.
3. **A budget + escalation.** Real errors usually resolve in 1–3 retries; cap it, and have a plan when they don't.

## ⚙️ How It Works — three canonical examples

### Example A — Fixing code via test failures

The archetype of grounded self-correction, and the engine inside every [coding agent](../08-multi-agent-systems/07-coding-agents.md): generate code → **run the tests** → if they fail, feed the failure back → repair. The test runner is the ground truth.

```python
import io, contextlib, traceback
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

coder = ChatPromptTemplate.from_messages([
    ("system", "Write a single Python function. Return ONLY code, no markdown fences."),
    ("human", "Spec: {spec}\n\nPrevious attempt (if any):\n{prev}\n"
              "Test failure to fix (if any):\n{error}"),
]) | model | StrOutputParser()

def run_tests(code: str, tests: str) -> tuple[bool, str]:
    """GROUNDED validator: execute code + tests, capture the real error. Returns (ok, error)."""
    env: dict = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, env)          # define the function
            exec(tests, env)         # run asserts against it
        return True, ""
    except Exception:
        return False, traceback.format_exc(limit=3)   # the EXACT failure → feedback

def write_until_passing(spec: str, tests: str, max_retries: int = 3) -> str:
    code, error, prev = "", "", "(none)"
    for attempt in range(max_retries + 1):
        code = coder.invoke({"spec": spec, "prev": prev, "error": error})
        ok, error = run_tests(code, tests)            # ← reality answers
        if ok:
            print(f"✅ passed on attempt {attempt}")
            return code
        prev = code                                   # feed the failed code + error back
        print(f"❌ attempt {attempt} failed:\n{error[:300]}\n")
    raise RuntimeError("Tests still failing after retries — escalate to a human.")

spec = "Write `def median(nums: list[float]) -> float` returning the median."
tests = (
    "assert median([1,2,3]) == 2\n"
    "assert median([1,2,3,4]) == 2.5\n"
    "assert median([5]) == 5\n"
)
print(write_until_passing(spec, tests))
```

> 🧠 **Why this works so well:** the model is being told *precisely* what failed (`AssertionError`, a `KeyError`, a wrong value). Locating and fixing a pinpointed bug is squarely in an LLM's competence — far easier than the open-ended "is this correct?" that pure reflection asks. The tests are an *objective, repeatable* oracle.

### Example B — Fixing JSON / structured output via schema errors

When you need machine-readable output, the validator is a **schema**. Generate → validate against the schema → feed validation errors back. This is the robust version of "please output valid JSON" (and a layer *under* [structured outputs](../01-langchain-core/05-structured-outputs.md), useful when a provider lacks native structured output or when business rules exceed the type system).

```python
from pydantic import BaseModel, Field, ValidationError, field_validator
from langchain_core.output_parsers import StrOutputParser
import json

class Invoice(BaseModel):
    invoice_id: str
    total: float = Field(gt=0)                       # business rule: must be positive
    currency: str
    line_items: list[str] = Field(min_length=1)      # must have at least one item

    @field_validator("currency")
    @classmethod
    def iso_currency(cls, v: str) -> str:
        if v not in {"USD", "EUR", "GBP"}:
            raise ValueError(f"currency must be USD/EUR/GBP, got '{v}'")
        return v

extractor = ChatPromptTemplate.from_messages([
    ("system", "Extract an invoice as JSON matching the schema. Return ONLY JSON."),
    ("human", "Text: {text}\n\nSchema: {schema}\n\n"
              "Previous output (if any): {prev}\nValidation errors to fix: {error}"),
]) | model | StrOutputParser()

def extract_valid(text: str, max_retries: int = 3) -> Invoice:
    error, prev = "", "(none)"
    schema = json.dumps(Invoice.model_json_schema())
    for attempt in range(max_retries + 1):
        raw = extractor.invoke({"text": text, "schema": schema, "prev": prev, "error": error})
        try:
            return Invoice.model_validate_json(raw)   # ← validator = ground truth
        except ValidationError as e:
            error = str(e)                            # precise, field-level errors
            prev = raw
            print(f"❌ attempt {attempt}: {error[:200]}\n")
    raise ValueError("Could not produce valid invoice — escalate.")

inv = extract_valid("Invoice INV-9 for 250 euros: 2x widget, 1x gadget.")
print(inv)   # Invoice(invoice_id='INV-9', total=250.0, currency='EUR', line_items=[...])
```

> ✅ **Pydantic's `ValidationError` is perfect feedback** — it names the *field*, the *rule*, and the *bad value* (`currency must be USD/EUR/GBP, got 'euros'`). The model fixes exactly that. Note the validator enforces **business rules** (`total > 0`, allowed currencies) the LLM can't be trusted to honor — the loop guarantees they hold.

### Example C — Fixing SQL via database errors

For text-to-SQL, the database itself is the validator. Generate SQL → execute it → if the DB raises (syntax error, unknown column, type mismatch), feed that error back. This is the controlled, self-healing core of a SQL agent (see [agentic RAG](../02-rag/08-agentic-rag.md) and [toolkits](../03-tools-and-agents/03-toolkits.md)).

```python
import sqlite3

# Tiny in-memory DB so the example runs as-is.
conn = sqlite3.connect(":memory:")
conn.executescript("""
    CREATE TABLE orders (id INTEGER, customer TEXT, amount REAL, created_at TEXT);
    INSERT INTO orders VALUES (1,'Acme',120.0,'2024-01-05'),(2,'Globex',80.5,'2024-02-11');
""")
schema_desc = "Table orders(id INTEGER, customer TEXT, amount REAL, created_at TEXT)"

sql_writer = ChatPromptTemplate.from_messages([
    ("system", "Write a single SQLite query. Return ONLY SQL, no markdown."),
    ("human", "Schema: {schema}\nQuestion: {q}\n\n"
              "Previous query (if any): {prev}\nDB error to fix: {error}"),
]) | model | StrOutputParser()

def query_until_valid(q: str, max_retries: int = 3):
    error, prev = "", "(none)"
    for attempt in range(max_retries + 1):
        sql = sql_writer.invoke({"schema": schema_desc, "q": q, "prev": prev, "error": error})
        try:
            rows = conn.execute(sql).fetchall()       # ← the DB is the validator
            return sql, rows
        except sqlite3.Error as e:
            error = f"{type(e).__name__}: {e}"        # e.g. 'no such column: total_amount'
            prev = sql
            print(f"❌ attempt {attempt}: {error}\n")
    raise RuntimeError("SQL still invalid — escalate / ask for clarification.")

sql, rows = query_until_valid("Total revenue per customer, highest first.")
print(sql, rows)
```

> 🐛 **Guardrail for SQL self-correction:** run repair queries **read-only** (a restricted connection / role) and ideally inside a transaction you roll back, or against a replica. A self-correcting agent that retries `DELETE`/`UPDATE` statements against production is a disaster — pair this loop with [HITL approval](./05-human-in-the-loop.md) for any write, and see [security best practices](../11-production/05-security-best-practices.md).

## 💻 The Validate → Repair Loop as a LangGraph

The three examples share one skeleton. Here it is generalized as a graph — swap in any validator. This is what you ship; the durable, observable production version is [07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md).

```python
from typing import Annotated, TypedDict, Callable
import operator
from langgraph.graph import StateGraph, START, END

class CorrectState(TypedDict):
    task: str
    candidate: str
    error: str
    attempts: Annotated[int, operator.add]
    succeeded: bool

MAX_ATTEMPTS = 3

def make_self_correcting_graph(generate_fn: Callable, validate_fn: Callable):
    """generate_fn(task, candidate, error) -> str ; validate_fn(candidate) -> (ok, error)."""

    def generate(state: CorrectState) -> dict:
        cand = generate_fn(state["task"], state.get("candidate", ""), state.get("error", ""))
        return {"candidate": cand, "attempts": 1}

    def validate(state: CorrectState) -> dict:
        ok, err = validate_fn(state["candidate"])     # GROUNDED check
        return {"succeeded": ok, "error": "" if ok else err}

    def route(state: CorrectState) -> str:
        if state["succeeded"]:
            return END
        if state["attempts"] >= MAX_ATTEMPTS:          # budget → escalate (here: end)
            return "escalate"
        return "generate"                              # loop: repair

    def escalate(state: CorrectState) -> dict:
        # Surface to a human, return a safe fallback, or raise. Here we flag it.
        return {"candidate": f"[ESCALATED after {state['attempts']} attempts] "
                             f"last error: {state['error']}"}

    b = StateGraph(CorrectState)
    b.add_node("generate", generate)
    b.add_node("validate", validate)
    b.add_node("escalate", escalate)
    b.add_edge(START, "generate")
    b.add_edge("generate", "validate")
    b.add_conditional_edges("validate", route,
                            {"generate": "generate", "escalate": "escalate", END: END})
    b.add_edge("escalate", END)
    return b.compile()

# Wire it to the JSON example's validator:
def gen_json(task, prev, error):
    return extractor.invoke({"text": task, "schema": json.dumps(Invoice.model_json_schema()),
                             "prev": prev or "(none)", "error": error or "(none)"})
def val_json(cand):
    try:
        Invoice.model_validate_json(cand); return True, ""
    except ValidationError as e:
        return False, str(e)

graph = make_self_correcting_graph(gen_json, val_json)
out = graph.invoke({"task": "Invoice INV-9 for 250 euros: 2x widget.",
                    "candidate": "", "error": "", "attempts": 0, "succeeded": False})
print(out["candidate"])
```

```mermaid
flowchart TD
    Start([START]) --> Gen["generate<br/>(or repair)"]
    Gen --> Val["validate<br/>(run tool — grounded)"]
    Val -->|"ok"| Done([END ✅])
    Val -->|"fail & attempts < MAX"| Gen
    Val -->|"fail & budget hit"| Esc["escalate<br/>(human / fallback / raise)"]
    Esc --> Done

    classDef val fill:#fef3c7,stroke:#b45309,color:#000
    classDef esc fill:#fde2e4,stroke:#b91c1c,color:#000
    class Val val
    class Esc esc
```
*Notice the three terminal paths: success, or **escalation** when the budget is exhausted. Never loop forever on a failing validator — a class of errors the model genuinely can't fix (a contradictory spec, a permissions issue) must escalate, not spin. Escalation often means [handing off to a human](./05-human-in-the-loop.md).*

## ⚖️ With Signal vs Without Signal — the whole ballgame

```mermaid
flowchart TD
    Out["LLM output"] --> Q{"Can I get a<br/>GROUNDED signal?"}
    Q -->|"Yes"| G["✅ Self-correction (reliable)"]
    Q -->|"No"| N["⚠️ Pure self-critique (unreliable)"]
    G --> G1["Code → run tests"]
    G --> G2["JSON → schema validate"]
    G --> G3["SQL → execute on DB"]
    G --> G4["Tool call → tool result/error"]
    G --> G5["Facts → retrieval / search"]
    N --> N1["'Are you sure?' — model<br/>shares its own blind spots"]

    classDef good fill:#dcfce7,stroke:#15803d,color:#000
    classDef bad fill:#fde2e4,stroke:#b91c1c,color:#000
    class G,G1,G2,G3,G4,G5 good
    class N,N1 bad
```
*Notice the question that decides everything: **can I get a grounded signal?** If yes, you have a reliable self-correction loop. If no, you're back to the unreliable self-critique of [reflection](./03-reflection.md). The engineering move is to **manufacture a signal** wherever possible — write tests, define a schema, add a validator, call a verification tool, retrieve a source. A signal you create is worth more than any amount of "think harder."*

| | **With external signal (self-correction)** | **Without signal (pure self-critique)** |
|---|---|---|
| Feedback source | Tests, compiler, schema, DB, tool, retrieval | The model's own opinion |
| Reliability | High — repairs a *located* error | Low — may miss errors or "fix" correct output |
| Error specificity | Exact (line, field, value) | Vague ("could be better") |
| Best for | Code, JSON, SQL, API calls, anything checkable | Subjective tasks *only with a rubric* (→ [reflection](./03-reflection.md)) |
| Failure mode | A genuinely unfixable error (→ escalate) | Confident wrong "corrections", loops |
| Research consensus | Works | Mixed-to-negative on reasoning tasks |

> 🧠 **The one-sentence rule of this whole section:** *if you can run a check, run it — don't ask the model to be its own check.* Manufacturing a grounded signal (a test, a validator, a tool result) is the highest-leverage reliability move in applied LLM engineering.

## 🌍 Real-World Connection

Grounded self-correction is *the* reason modern coding agents work. A [coding agent](../08-multi-agent-systems/07-coding-agents.md) edits code, runs the test suite (and linter, and type checker), reads failures, and repairs — looping until green. **Text-to-SQL** assistants execute generated queries, catch DB errors, and self-heal (read-only, with HITL on writes). **Structured-extraction** pipelines validate every LLM output against a schema and repair invalid ones before they hit downstream systems — the difference between a flaky pipeline and a dependable one. **Tool-using agents** treat a tool's error response as the signal: a 400 from an API, a "no results", a timeout — each is feedback the agent corrects against (this is just [ReAct](../03-tools-and-agents/06-react-agents.md), where the "observation" happens to be an error). The unifying principle across all of them: **wherever an output can be checked by a machine, check it — and turn the check's error into the repair instruction.**

## ✅ Best Practices
- **Manufacture a grounded signal.** Write tests, define a schema, add a validator, call a verification tool. A real signal beats any prompt.
- **Feed back the *exact* error** plus the original task and the failed output. Specificity is what makes the repair land.
- **Bound retries (1–3) and always escalate** on exhaustion — to a human, a safe fallback, or a loud failure. Never loop forever.
- **Make validation deterministic and fast** — it runs every iteration. A slow/flaky validator poisons the loop.
- **Sandbox side effects.** Run repaired code in a sandbox; run repair SQL read-only / in a rolled-back transaction. Self-correcting destructive actions is dangerous.
- **Log every attempt** ([tracing](../10-observability-and-evaluation/03-tracing.md)) — the sequence of errors is gold for debugging and for improving the generator prompt.
- **Detect non-progress.** If the same error repeats unchanged, break early and escalate — the model is stuck.

## ❌ Anti-Patterns
- ❌ **Asking the model to validate itself** when a real check exists. Run the test/validator instead of "are you sure?".
- ❌ **Vague feedback** ("that was wrong, try again") instead of the actual error string. You're throwing away the signal.
- ❌ **No retry cap / no escalation.** Some errors are unfixable by the model; spinning wastes money and hangs the request.
- ❌ **Self-correcting destructive operations live.** Retrying `DELETE`/`UPDATE`/payments against production without a sandbox or human gate.
- ❌ **Ignoring repeated identical errors.** If attempt 2 and 3 fail the same way, more retries won't help — escalate.
- ❌ **Trusting the model over the validator.** If the validator says fail, it failed — don't let the model "argue" its output is fine.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Repairs don't converge | Feedback too vague | Pass the exact error (traceback / `ValidationError` / DB error), not a summary |
| Infinite loop | No retry cap or validator always fails | Add `max_retries` + escalation; detect repeated identical errors |
| Same error every attempt | Error not actionable, or model can't fix it | Enrich the error (context, line); after N repeats, escalate to a human |
| "Fixed" output breaks something else | Repair regressed another case | Validate against the *full* test set every attempt, not just the failing case |
| Destructive retries | Self-correcting writes against prod | Read-only / sandboxed validation; [HITL](./05-human-in-the-loop.md) gate on writes |
| Validator is the bottleneck | Slow/flaky check run each loop | Make validation fast & deterministic; cache where safe |
| Passes validation but still wrong | Validator too weak (doesn't capture the real requirement) | Strengthen the check — better tests / stricter schema / more rules |

## 🛠️ Exercise / Mini-Challenge

1. **Code repair.** Use `write_until_passing` for `def is_palindrome(s: str) -> bool` (ignore case & non-alphanumerics) with 4 asserts. Inject a subtle bug in the spec's first attempt (e.g., forget the case-folding) and watch the test failure drive the fix.
2. **JSON repair.** Extend the `Invoice` schema with `due_date` as an ISO date (`field_validator` using `datetime.fromisoformat`). Feed messy text and confirm the loop repairs an out-of-format date from the `ValidationError`.
3. **SQL repair.** Add a `customers` table and ask a question requiring a join. Confirm the loop recovers when the model first references a wrong column name (`sqlite3.OperationalError` → fix).
4. **Generalize.** Wire all three validators into `make_self_correcting_graph`. Add an `escalate` that, instead of flagging, returns the best-effort candidate plus the last error.
5. **With vs without signal.** For the code task, also run a *pure self-critique* loop ("review your code, fix any bugs" — no test execution). Compare correctness. Quantify how often the grounded loop wins.

<details>
<summary>💡 Solution sketch (exercise 5 — the money comparison)</summary>

```python
# Grounded: write_until_passing(spec, tests)  -> uses run_tests (real oracle)

# Ungrounded: ask the model to self-review with NO execution.
def self_critique_only(spec, rounds=3):
    code = coder.invoke({"spec": spec, "prev": "(none)", "error": "(none)"})
    for _ in range(rounds):
        code = coder.invoke({"spec": spec, "prev": code,
                             "error": "Review your own code and fix any bugs you find."})
    return code   # never actually ran the tests

# Evaluate BOTH against the held-out tests. The grounded loop converges to passing;
# the ungrounded loop often plateaus or oscillates — it never learned what actually failed.
```
The takeaway, stated plainly: the loops are structurally identical. The grounded one wins *only* because its feedback came from running the tests. **The signal is the whole story.**
</details>

## 🎯 Key Takeaways
- **Self-correction = validate → repair**, driven by a **grounded external signal** (test failure, schema error, DB error, tool result), not the model's opinion.
- It's the reliable cousin of [reflection](./03-reflection.md): same loop shape, but the "critic" is a deterministic tool that produces a **precise, actionable error** — and models are great at fixing a *located* error.
- The decisive question is **"can I get a grounded signal?"** Yes → reliable. No → you're back to unreliable self-critique. **Manufacture a signal** (write tests, define a schema, add a validator) wherever you can.
- Three canonical forms: **code via tests**, **JSON via schema**, **SQL via DB errors** — all the same skeleton.
- **Bound retries and always escalate** on exhaustion; **sandbox side effects**; **feed back the exact error**; **detect non-progress**. *If you can run a check, run it.*

## 🔗 Related Topics
- ← [03 · Reflection](./03-reflection.md) — self-correction is reflection *with a grounded signal*; this is why reflection alone is unreliable.
- ← [01 · Structured Outputs](../01-langchain-core/05-structured-outputs.md) — the schema that powers JSON self-correction.
- ← [03 · Tools](../03-tools-and-agents/02-tools.md) · [03 · ReAct](../03-tools-and-agents/06-react-agents.md) — a tool error *is* a grounded signal.
- → [05 · Human-in-the-Loop](./05-human-in-the-loop.md) — escalate here when repairs are exhausted or actions are risky.
- → [07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md) · [07 · Evaluation Loops](../07-langgraph-advanced/06-evaluation-loops.md) — **the deep, durable LangGraph treatment.**
- → [10 · Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md) · [10 · Guardrails](../10-observability-and-evaluation/05-guardrails.md) — sources of grounded signals.
- → [08 · Coding Agents](../08-multi-agent-systems/07-coding-agents.md) — grounded self-correction in production.
- 📒 [Agents cheatsheet](../cheatsheets/agents-cheatsheet.md) · [Troubleshooting](../troubleshooting/error-reference.md).

## 📚 Interview Notes / Further Reading
- **Q: What makes self-correction reliable when pure self-reflection isn't?** *The feedback. Self-correction validates the output with a deterministic external tool (tests, compiler, schema, DB) and feeds the *exact* error back. The model fixes a located problem — something it's good at. Pure self-critique relies on the model's own opinion, which shares its blind spots and is unreliable on reasoning tasks.*
- **Q: Give three concrete self-correction loops.** *Code: generate → run tests → feed failures back. JSON: generate → validate against schema → feed validation errors back. SQL: generate → execute → feed DB errors back. All identical in shape; only the validator differs.*
- **Q: How do you keep the loop safe and terminating?** *Cap retries (1–3), escalate on exhaustion (human/fallback/raise), detect repeated identical errors to break early, and sandbox side effects (read-only DB, sandboxed code, HITL on writes).*
- **Q: A tool returns an error mid-agent-loop — how does self-correction apply?** *The tool's error is the grounded signal; the agent reads it as an observation and corrects its next action. That's ReAct with an error observation — self-correction built into the agent loop.*
- **Q: What if validation passes but the output is still wrong?** *Your validator is too weak — it doesn't capture the real requirement. Strengthen it (better tests, stricter schema, more rules). The loop is only as good as its check.*
- Sources: *Self-Refine* (Madaan et al., 2023); *Teaching LLMs to Self-Debug* (Chen et al., 2023); *LLMs Cannot Self-Correct Reasoning Yet* (Huang et al., 2023) — the contrast between grounded and ungrounded correction. Docs: [LangGraph](https://langchain-ai.github.io/langgraph/).
