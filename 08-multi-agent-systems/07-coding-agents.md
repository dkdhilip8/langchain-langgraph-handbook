# Coding Agents

> **Level:** 🔴 Advanced
> **Section:** 08-multi-agent-systems · **Prerequisites:** [02 · Supervisor Patterns](./02-supervisor-patterns.md), [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md), [05 · Self-Correction](../05-reasoning-patterns/04-self-correction.md), [07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md), [07 · Human Approval](../07-langgraph-advanced/09-human-approval-flows.md)
> **You'll be able to:** design a coding agent system — planning, file/repo tools, an edit → test → fix self-correction loop grounded by *running the tests*, an optional reviewer, and sandboxing/safety.

## 📌 What You'll Learn

- Why coding agents are the **purest** example of grounded self-correction (the world tells you if you're right).
- The architecture: **planner**, **editor**, a **test runner** as the ground-truth oracle, a **fixer** loop, and an optional **reviewer**.
- How the **edit → test → fix** loop works as a LangGraph state machine and why it beats one-shot generation.
- File/repo tools an agent needs, and how to keep them **safe** (sandboxing, scoping, approval gates).
- Where to put **humans in the loop** and how to bound the loop so it terminates.

> 🧩 **This is a design + partial-implementation lesson.** We build the architecture and the core loop here. The full, runnable, production build lives in **[Projects · 05 — Coding Agent](../12-projects/05-coding-agent.md)**.

---

## 🧠 Intuition First (Why This Exists)

Ask an LLM to "fix this bug" and it confidently rewrites a function. Is it correct? *Neither you nor the model knows* — until you run the tests. A one-shot code generator is a guess. What makes a coding agent actually useful is that it can **act and then check its own work against an objective oracle**: the test suite, the compiler, the type checker, the linter. Those tools don't flatter the model. They say *pass* or *fail*.

> 🧠 **Analogy.** A junior developer who writes code and immediately throws it over the wall is risky. A junior who writes code, *runs the tests*, reads the failure, fixes it, and runs them again — looping until green — is trustworthy. The whole point of a coding agent is to build the second junior, not the first. The test runner is the senior reviewer who never gets tired.

This is why coding is the flagship of [self-correction](../05-reasoning-patterns/04-self-correction.md): unlike open-ended writing, code has a **cheap, automatic, objective verifier**. That verifier is what closes the loop and turns a guess into a grounded result.

The structural wins:

- **Grounded correction** — fixes are driven by real test output, not the model's self-assessment.
- **Specialization** — a planner that thinks in steps, an editor that thinks in diffs, a reviewer that thinks in critiques.
- **Safety** — file mutations and command execution are gated and sandboxed, not trusted blindly.

---

## 🏗️ Mental Model: The Coding Architecture

```mermaid
flowchart TD
    U["👤 Task: 'Fix failing checkout test'"] --> PLAN["🧭 Planner<br/>break into steps; locate files"]
    PLAN --> EDIT["✏️ Editor<br/>read files, propose & apply edits"]
    EDIT --> TEST["🧪 Test Runner (oracle)<br/>run tests / build / typecheck"]
    TEST -->|"❌ failing"| FIX["🔧 Fixer<br/>read failure, revise edits"]
    FIX --> TEST
    TEST -->|"✅ passing"| REVIEW{"👀 Reviewer (optional)<br/>quality / security critique"}
    REVIEW -->|"changes requested"| EDIT
    REVIEW -->|"approved"| HUMAN{"🙋 Human approval?"}
    HUMAN -->|"approve"| DONE["✅ Commit / open PR"]
    HUMAN -->|"reject"| EDIT

    classDef plan fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#dcfce7,stroke:#15803d,color:#000
    classDef oracle fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef gate fill:#fee2e2,stroke:#b91c1c,color:#000
    class PLAN plan
    class EDIT,FIX worker
    class TEST oracle
    class REVIEW,HUMAN gate
    class DONE worker
```
*Notice the **test runner is the hub of the inner loop** — every edit is immediately judged by it, and the fixer only sees real failures. The reviewer and the human approval gate are quality/safety layers *outside* the test loop. This is a supervisor-flavored design where the "supervisor" decision is mostly "did the tests pass?"*

### The roles

| Role | Job | Grounded by |
|---|---|---|
| **Planner** | Decompose the task; locate relevant files | repo structure, grep/search |
| **Editor** | Read files, produce minimal edits (diffs), apply them | the actual file contents |
| **Test Runner** | Run tests/build/typecheck; return pass/fail + output | **the real toolchain** (the oracle) |
| **Fixer** | Read the failure output, revise the edit | the test failure text |
| **Reviewer** (optional) | Critique for quality/security beyond "tests pass" | diff + standards |

---

## ⚙️ How It Works: The Edit → Test → Fix Loop

The heart of a coding agent is a tight self-correction loop. This state diagram *is* the lesson:

```mermaid
stateDiagram-v2
    [*] --> Planning
    Planning --> Editing: steps + target files
    Editing --> Testing: edits applied
    Testing --> Reviewing: tests PASS
    Testing --> Fixing: tests FAIL
    Fixing --> Testing: revised edits applied
    Fixing --> Escalate: attempts == MAX (give up cleanly)
    Reviewing --> Editing: changes requested
    Reviewing --> Done: approved
    Escalate --> [*]
    Done --> [*]
```
*Notice the two exits from `Fixing`: tests go green (→ review) or the attempt ceiling is hit (→ escalate to a human). As [coordination](./05-multi-agent-coordination.md#-termination--consensus) demands, the loop has a hard brake — you never let a coding agent retry forever against a test it can't satisfy.*

```mermaid
sequenceDiagram
    autonumber
    participant P as Planner
    participant E as Editor
    participant T as Test Runner
    participant F as Fixer
    P->>E: plan + target files
    E->>T: apply edit, run tests
    T-->>F: ❌ 2 failed: AssertionError line 42
    F->>T: revise edit, run tests
    T-->>F: ❌ 1 failed: ImportError
    F->>T: revise edit, run tests
    T-->>E: ✅ all passed
    Note over E,T: loop is GROUNDED — every step judged by real test output
```
*Notice the fixer never guesses in the dark — each iteration it reads the *actual* failure (`AssertionError line 42`, then `ImportError`) and targets it. That feedback grounding is the entire reason the loop converges.*

---

## 💻 Code: The Coding-Agent Skeleton

### State

```python
from typing import Annotated, TypedDict
from operator import add
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class CodingState(TypedDict):
    task: str                                       # what to build/fix
    plan: list[str]                                 # planner's steps
    edits: Annotated[list[dict], add]               # history of applied edits
    test_output: str                                # latest test runner result
    tests_pass: bool                                # the oracle's verdict
    attempts: int                                   # fix-loop guard — termination
    messages: Annotated[list[AnyMessage], add_messages]
```

### File & test tools (the agent's hands)

```python
import subprocess
from pathlib import Path
from langchain_core.tools import tool

REPO_ROOT = Path("/sandbox/repo").resolve()  # scoped, sandboxed workspace


def _safe_path(rel: str) -> Path:
    """Resolve a path and REFUSE to escape the sandbox (no ../../etc/passwd)."""
    p = (REPO_ROOT / rel).resolve()
    if not str(p).startswith(str(REPO_ROOT)):
        raise ValueError(f"Path escapes sandbox: {rel}")
    return p


@tool
def read_file(path: str) -> str:
    """Read a file from the repo."""
    return _safe_path(path).read_text()


@tool
def write_file(path: str, content: str) -> str:
    """Overwrite a file in the repo with new content."""
    _safe_path(path).write_text(content)
    return f"Wrote {path}"


@tool
def run_tests(test_path: str = "") -> dict:
    """Run the test suite (the ground-truth oracle). Returns pass/fail + output."""
    proc = subprocess.run(
        ["pytest", "-q", test_path or "."],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300,
    )
    return {"passed": proc.returncode == 0, "output": proc.stdout + proc.stderr}
```

> 🔒 Every tool runs inside a **scoped sandbox** and `_safe_path` blocks path traversal. The test runner has a timeout. These are not optional — see [Safety](#-sandboxing--safety) below.

### Planner, Editor, Test node, Fixer

```python
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


class Plan(BaseModel):
    steps: list[str] = Field(description="Ordered steps to accomplish the task.")


def planner(state: CodingState) -> dict:
    plan = llm.with_structured_output(Plan).invoke(
        f"Task: {state['task']}\nProduce a short ordered plan to accomplish it."
    )
    return {"plan": plan.steps, "attempts": 0}


# The editor is a ReAct agent that can read and write files.
editor_agent = create_react_agent(
    model=llm,
    tools=[read_file, write_file],
    prompt=(
        "You are a careful software engineer. Make the SMALLEST edit that "
        "accomplishes the step. Read before you write. Do not touch unrelated code."
    ),
)


def editor(state: CodingState) -> dict:
    context = state.get("test_output", "")  # on a fix pass, the failure feeds in
    prompt = f"Task: {state['task']}\nPlan: {state['plan']}\n"
    if context:
        prompt += f"\nThe previous attempt failed tests:\n{context}\nFix it."
    result = editor_agent.invoke({"messages": [("user", prompt)]})
    return {"messages": result["messages"], "edits": [{"summary": result['messages'][-1].content[:200]}]}


def test_node(state: CodingState) -> dict:
    """Run the oracle. This verdict drives the whole loop."""
    res = run_tests.invoke({"test_path": ""})
    return {"tests_pass": res["passed"], "test_output": res["output"],
            "attempts": state["attempts"] + 1}
```

### The loop router (with a hard brake)

```python
MAX_ATTEMPTS = 5

def route_after_test(state: CodingState) -> str:
    if state["tests_pass"]:
        return "review"                 # green → quality gate
    if state["attempts"] >= MAX_ATTEMPTS:
        return "escalate"               # give up cleanly → human
    return "fix"                        # red → loop back to editor (as fixer)
```

### Wiring the graph

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(CodingState)
builder.add_node("planner", planner)
builder.add_node("editor", editor)       # also serves as the "fixer" on re-entry
builder.add_node("test", test_node)
builder.add_node("review", reviewer)     # optional, defined below
builder.add_node("escalate", escalate_to_human)

builder.add_edge(START, "planner")
builder.add_edge("planner", "editor")
builder.add_edge("editor", "test")
builder.add_conditional_edges(
    "test", route_after_test,
    {"fix": "editor", "review": "review", "escalate": "escalate"},
)
builder.add_edge("review", END)
builder.add_edge("escalate", END)

coding_graph = builder.compile()
```

### Optional Reviewer (quality beyond "it passes")

```python
class Review(BaseModel):
    approved: bool
    comments: list[str] = Field(default_factory=list)


def reviewer(state: CodingState) -> dict:
    """Tests passing ≠ good code. Critique for clarity, security, edge cases."""
    r = llm.with_structured_output(Review).invoke(
        f"The tests pass. Review the changes for quality, security, and edge cases.\n"
        f"Task: {state['task']}\nEdits: {state['edits']}"
    )
    # In a fuller build, !approved would route back to the editor (bounded).
    return {"messages": [("assistant", f"Review: {r.comments}")]}
```

This is the architectural skeleton. The [project build](../12-projects/05-coding-agent.md) adds real diff/patch tools, grep/repo navigation, git integration (branch + PR), streaming, checkpointing for long tasks, and a richer reviewer loop.

---

## 🔒 Sandboxing & Safety

A coding agent **mutates files and runs commands** — the highest-stakes tool surface in this whole handbook. Treat it like running untrusted code, because effectively you are.

```mermaid
flowchart LR
    A["Agent tool call"] --> G{"Safety gate"}
    G -->|"path in sandbox?"| P["✅ allowed dir"]
    G -->|"escapes sandbox"| BLOCK1["⛔ reject (traversal)"]
    G -->|"command on allowlist?"| C["✅ pytest/build"]
    G -->|"arbitrary shell"| BLOCK2["⛔ reject / require approval"]
    P --> EXEC["Execute in container<br/>(timeout, no network*)"]
    C --> EXEC

    classDef block fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef ok fill:#dcfce7,stroke:#15803d,color:#000
    class BLOCK1,BLOCK2 block
    class P,C,EXEC ok
```
*Notice the layered defense: path scoping, command allowlisting, container isolation, timeouts, and (often) no network. No single control is enough.*

Safety checklist:

- **Sandbox the workspace.** Run in a container/VM; scope file access to one repo dir; block path traversal (`_safe_path`).
- **Allowlist commands.** Permit `pytest`/`tsc`/`build`; forbid arbitrary shell, or route it through a human-approval interrupt.
- **Timeouts on everything.** Tests and builds must not hang forever.
- **No secrets in the sandbox.** The agent should never see prod credentials.
- **Human approval for destructive/irreversible actions** — committing, pushing, deleting — via a LangGraph `interrupt` ([Human Approval](../07-langgraph-advanced/09-human-approval-flows.md)).
- **Bound the loop.** `MAX_ATTEMPTS` + escalate, so a coding agent can never grind forever on an unsatisfiable test.

---

## 🌍 Real-World Connection

This is the architecture behind modern AI coding tools and SWE-agent-style systems that resolve real GitHub issues: clone the repo into a sandbox, locate the relevant files, edit, **run the actual test suite**, read the failures, fix, and loop until the suite is green — then open a PR for human review. The benchmark results that matter (SWE-bench and friends) are driven almost entirely by the quality of that grounded edit → test → fix loop, not by raw one-shot generation. The lesson generalizes: *any* task with a cheap automatic verifier (SQL that must run, config that must validate, infra that must `plan` cleanly) can use this same loop.

---

## ✅ Best Practices

- **Ground every iteration in the real oracle.** Run actual tests/builds; never let the model self-grade correctness.
- **Smallest viable edit.** Constrain the editor to minimal, targeted diffs — easier to test, review, and revert.
- **Feed the failure back verbatim.** The fixer should see the exact test output, not a paraphrase.
- **Sandbox + allowlist + timeouts.** Defense in depth on the tool surface.
- **Human gate on irreversible actions** (commit/push/delete) via `interrupt`.
- **Hard attempt ceiling** with a clean escalation path.
- **Optional reviewer** for quality/security that tests can't catch.

## ❌ Anti-Patterns

- **One-shot generation, no verification.** The defining failure — code that "looks right" and is never run.
- **Unbounded fix loop.** Retrying forever against a test the agent can't satisfy → burned budget, no result.
- **Unscoped file/shell access.** Letting the agent write anywhere or run arbitrary commands.
- **Trusting "tests pass" as "good code."** Tests can be weak; that's what the reviewer is for.
- **Auto-committing without a human gate** on anything that touches a real branch.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Agent claims "fixed" but tests still fail | Model self-grading instead of running tests | Make the `test` node the only source of `tests_pass` |
| Loop never ends | No attempt ceiling | Add `MAX_ATTEMPTS` + escalate route |
| Edits keep breaking unrelated code | Editor making sweeping changes | Constrain prompt to minimal diffs; review the diff |
| Fixer repeats the same failed edit | Failure output not fed back, or fed back stale | Pass the latest `test_output` into the editor on each fix |
| Agent escapes the repo dir | No path scoping | Enforce `_safe_path`; block `..` traversal |
| Hung run | No command timeout | Add `timeout=` to all `subprocess` calls |
| Dangerous command executed | No allowlist / approval | Allowlist commands; `interrupt` for the rest |

## 🛠️ Exercise / Mini-Challenge

1. **Build the loop.** Wire planner → editor → test → (fix↺ / review) on a tiny repo with one intentionally failing test. Confirm the agent edits, runs tests, reads the failure, fixes, and reaches green.
2. **Add the brake.** Give it a test it *cannot* satisfy. Confirm it stops after `MAX_ATTEMPTS` and routes to `escalate` instead of looping forever.
3. **Add a human gate.** Insert a LangGraph `interrupt` before a (stubbed) `commit` step so a human must approve before anything is "committed." ([Human Approval](../07-langgraph-advanced/09-human-approval-flows.md))
4. **Stretch:** harden `_safe_path` and prove a `read_file("../../etc/passwd")` call is rejected.

## 🎯 Key Takeaways

- Coding agents are the flagship of **grounded self-correction**: the test runner is an objective oracle that closes the loop.
- The core is the **edit → test → fix** loop — every iteration judged by *real* test output, bounded by an attempt ceiling.
- Roles: **planner**, **editor/fixer**, **test runner** (oracle), optional **reviewer**, plus a **human gate** on irreversible actions.
- **Safety is non-negotiable**: sandbox, scope paths, allowlist commands, timeouts, approval interrupts.
- Full runnable build: **[Projects · 05 — Coding Agent](../12-projects/05-coding-agent.md)**.

## 🔗 Related Topics

- [05 · Self-Correction](../05-reasoning-patterns/04-self-correction.md) — the loop this design industrializes.
- [05 · Planning](../05-reasoning-patterns/02-planning.md) — the planner step.
- [07 · Retry Loops](../07-langgraph-advanced/05-retry-loops.md) · [07 · Evaluation Loops](../07-langgraph-advanced/06-evaluation-loops.md) — the loop mechanics & grounding.
- [07 · Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md) — gating destructive actions with `interrupt`.
- [05 · Multi-Agent Coordination](./05-multi-agent-coordination.md) — termination & safety discipline.
- [06 · Research Agents](./06-research-agents.md) — the sibling design (grounded by citations rather than tests).
- **Full build:** [Projects · 05 — Coding Agent](../12-projects/05-coding-agent.md).

## 📚 Interview Notes / Further Reading

- **"What makes a coding agent better than one-shot code generation?"** The grounded edit → test → fix loop: it acts, runs the real test suite, reads the failure, and corrects — verification by an objective oracle, not the model's own confidence.
- **"How do you stop the fix loop from running forever?"** A hard attempt ceiling plus a clean escalation path to a human; never trust the model to declare "done."
- **"What are the safety controls for a coding agent?"** Sandboxed/containerized workspace, path scoping (no traversal), command allowlisting, timeouts, no secrets, and human-approval interrupts on irreversible actions (commit/push/delete).
- **"Tests pass — are you done?"** Not necessarily; tests can be weak or miss security/edge cases. That's the reviewer's job, and ultimately a human PR review.
- Docs: [LangGraph human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/), [agentic concepts](https://langchain-ai.github.io/langgraph/concepts/agentic_concepts/).
