# Project 05 — A Self-Correcting Coding Agent

> **Level:** 🔴 Advanced
> **Section:** 12-projects · **Prerequisites:** [Coding Agents](../08-multi-agent-systems/07-coding-agents.md), [Self-Correction](../05-reasoning-patterns/04-self-correction.md), [State Graphs](../06-langgraph-fundamentals/01-state-graphs.md)
> **You'll be able to:** build an agent that reads a repo, plans a change, edits files, runs the test suite, and *loops* on failures until tests pass — safely and with bounded iterations.

## 📌 What You'll Build

A **coding agent** that turns a natural-language task ("add input validation to `parse_config`") into a working, *test-verified* code change. The defining feature is a **grounded self-correction loop**: the agent doesn't just claim it fixed the bug — it runs the tests and uses the *actual* failure output as the next turn's context. An optional **reviewer agent** gates the final diff.

Goals:
- A small set of safe **repo/file tools** (read, list, write, search) scoped to a workspace.
- A **plan → edit → run-tests → fix** loop built as a `StateGraph` with a hard iteration cap.
- **Grounding in reality:** the loop's termination is decided by the test runner's exit code, not the model's opinion.
- A **reviewer** node that can request changes or approve.
- **Sandboxing & safety:** workspace jailing, command allow-listing, timeouts, and resource limits.

This is the difference between a *demo* ("here's code that might work") and a *tool* ("here's code that passes your tests").

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U["Task<br/>(NL instruction)"] --> P["Planner node<br/>LLM → step list"]
    P --> E["Editor node<br/>LLM + file tools"]
    E --> T["Test runner node<br/>sandboxed pytest"]
    T --> D{"Tests pass?"}
    D -- "no & under cap" --> F["Fixer node<br/>LLM sees failure output"]
    F --> E
    D -- "yes" --> R["Reviewer node<br/>LLM judges diff"]
    D -- "cap hit" --> X["Give up<br/>(report best attempt)"]
    R --> RD{"Approved?"}
    RD -- "no & under cap" --> F
    RD -- "yes" --> OUT["Final diff + summary"]

    subgraph Sandbox["🔒 Workspace sandbox"]
        FS["File tools<br/>(jailed to /workspace)"]
        SH["Shell runner<br/>(allow-list + timeout)"]
    end
    E -.uses.-> FS
    T -.uses.-> SH

    classDef llm fill:#dbeafe,stroke:#1e40af,color:#000
    classDef tool fill:#dcfce7,stroke:#166534,color:#000
    classDef decision fill:#fef9c3,stroke:#a16207,color:#000
    class P,E,F,R llm
    class FS,SH,T tool
    class D,RD decision
```
*Notice: every path back into editing flows through a **real test run**. The model never self-certifies success.*

---

## 🔄 Control Flow (state machine)

```mermaid
stateDiagram-v2
    [*] --> Planning
    Planning --> Editing: plan ready
    Editing --> Testing: files written
    Testing --> Reviewing: tests green
    Testing --> Fixing: tests red, iter < max
    Testing --> Failed: tests red, iter == max
    Fixing --> Editing: new patch proposed
    Reviewing --> Done: approved
    Reviewing --> Fixing: changes requested, iter < max
    Reviewing --> Failed: changes requested, iter == max
    Done --> [*]
    Failed --> [*]
```
*Notice: `iter` is a single shared counter — both failed tests and rejected reviews consume the same budget, guaranteeing termination.*

---

## 📁 Project File Tree

```
coding-agent/
├── .env                      # ANTHROPIC_API_KEY=...
├── pyproject.toml
├── agent/
│   ├── __init__.py
│   ├── state.py              # AgentState TypedDict
│   ├── sandbox.py            # workspace jail + safe shell runner
│   ├── tools.py              # read/list/write/search/run_tests tools
│   ├── nodes.py              # planner / editor / tester / fixer / reviewer
│   ├── graph.py              # StateGraph wiring + bounded loop
│   └── run.py                # CLI entrypoint
└── workspace/                # the target repo the agent edits (mounted)
    ├── calculator.py
    └── test_calculator.py
```

---

## 💻 Build It — Step by Step

### Step 1 — State

The state carries the task, the evolving plan, the latest test result (the **grounding signal**), the iteration counter, and a message log for the LLM nodes.

```python
# agent/state.py
from __future__ import annotations
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class TestResult(TypedDict):
    passed: bool
    returncode: int
    stdout: str
    stderr: str


class AgentState(TypedDict):
    # The user's instruction, e.g. "make divide() raise on division by zero"
    task: str
    # Free-form plan produced by the planner node
    plan: str
    # Files the agent has touched this run (path -> new content), for diffing
    touched: dict[str, str]
    # Latest test run — the loop's ground truth
    last_test: TestResult | None
    # Reviewer verdict
    review: Literal["approve", "revise", ""]
    review_notes: str
    # Bounded-loop counter — incremented on every test/review failure
    iterations: int
    max_iterations: int
    # Conversation for the LLM nodes (planner/editor/fixer share context)
    messages: Annotated[list[AnyMessage], add_messages]
    # Terminal status
    status: Literal["running", "done", "failed"]
```

> Why a single `iterations` counter shared by tests *and* reviews? Because either failure type can ping-pong forever. One budget = one guarantee of termination. See [Self-Correction](../05-reasoning-patterns/04-self-correction.md) for why grounding + a cap is the canonical recipe.

### Step 2 — The sandbox (this is the safety-critical part)

Never let an LLM write arbitrary paths or run arbitrary shell. We jail every file path inside a workspace root and run only an allow-listed command with a timeout and a captured environment.

```python
# agent/sandbox.py
from __future__ import annotations
import os
import shlex
import subprocess
from pathlib import Path


class Sandbox:
    """Confines all file + shell access to a single workspace directory."""

    # Only these executables may be invoked. Everything else is rejected.
    ALLOWED_CMDS = {"pytest", "python", "ruff"}

    def __init__(self, root: str, timeout: int = 60):
        self.root = Path(root).resolve()
        self.timeout = timeout
        if not self.root.is_dir():
            raise ValueError(f"workspace root not found: {self.root}")

    def _safe_path(self, rel: str) -> Path:
        """Resolve `rel` and refuse anything that escapes the jail."""
        # Reject absolute paths and traversal up-front.
        candidate = (self.root / rel).resolve()
        if not str(candidate).startswith(str(self.root)):
            raise PermissionError(f"path escapes workspace: {rel}")
        return candidate

    # ---- file ops -------------------------------------------------------
    def read(self, rel: str) -> str:
        return self._safe_path(rel).read_text(encoding="utf-8")

    def write(self, rel: str, content: str) -> str:
        p = self._safe_path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {rel} ({len(content)} bytes)"

    def listdir(self, rel: str = ".") -> list[str]:
        base = self._safe_path(rel)
        return [str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file()]

    # ---- shell ----------------------------------------------------------
    def run(self, command: str) -> subprocess.CompletedProcess:
        parts = shlex.split(command)
        if not parts or parts[0] not in self.ALLOWED_CMDS:
            raise PermissionError(f"command not allowed: {command!r}")
        # Minimal env: no inherited secrets, no network creds leaking in.
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.root)}
        return subprocess.run(
            parts,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=env,
            check=False,
        )
```

> 🔒 **In production, this is not enough.** A `subprocess` on the host shares the kernel. Real coding agents run the workspace inside a **disposable container** (Docker/Firecracker/`microsandbox`) with no network, a memory/CPU cap, and a read-only base image. The `Sandbox` class above is the *interface*; swap the backend for a container exec without touching the graph.

### Step 3 — Tools

We wrap the sandbox in `@tool`s so the editor LLM can call them. Each tool closes over a single `Sandbox` instance.

```python
# agent/tools.py
from __future__ import annotations
from langchain_core.tools import tool
from .sandbox import Sandbox


def make_tools(sandbox: Sandbox):
    @tool
    def list_files(subdir: str = ".") -> str:
        """List all files under the workspace (or a subdirectory)."""
        return "\n".join(sandbox.listdir(subdir)) or "(empty)"

    @tool
    def read_file(path: str) -> str:
        """Read a file's full contents. `path` is relative to the workspace."""
        try:
            return sandbox.read(path)
        except FileNotFoundError:
            return f"ERROR: {path} does not exist"

    @tool
    def write_file(path: str, content: str) -> str:
        """Overwrite a file with new content. Creates parent dirs if needed."""
        return sandbox.write(path, content)

    @tool
    def search(pattern: str) -> str:
        """Find files whose contents contain `pattern` (plain substring)."""
        hits = []
        for f in sandbox.listdir("."):
            try:
                if pattern in sandbox.read(f):
                    hits.append(f)
            except (UnicodeDecodeError, FileNotFoundError):
                continue
        return "\n".join(hits) or "no matches"

    return [list_files, read_file, write_file, search]
```

### Step 4 — Nodes

Each node is a pure function `State -> partial State`. The planner and editor are LLM-driven; the tester is deterministic.

```python
# agent/nodes.py
from __future__ import annotations
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from .state import AgentState, TestResult
from .sandbox import Sandbox
from .tools import make_tools

LLM = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


# ---- Planner -----------------------------------------------------------
PLANNER_SYS = (
    "You are a senior engineer. Given a coding task and the repo file list, "
    "write a SHORT numbered plan (3-6 steps) describing which files to change "
    "and how. Do not write code yet."
)


def planner_node(state: AgentState, sandbox: Sandbox) -> dict:
    files = "\n".join(sandbox.listdir("."))
    msg = LLM.invoke([
        SystemMessage(PLANNER_SYS),
        HumanMessage(f"TASK:\n{state['task']}\n\nFILES:\n{files}"),
    ])
    return {"plan": msg.content, "messages": [msg]}


# ---- Editor ------------------------------------------------------------
EDITOR_SYS = (
    "You are editing a repository to satisfy the task. Use the file tools to "
    "read what you need, then WRITE the changed files via write_file. "
    "Make the smallest change that makes the tests pass. "
    "When you have written all needed files, reply with the single word DONE."
)


def make_editor(sandbox: Sandbox):
    tools = make_tools(sandbox)
    llm_with_tools = LLM.bind_tools(tools)
    tool_node = ToolNode(tools)

    def editor_node(state: AgentState) -> dict:
        # Seed context on first entry; subsequent entries reuse message history
        history = state["messages"]
        if not any(getattr(m, "content", "") == "__EDIT_PRIMED__" for m in history):
            primer = HumanMessage(
                f"PLAN:\n{state['plan']}\n\nBegin editing now."
            )
            history = history + [SystemMessage(EDITOR_SYS), primer]

        ai = llm_with_tools.invoke(history)
        new_msgs = [ai]

        # If the model called tools, execute them and capture which files changed
        touched = dict(state.get("touched", {}))
        if ai.tool_calls:
            results = tool_node.invoke({"messages": [ai]})
            new_msgs.extend(results["messages"])
            for call in ai.tool_calls:
                if call["name"] == "write_file":
                    p = call["args"]["path"]
                    touched[p] = call["args"]["content"]
        return {"messages": new_msgs, "touched": touched}

    return editor_node


def editor_should_continue(state: AgentState) -> str:
    """Loop the editor on tool calls; advance to testing when it says DONE."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "editor"   # keep calling tools
    return "tester"


# ---- Tester (deterministic ground truth) -------------------------------
def make_tester(sandbox: Sandbox):
    def tester_node(state: AgentState) -> dict:
        try:
            cp = sandbox.run("pytest -q")
            result: TestResult = {
                "passed": cp.returncode == 0,
                "returncode": cp.returncode,
                "stdout": cp.stdout[-4000:],   # cap context size
                "stderr": cp.stderr[-2000:],
            }
        except Exception as exc:  # timeout, etc.
            result = {"passed": False, "returncode": -1,
                      "stdout": "", "stderr": f"runner error: {exc}"}
        return {"last_test": result}

    return tester_node


# ---- Fixer -------------------------------------------------------------
FIXER_SYS = (
    "Your last edit did not satisfy the task. Below is the REAL test output. "
    "Diagnose the failure and use the file tools to fix it. Reply DONE when done."
)


def make_fixer(sandbox: Sandbox):
    editor = make_editor(sandbox)

    def fixer_node(state: AgentState) -> dict:
        t = state["last_test"]
        notes = state.get("review_notes", "")
        feedback = HumanMessage(
            f"{FIXER_SYS}\n\nTEST STDOUT:\n{t['stdout']}\n\n"
            f"TEST STDERR:\n{t['stderr']}\n\nREVIEWER NOTES:\n{notes or '(none)'}"
        )
        bumped = {"iterations": state["iterations"] + 1}
        # Reuse the editor by appending fresh feedback, then run one editor turn
        delta = editor({**state, "messages": state["messages"] + [feedback]})
        delta["messages"] = [feedback] + delta["messages"]
        delta.update(bumped)
        return delta

    return fixer_node


# ---- Reviewer ----------------------------------------------------------
class Review(BaseModel):
    verdict: str = Field(description="'approve' or 'revise'")
    notes: str = Field(description="Specific, actionable feedback if revising.")


def reviewer_node(state: AgentState) -> dict:
    diff = "\n\n".join(f"### {p}\n{c[:2000]}" for p, c in state["touched"].items())
    structured = LLM.with_structured_output(Review)
    r = structured.invoke([
        SystemMessage(
            "You are a strict code reviewer. Tests already pass. Approve only "
            "if the change is correct, minimal, and matches the task. Otherwise revise."
        ),
        HumanMessage(f"TASK:\n{state['task']}\n\nCHANGED FILES:\n{diff}"),
    ])
    return {"review": r.verdict, "review_notes": r.notes}
```

### Step 5 — Wire the graph (the bounded loop)

```python
# agent/graph.py
from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState
from .sandbox import Sandbox
from .nodes import (
    planner_node, make_editor, editor_should_continue,
    make_tester, make_fixer, reviewer_node,
)


def route_after_test(state: AgentState) -> str:
    if state["last_test"]["passed"]:
        return "reviewer"
    if state["iterations"] >= state["max_iterations"]:
        return "fail"
    return "fixer"


def route_after_review(state: AgentState) -> str:
    if state["review"] == "approve":
        return "done"
    if state["iterations"] >= state["max_iterations"]:
        return "fail"
    return "fixer"


def finalize(state: AgentState) -> dict:
    return {"status": "done" if state["review"] == "approve" else "failed"}


def build_graph(workspace: str):
    sandbox = Sandbox(workspace)
    editor = make_editor(sandbox)
    tester = make_tester(sandbox)
    fixer = make_fixer(sandbox)

    g = StateGraph(AgentState)
    g.add_node("planner", lambda s: planner_node(s, sandbox))
    g.add_node("editor", editor)
    g.add_node("tester", tester)
    g.add_node("fixer", fixer)
    g.add_node("reviewer", reviewer_node)
    g.add_node("finalize", finalize)

    g.add_edge(START, "planner")
    g.add_edge("planner", "editor")
    # Editor loops on its own tool calls, then hands off to the tester
    g.add_conditional_edges("editor", editor_should_continue,
                            {"editor": "editor", "tester": "tester"})
    g.add_conditional_edges("tester", route_after_test,
                            {"reviewer": "reviewer", "fixer": "fixer", "fail": "finalize"})
    g.add_edge("fixer", "editor")
    g.add_conditional_edges("reviewer", route_after_review,
                            {"done": "finalize", "fixer": "fixer", "fail": "finalize"})
    g.add_edge("finalize", END)

    # Checkpointer lets you inspect/resume; also enables HITL later.
    return g.compile(checkpointer=MemorySaver())
```

### Step 6 — CLI entrypoint

```python
# agent/run.py
from __future__ import annotations
import sys
from dotenv import load_dotenv
from .graph import build_graph

load_dotenv()


def main():
    workspace = sys.argv[1] if len(sys.argv) > 1 else "workspace"
    task = sys.argv[2] if len(sys.argv) > 2 else \
        "Make divide() raise ValueError on division by zero."

    app = build_graph(workspace)
    init = {
        "task": task, "plan": "", "touched": {}, "last_test": None,
        "review": "", "review_notes": "", "iterations": 0,
        "max_iterations": 6, "messages": [], "status": "running",
    }
    # recursion_limit guards against any unforeseen cycle in the graph itself.
    final = app.invoke(init, config={"configurable": {"thread_id": "run-1"},
                                      "recursion_limit": 60})

    print("\n=== RESULT ===")
    print("status:", final["status"])
    print("iterations used:", final["iterations"])
    print("tests passed:", final["last_test"]["passed"] if final["last_test"] else "n/a")
    print("review:", final["review"], "-", final["review_notes"])
    print("files touched:", list(final["touched"]))


if __name__ == "__main__":
    main()
```

---

## ▶️ Setup & Run

```bash
# 1. Install
pip install -U langgraph langchain-anthropic langchain-core pydantic python-dotenv pytest
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

# 2. Create a target repo to fix
mkdir -p workspace
cat > workspace/calculator.py <<'PY'
def divide(a, b):
    return a / b          # bug: no guard on b == 0
PY
cat > workspace/test_calculator.py <<'PY'
import pytest
from calculator import divide

def test_ok():
    assert divide(6, 3) == 2

def test_zero():
    with pytest.raises(ValueError):
        divide(1, 0)
PY

# 3. Run the agent
python -m agent.run workspace "Make divide() raise ValueError on division by zero."
```

### Sample output

```
=== RESULT ===
status: done
iterations used: 1
tests passed: True
review: approve - Minimal, correct guard added; matches the task and tests.
files touched: ['calculator.py']
```

`workspace/calculator.py` now reads:

```python
def divide(a, b):
    if b == 0:
        raise ValueError("division by zero")
    return a / b
```

The key point: on the first attempt the agent might have written `raise ZeroDivisionError`. The test for `ValueError` would fail, the **fixer node would see the real pytest output**, and the *second* loop would correct it. That feedback is what makes this an agent rather than a single-shot generator.

---

## 📊 Evaluation Approach

Coding agents are uniquely *checkable* — the test suite is a built-in oracle. Evaluate on a held-out task set:

| Metric | How to measure |
|---|---|
| **pass@1 / pass@k** | Fraction of tasks where tests go green within 1 / k loop iterations |
| **Iterations-to-green** | Mean loop count; rising = degrading reasoning or weak feedback |
| **Diff minimality** | Lines changed vs. a gold patch (penalize drive-by edits) |
| **Regression rate** | Did the change break *other* previously-passing tests? Run full suite, not just the new test |
| **Reviewer agreement** | Does the reviewer's verdict correlate with human judgment? |

Build a dataset of `(repo_snapshot, task, hidden_tests)` triples and run them through [LangSmith](../10-observability-and-evaluation/01-langsmith.md) as an experiment. Use SWE-bench-style tasks for a realistic bar. See [Evaluation Frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md).

---

## 🏭 Productionization Notes

- **Container the sandbox.** Replace `subprocess` with `docker exec` into a per-run, network-disabled container with CPU/memory limits and a wall-clock timeout. The agent should never touch the host FS.
- **Diff-based edits.** For large files, have the editor emit unified diffs (apply with `patch`) instead of full-file rewrites — cheaper tokens and a smaller blast radius.
- **Git as the unit of work.** Run each task on a fresh branch; the final artifact is a PR. Commit per loop iteration so you can bisect what the agent did.
- **Tool-call budget + token budget**, not just iteration cap. A single editor turn can fan out many tool calls; cap those too.
- **Cost control.** Planner/reviewer can be a cheaper model; the editor/fixer needs the strongest model. See [Cost Optimization](../11-production/04-cost-optimization.md).
- **Observability.** Trace every node and tool call. The most useful artifact for debugging a stuck loop is the *sequence of test outputs* over iterations.
- **HITL gate.** Before the agent can push or open a PR, require human approval via an `interrupt` — see [Project 09](./09-long-running-agent-workflow.md) and [Human Approval Flows](../07-langgraph-advanced/09-human-approval-flows.md).

## 🚀 Extensions

1. **Static analysis in the loop.** Add `ruff`/`mypy` as a second grounding signal alongside pytest.
2. **Multi-file planning.** Have the planner emit a dependency-ordered file list and edit them in topological order.
3. **Retrieval over the repo.** For large codebases, add a code-RAG retriever so the editor reads only relevant files. See [Agentic RAG](../02-rag/08-agentic-rag.md).
4. **Parallel candidate patches.** Generate N independent fixes, run all test suites, keep the best (a "best-of-N" wrapper around the loop).
5. **Reviewer as a separate agent** with its own tools (run the linter, check git blame) — see [Coding Agents](../08-multi-agent-systems/07-coding-agents.md).

## 🐛 Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loop never ends | Test exit code not captured, or counter not incremented in `fixer` | Verify `returncode`; ensure `iterations` bumps on every failure path |
| Agent "fixes" by deleting the test | No constraint on which files it may edit | Make `test_*.py` read-only in the sandbox; flag test edits in review |
| Tests pass locally, fail in CI | Env differences (no jail in dev) | Always run the suite inside the same container you'll ship |
| Huge token bills | Full-file rewrites + giant stdout in context | Cap stdout (`[-4000:]`), use diffs, summarize old failures |
| `PermissionError: path escapes workspace` | Model emitted `../` or absolute path | Working as intended — the jail caught it; tighten the prompt |

## 🎯 Key Takeaways

- A coding agent is a **plan → edit → test → fix loop grounded by real test results**, not a fancy code generator.
- **Termination is non-negotiable:** a single shared iteration counter across test *and* review failures, plus LangGraph's `recursion_limit`.
- **Safety lives in the sandbox layer**, decoupled from the graph — start with path-jailing + command allow-listing, graduate to containers.
- The reviewer adds a *quality* gate on top of the *correctness* gate the tests already provide.

## 🔗 Related Topics

- [Coding Agents](../08-multi-agent-systems/07-coding-agents.md) — multi-agent coding architectures
- [Self-Correction](../05-reasoning-patterns/04-self-correction.md) — the grounding/loop pattern in depth
- [Retry Loops](../07-langgraph-advanced/05-retry-loops.md) · [Reflection Loops](../07-langgraph-advanced/07-reflection-loops.md)
- [Project 09 — Long-Running Workflow](./09-long-running-agent-workflow.md) — add durability + HITL approval

## 📚 Interview Notes

- *"How do you keep a coding agent from looping forever?"* — Bounded iteration counter shared across all failure paths + `recursion_limit`; terminate on cap and report the best attempt.
- *"What makes a coding agent trustworthy?"* — It self-corrects against *executed* tests, not self-reported success; the loop is grounded in an external oracle.
- *"How do you sandbox it?"* — Path jail + command allow-list at minimum; a disposable, network-less, resource-capped container in production.
