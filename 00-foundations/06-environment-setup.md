# Environment Setup

> **Level:** 🟢 Beginner
> **Section:** 00-foundations · **Prerequisites:** Python installed; a terminal; an API key from at least one model provider
> **You'll be able to:** stand up a clean, reproducible LangChain/LangGraph environment on any OS, store keys safely, verify everything works, and lay out a project sensibly.

## 📌 What You'll Learn
- Which **Python version** to use and why.
- How to create an **isolated environment** with `venv`, `uv`, or `poetry`.
- The exact **install set** used throughout this handbook.
- How to manage **API keys** with a `.env` file and `python-dotenv` — never hard-coded.
- The **LangSmith** environment variables for free tracing.
- A **smoke test** that confirms your setup end-to-end.
- A **recommended project structure** and a **common-errors → fixes** table.

## 🧠 Intuition First (Why This Exists)

You're about to install a stack with many moving parts — a core library, provider packages, a vector store, an orchestration engine, an observability client — and run code that hits paid APIs with secret keys. Two things go wrong constantly for beginners: **dependency soup** (packages installed globally collide across projects and break each other) and **leaked keys** (an API key hard-coded in a script gets committed to git and ends up on the internet). This lesson exists to make both impossible-by-default before you write a single line of real code.

> 🧠 **Analogy:** A virtual environment is a **clean, sealed workshop** for one project — its own tools, its own versions, no contamination from the workshop next door. A `.env` file is the **locked drawer** where you keep the keys to the building: you reference them when you need them, but they never get taped to the wall (committed to the repo) for anyone to copy.

Get this right once and everything in the rest of the handbook "just runs." Get it wrong and you'll spend your first hour fighting `ImportError`s and `AuthenticationError`s instead of learning.

## 🏗️ Mental Model — The Setup Pipeline

```mermaid
flowchart LR
    A["1 · Python 3.10+"] --> B["2 · Isolated env<br/>(venv / uv / poetry)"]
    B --> C["3 · Install the stack<br/>(pip install ...)"]
    C --> D["4 · Secrets in .env<br/>(+ python-dotenv)"]
    D --> E["5 · LangSmith vars<br/>(optional tracing)"]
    E --> F["6 · Smoke test<br/>(prove it works)"]
    F --> G["✅ Ready to build"]

    classDef step fill:#d4f4dd,stroke:#2e7d32,color:#000
    class A,B,C,D,E,F step
```

*Notice the order is deliberate: isolate **before** you install (so packages land in the sandbox, not globally), and store secrets **before** you run anything (so a real key never sneaks into source). The smoke test is the gate — don't proceed to [section 01](../01-langchain-core/) until it passes.*

## ⚙️ How It Works

### Step 1 — Python version

Use **Python 3.10 or newer** (3.11+ is a great default). Modern LangChain/LangGraph target 3.10+, and several examples in this handbook use `match`/`case` and modern typing (`X | Y`) that need 3.10+.

```bash
python --version
# or, on systems where `python` is Python 2:
python3 --version
# Expected: Python 3.10.x  (or newer)
```

If you don't have it: install from [python.org](https://www.python.org/downloads/), or use a manager (`pyenv` on macOS/Linux, the official installer or `winget install Python.Python.3.12` on Windows).

> 🐛 On Windows, the launcher `py -3.12` lets you target a specific version explicitly. On macOS, the system Python can be old — prefer a `pyenv`- or Homebrew-managed Python over `/usr/bin/python3`.

### Step 2 — Create an isolated environment

Pick **one** of these. They achieve the same goal; choose by preference.

```mermaid
flowchart TB
    Q{"Which tool?"}
    Q -->|"built-in, zero extra installs,<br/>simplest"| V["venv<br/>(recommended to start)"]
    Q -->|"very fast, modern,<br/>one tool for env + installs"| U["uv"]
    Q -->|"full dependency mgmt,<br/>lockfiles, publishing"| P["poetry"]

    classDef opt fill:#fff3cd,stroke:#f57f17,color:#000
    class V,U,P opt
```

*Notice all three give you an **isolated** environment; the difference is speed and how much project/dependency management they layer on. `venv` ships with Python and is the lowest-friction starting point; `uv` is dramatically faster and increasingly popular; `poetry` adds lockfiles and packaging if you need them.*

#### Option A — `venv` (built in; recommended to start)

```bash
# Create the environment in a folder called .venv
python -m venv .venv

# Activate it:
# macOS / Linux (bash/zsh):
source .venv/bin/activate

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Windows (cmd.exe):
.venv\Scripts\activate.bat

# Your prompt now shows (.venv). Upgrade pip inside it:
python -m pip install --upgrade pip
```

> 🐛 **Windows PowerShell execution policy:** if `Activate.ps1` is blocked, run once:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
> then re-activate. To leave an environment later, type `deactivate`.

#### Option B — `uv` (fast, modern)

```bash
# Install uv (see https://docs.astral.sh/uv/ for OS-specific installers), then:
uv venv                       # creates .venv
source .venv/bin/activate     # (or the Windows activation above)
# uv installs packages extremely fast; use `uv pip install ...` in place of pip.
```

#### Option C — `poetry` (lockfiles + packaging)

```bash
poetry init        # interactively create pyproject.toml
poetry add langchain langchain-core   # adds + locks deps
poetry shell       # spawn a shell inside the managed environment
```

### Step 3 — Install the handbook stack

This is the exact set used throughout the handbook. Install it inside your activated environment.

```bash
pip install -U \
  langchain langchain-core langchain-community \
  langgraph \
  langchain-openai langchain-anthropic \
  langchain-chroma chromadb \
  langsmith \
  python-dotenv
```

What each is for (full detail in [LangChain Architecture](./04-langchain-architecture.md)):

| Package(s) | Why it's here |
|---|---|
| `langchain`, `langchain-core` | The framework core: Runnable/LCEL, base abstractions, data types |
| `langchain-community` | The long tail of integrations (loaders, stores, tools) |
| `langgraph` | Stateful, cyclic orchestration (agents, durable workflows) |
| `langchain-anthropic`, `langchain-openai` | Provider packages for Claude and OpenAI models/embeddings |
| `langchain-chroma`, `chromadb` | A local vector store for [RAG](../02-rag/02-vector-stores.md) exercises |
| `langsmith` | Tracing, evaluation, and monitoring |
| `python-dotenv` | Loads secrets from a `.env` file into the environment |

> 💡 You don't need *every* provider. Install only the ones you'll use — but having both `langchain-anthropic` and `langchain-openai` lets you follow examples regardless of which account you have. With `uv`, swap `pip install` for `uv pip install`. With `poetry`, use `poetry add` (drop the `-U`).

Freeze your versions for reproducibility:

```bash
pip freeze > requirements.txt
# Re-create the exact environment elsewhere with:
# pip install -r requirements.txt
```

### Step 4 — API keys via `.env` (never hard-code)

Create a file named **`.env`** in your project root. **This file must never be committed** — keys in git are leaked keys.

```bash
# .env  — secrets live here, NOT in your source code
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...

# LangSmith (optional but recommended — see Step 5)
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=langchain-handbook
```

Add it to `.gitignore` **before** you ever commit:

```bash
# .gitignore
.env
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
```

Load it at the top of your scripts:

```python
from dotenv import load_dotenv
load_dotenv()  # reads .env and sets the variables in the process environment

# Now provider classes pick the keys up automatically — no key in your code:
from langchain_anthropic import ChatAnthropic
model = ChatAnthropic(model="claude-sonnet-4-6")  # reads ANTHROPIC_API_KEY from env
```

```mermaid
flowchart LR
    ENV[".env file<br/>(git-ignored)"] -->|"load_dotenv()"| PROC["process environment<br/>(os.environ)"]
    PROC -->|"auto-read by"| SDK["ChatAnthropic / ChatOpenAI<br/>OpenAIEmbeddings · etc."]
    CODE["your source code<br/>(committed to git)"] -.->|"contains NO keys"| SDK

    classDef safe fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef danger fill:#f8d7da,stroke:#c62828,color:#000
    class ENV,PROC safe
    class CODE safe
```

*Notice the key path: `.env` (git-ignored) → process environment → the provider class reads it automatically. Your committed source code sits on a separate path and **never touches a key**. That separation is the entire point — it makes "I accidentally pushed my key" structurally hard.*

> 🔑 **Where to get keys:** each provider has a console — Anthropic and OpenAI both issue keys from their developer dashboards. Generate a key, paste it into `.env`, and treat it like a password. If a key ever leaks, **rotate it immediately** in the provider console.

### Step 5 — LangSmith tracing (optional, highly recommended)

[LangSmith](https://smith.langchain.com/) gives you a visual trace of every chain/graph run — inputs, outputs, latency, token usage, and errors — which is invaluable while learning and essential in production. It's opt-in via environment variables; with them set, LangChain auto-traces with no code changes.

```bash
# In .env (repeated from Step 4):
LANGSMITH_TRACING=true          # turn tracing on
LANGSMITH_API_KEY=lsv2_...      # from smith.langchain.com → Settings
LANGSMITH_PROJECT=langchain-handbook   # groups your runs (optional)
```

That's it — run any chain and the trace appears in your LangSmith dashboard. We go deep on this in [Observability & Evaluation](../10-observability-and-evaluation/01-langsmith.md). Tracing is entirely optional; everything in the handbook runs without it.

> 🐛 Older code/tutorials use the `LANGCHAIN_*` prefix (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`). Modern setups use the `LANGSMITH_*` prefix shown above. If tracing doesn't appear, check which prefix your installed version expects, and make sure `*_TRACING` is the string `"true"`.

### Step 6 — The smoke test

Save this as `smoke_test.py` and run it. It verifies your environment, keys, a basic chain, and a minimal LangGraph graph — the whole stack, end to end.

```python
"""smoke_test.py — confirm the LangChain/LangGraph environment is ready."""
import sys
from dotenv import load_dotenv

load_dotenv()  # pull keys from .env


def check_python() -> None:
    assert sys.version_info >= (3, 10), f"Need Python 3.10+, have {sys.version}"
    print(f"[ok] Python {sys.version_info.major}.{sys.version_info.minor}")


def check_imports() -> None:
    import langchain_core          # noqa: F401
    import langgraph               # noqa: F401
    from langchain_anthropic import ChatAnthropic  # noqa: F401
    print("[ok] core packages import")


def check_basic_chain() -> None:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    # Use a model that exists in YOUR account; swap for ChatOpenAI("gpt-4o") if needed.
    model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
    chain = ChatPromptTemplate.from_template("Reply with exactly: {word}") | model | StrOutputParser()
    out = chain.invoke({"word": "READY"})
    assert "READY" in out, f"Unexpected model output: {out!r}"
    print(f"[ok] basic chain → {out.strip()!r}")


def check_langgraph() -> None:
    from typing import Annotated, TypedDict
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage

    class State(TypedDict):
        messages: Annotated[list, add_messages]

    model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
    builder = StateGraph(State)
    builder.add_node("chat", lambda s: {"messages": [model.invoke(s["messages"])]})
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    graph = builder.compile()
    result = graph.invoke({"messages": [HumanMessage("Say hi in one word.")]})
    assert result["messages"][-1].content, "Empty graph response"
    print(f"[ok] langgraph graph → {result['messages'][-1].content.strip()!r}")


if __name__ == "__main__":
    check_python()
    check_imports()
    check_basic_chain()      # comment out if you have no API key yet
    check_langgraph()        # comment out if you have no API key yet
    print("\n✅ Environment is ready. On to 01-langchain-core!")
```

```bash
python smoke_test.py
```

Expected output:

```
[ok] Python 3.12
[ok] core packages import
[ok] basic chain → 'READY'
[ok] langgraph graph → 'Hi!'

✅ Environment is ready. On to 01-langchain-core!
```

> 💡 No API key yet? Comment out `check_basic_chain()` and `check_langgraph()` — the import/version checks alone confirm your packages installed correctly. Add the live checks once a key is in `.env`.

### Recommended project structure

A sensible starting layout that scales as you work through the handbook:

```text
my-langchain-project/
├── .venv/                  # virtual environment (git-ignored)
├── .env                    # secrets (git-ignored — NEVER commit)
├── .env.example            # template with KEY=  (committed — safe, no real values)
├── .gitignore
├── requirements.txt        # pinned deps (pip freeze)  — or pyproject.toml
├── README.md
├── src/
│   ├── __init__.py
│   ├── chains/             # LCEL chains (prompts | models | parsers)
│   ├── graphs/             # LangGraph StateGraphs
│   ├── tools/              # @tool definitions
│   ├── prompts/            # prompt templates
│   └── config.py           # central place to read env vars / model names
├── data/                   # local docs for RAG exercises
├── notebooks/              # exploratory .ipynb
└── tests/
    └── test_smoke.py       # turn the smoke test into a real test
```

```mermaid
flowchart TB
    ROOT["project root"]
    ROOT --> SECRETS[".env / .env.example<br/>(secrets + template)"]
    ROOT --> DEPS["requirements.txt / pyproject.toml<br/>(pinned deps)"]
    ROOT --> SRC["src/"]
    SRC --> CH["chains/ — LCEL pipelines"]
    SRC --> GR["graphs/ — LangGraph state machines"]
    SRC --> TL["tools/ — @tool functions"]
    SRC --> CFG["config.py — env & model config"]
    ROOT --> TESTS["tests/ — incl. the smoke test"]

    classDef sec fill:#f8d7da,stroke:#c62828,color:#000
    classDef code fill:#d4f4dd,stroke:#2e7d32,color:#000
    class SECRETS sec
    class SRC,CH,GR,TL,CFG,TESTS code
```

*Notice the **`.env.example`** companion to `.env`: it lists the variable *names* with empty values and **is** committed, so a teammate cloning the repo knows exactly which keys to supply — without ever seeing a real secret. Separating `chains/`, `graphs/`, and `tools/` mirrors the conceptual layers from the architecture lessons and keeps the project navigable as it grows.*

A minimal `config.py` to centralize model choice and keep magic strings out of your code:

```python
# src/config.py — one place to change the model or read env vars
import os
from dotenv import load_dotenv

load_dotenv()

# Pick a model available in YOUR account.
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6")
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0"))

def require(key: str) -> str:
    """Fail loudly if a required secret is missing."""
    val = os.getenv(key)
    if not val:
        raise RuntimeError(f"Missing required env var: {key} (add it to .env)")
    return val
```

## 🌍 Real-World Connection

The habits in this lesson are the same ones production teams enforce. **Isolated environments** become reproducible Docker images and lockfiles, so the code that ran on a laptop runs identically in CI and prod. **Secrets in `.env`** graduate to a secrets manager (AWS Secrets Manager, Vault, platform env vars) — but the principle is unchanged: *the key is referenced from the environment, never written into source.* **LangSmith tracing**, flipped on with two env vars here, is the same observability backbone teams rely on to debug a misbehaving agent in production. And the **smoke test** is the seed of a real CI check that fails the build if the stack can't initialize. Setting things up cleanly now isn't busywork — it's the on-ramp to how this is done for real, covered in depth in [Production](../11-production/01-production-deployments.md).

## ✅ Best Practices
- **Always work inside an activated virtual environment.** One per project; never `pip install` into the global interpreter.
- **Keep secrets in `.env`, git-ignore it, and commit a `.env.example`** so others know what's needed.
- **Pin your dependencies** (`requirements.txt` or a lockfile) for reproducibility.
- **Call `load_dotenv()` once, early** (or read env in a central `config.py`).
- **Turn on LangSmith tracing** while learning — seeing the trace teaches you what your chain actually does.
- **Use a model that exists in your account** and centralize that choice in one place.
- **Run the smoke test after any environment change** (new package, new machine, version bump).

## ❌ Anti-Patterns
- **Hard-coding API keys** in source (or in notebooks you'll share). The #1 way keys leak.
- **Installing globally / skipping the venv.** Leads to cross-project version collisions and "works on my machine" bugs.
- **Committing `.env`** (or a notebook with a key in a cell output). Add `.env` to `.gitignore` *before* the first commit.
- **Floating, unpinned dependencies** in a project you'll revisit — future installs may pull breaking versions.
- **Copy-pasting a model ID from a tutorial** that doesn't exist in your account, then blaming the framework for a 404.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError` after install | Installed into the wrong/global interpreter, or env not activated | Activate the venv; confirm with `which python` / `where python`; reinstall inside it |
| `AuthenticationError` / 401 | Missing/invalid key; `load_dotenv()` not called; wrong env var name | Verify `.env` has the right key name; call `load_dotenv()` first; check the key in the provider console |
| `NotFoundError` / 404 on the model | Model ID not available in your account | Use a model your account has; swap `ChatAnthropic`/`ChatOpenAI` accordingly |
| `Activate.ps1 cannot be loaded` (Windows) | PowerShell execution policy blocks scripts | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then re-activate |
| Tracing doesn't show in LangSmith | `LANGSMITH_TRACING` not `"true"`; wrong key; old `LANGCHAIN_*` prefix expected | Set `LANGSMITH_TRACING=true`; verify key/project; match the prefix your version uses |
| `pip` resolves conflicting versions | Mismatched `langchain` / `langchain-core` / provider versions | Upgrade them together; pin compatible versions; read release notes |
| `RateLimitError` / 429 during the smoke test | Hitting provider rate limits | Wait and retry; the SDKs back off automatically; reduce request volume |
| `python` runs Python 2 | System default is old | Use `python3` / the `py` launcher; install/select 3.10+ |

## 🛠️ Exercise / Mini-Challenge

1. **Build the environment.** Create a project folder, make a `.venv`, activate it, install the handbook stack, and run `pip freeze > requirements.txt`. Confirm `which python` (or `where python`) points inside `.venv`.
2. **Secure your keys.** Create `.env` with your provider key, create a matching `.env.example` with empty values, and add `.env` + `.venv/` to `.gitignore`. Then prove it: run `git status` and confirm `.env` is **not** listed as a change to commit.
3. **Pass the smoke test.** Run `smoke_test.py`. If any check fails, use the troubleshooting table to fix it. Then deliberately break it — comment out `load_dotenv()` — and observe the `AuthenticationError`; explain why it happened, then restore it.

> **Solution sketch for #3:** Without `load_dotenv()`, the key never reaches `os.environ`, so the provider class can't find it and the API rejects the unauthenticated request (401). Restoring the call puts the key back in the environment and the checks pass.

## 🎯 Key Takeaways
- Use **Python 3.10+** and **always work inside an isolated environment** (`venv`, `uv`, or `poetry`) — one per project.
- Install the handbook stack: `langchain`, `langchain-core`, `langchain-community`, `langgraph`, the **provider packages** you need, `langchain-chroma`/`chromadb`, `langsmith`, and `python-dotenv`.
- **Keep secrets in a git-ignored `.env`**, load them with `python-dotenv`, and commit a `.env.example` template — keys never live in source.
- **LangSmith tracing** is two env vars away and worth turning on from day one.
- **Run the smoke test** to verify Python, imports, a basic chain, and a minimal graph before moving on.
- A clean **project structure** (separating chains/graphs/tools, centralizing config, pinning deps) scales straight into production practices.

## 🔗 Related Topics
- [LangChain Architecture](./04-langchain-architecture.md) — what each installed package contains.
- [LangGraph Architecture](./05-langgraph-architecture.md) — the graph the smoke test builds.
- [LLM Application Fundamentals](./01-llm-application-fundamentals.md) — concepts behind the chain you just ran.
- ➡️ **Next:** [01 · LangChain Core](../01-langchain-core/) — now that your environment works, start building.
- [LangSmith](../10-observability-and-evaluation/01-langsmith.md) — tracing in depth.
- [Production Deployments](../11-production/01-production-deployments.md) and [Security Best Practices](../11-production/05-security-best-practices.md) — where these habits lead.
- [Error Reference](../troubleshooting/error-reference.md) and [Common Pitfalls](../troubleshooting/common-pitfalls.md) — when things break.

## 📚 Interview Notes / Further Reading

**Likely interview questions:**
- *"How do you manage secrets in an LLM app?"* → Store them in environment variables / a git-ignored `.env` (locally) or a secrets manager (prod), load via `python-dotenv` or the platform, and never hard-code or commit them; rotate on leak.
- *"Why use a virtual environment?"* → To isolate per-project dependencies and versions, avoiding global collisions and ensuring reproducible installs.
- *"What's the minimal install for a LangChain + LangGraph app?"* → `langchain`/`langchain-core`, the relevant provider package (e.g. `langchain-anthropic`), `langgraph`, and `python-dotenv` for secrets; add `langsmith` for tracing and a vector-store package for RAG.
- *"How do you enable tracing?"* → Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` (modern prefix) — LangChain auto-traces with no code changes.
- *"How do you make an environment reproducible?"* → Pin dependencies (`requirements.txt` via `pip freeze`, or a `poetry`/`uv` lockfile) and reinstall from that file.

**Further reading:** the [LangChain installation guide](https://python.langchain.com/docs/how_to/installation/), the [LangSmith setup docs](https://docs.smith.langchain.com/), and the [`python-dotenv` docs](https://pypi.org/project/python-dotenv/).
