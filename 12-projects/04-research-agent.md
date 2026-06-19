# Project 04 · Deep Research Agent

> **Level:** 🔴 Advanced
> **Section:** 12-projects · **Prerequisites:** [Project 03](./03-ai-assistant.md), [Multi-agent fundamentals](../08-multi-agent-systems/01-multi-agent-fundamentals.md), [Supervisor patterns](../08-multi-agent-systems/02-supervisor-patterns.md), [Research agents](../08-multi-agent-systems/06-research-agents.md), [Planning loops](../07-langgraph-advanced/08-planning-loops.md)
> **You'll be able to:** build a deep-research system where a **supervisor plans sub-questions**, **parallel researcher workers** gather evidence, results are **synthesized into a cited report**, and a **reflection loop** checks for gaps and dispatches follow-ups.

---

## 🎯 What You'll Build

Ask a hard, open-ended question ("Compare the leading approaches to long-context LLMs and their trade-offs") and get back a **structured, cited report** — produced the way a human research team works:

1. **Plan** — a supervisor decomposes the question into focused sub-questions.
2. **Fan out** — each sub-question is handed to an independent **researcher worker** that searches the web, reads sources, and writes findings *with citations*. These run **in parallel**.
3. **Synthesize** — a writer merges all findings into a coherent, cited report.
4. **Reflect** — a critic checks the report for gaps/unanswered angles. If found (and budget remains), it spawns **follow-up** sub-questions and loops.

This is the **supervisor / orchestrator-worker** multi-agent pattern with **map-reduce parallelism** and a **reflection loop** — the architecture behind real "deep research" products.

### Learning goals

1. Implement the **supervisor (orchestrator-worker)** pattern in LangGraph.
2. Run workers **in parallel** with the `Send` API (map-reduce fan-out/fan-in).
3. Use **structured output** for planning and reflection.
4. **Synthesize** multi-source findings into a single cited document.
5. Add a **bounded reflection/gap-check loop** that improves the report iteratively.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    Q["Research question"] --> PLAN["Supervisor · plan<br/>(decompose into sub-questions)"]
    PLAN -->|Send per sub-question| R1["Researcher 1"]
    PLAN -->|Send| R2["Researcher 2"]
    PLAN -->|Send| R3["Researcher N"]
    R1 --> AGG["Findings aggregated<br/>(reducer)"]
    R2 --> AGG
    R3 --> AGG
    AGG --> SYN["Writer · synthesize<br/>(cited report)"]
    SYN --> REF{{"Critic · reflect<br/>gaps?"}}
    REF -->|gaps & budget left| PLAN2["plan follow-ups"]
    PLAN2 -->|Send| R1
    REF -->|complete or budget spent| OUT["Final cited report"]

    classDef sup fill:#ede7f6,stroke:#5e35b1,color:#000
    classDef work fill:#e8f5e9,stroke:#2e7d32,color:#000
    classDef dec fill:#fff3cd,stroke:#f57f17,color:#000
    class PLAN,PLAN2,SYN sup
    class R1,R2,R3 work
    class REF dec
```
*Notice: workers fan out in parallel and fan back in via a reducer. The reflection loop can re-enter planning, bounded by a research budget.*

### Worker internals (each researcher)

```mermaid
sequenceDiagram
    participant S as Supervisor
    participant W as Researcher
    participant SE as Web Search
    participant RD as Read/Fetch
    participant L as LLM
    S->>W: Send(sub_question)
    W->>SE: search(sub_question)
    SE-->>W: result URLs + snippets
    W->>RD: fetch top sources
    RD-->>W: page content
    W->>L: "Write findings w/ citations from these sources"
    L-->>W: Finding{summary, citations[]}
    W-->>S: append to findings (reducer)
```
*Notice: each worker is a mini-agent — search, read, then write grounded findings.*

---

## 📁 Project Structure

```
research-agent/
├── .env
├── config.py
├── research/
│   ├── __init__.py
│   ├── state.py          # ResearchState + Finding model + reducers
│   ├── tools.py          # web search + page reader
│   ├── supervisor.py     # plan + reflect (structured output)
│   ├── worker.py         # researcher worker subgraph
│   ├── writer.py         # synthesis into a cited report
│   └── graph.py          # top-level StateGraph w/ Send fan-out
├── run.py                # CLI: ask a question, get a report
└── eval/
    └── run_eval.py
```

---

## ⚙️ Setup

```bash
pip install -U \
  langchain langchain-core \
  langgraph \
  langchain-anthropic \
  langchain-tavily \
  pydantic python-dotenv langsmith
```

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
TAVILY_API_KEY=tvly-...
LANGSMITH_API_KEY=ls-...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=research-agent
```

### `config.py`

```python
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    planner_model: str = "claude-sonnet-4-6"     # planning/reflection
    worker_model: str = "claude-sonnet-4-6"      # research workers
    writer_model: str = "claude-sonnet-4-6"      # synthesis
    max_subquestions: int = 5
    max_research_rounds: int = 2     # reflection loop bound (incl. first round)
    sources_per_worker: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

---

## 🧠 Step 1 — State & the Finding Model

The crucial detail for parallelism: the `findings` field uses a reducer that **concatenates** lists. When N workers each return one finding, LangGraph merges them instead of clobbering.

### `research/state.py`

```python
"""Shared research state. `findings` uses an additive reducer so parallel
workers' results merge instead of overwriting."""
import operator
from typing import Annotated, TypedDict
from pydantic import BaseModel, Field


class Finding(BaseModel):
    sub_question: str
    summary: str = Field(description="What we learned, grounded in sources.")
    citations: list[str] = Field(default_factory=list, description="Source URLs.")


class ResearchState(TypedDict, total=False):
    question: str                                  # the top-level question
    sub_questions: list[str]                       # current round's sub-questions
    findings: Annotated[list[Finding], operator.add]   # additive across workers
    report: str
    round: int                                     # which research round we're on
    gaps: list[str]                                # gaps the critic found


# Per-worker input passed via Send().
class WorkerInput(TypedDict):
    sub_question: str
```

> 🔗 Reducers and `operator.add` for fan-in: [`../06-langgraph-fundamentals/05-state-management-and-reducers.md`](../06-langgraph-fundamentals/05-state-management-and-reducers.md).

---

## 🔧 Step 2 — Tools (search + read)

### `research/tools.py`

```python
"""Web search + a lightweight page reader."""
from langchain_tavily import TavilySearch
from config import get_settings

_search = TavilySearch(max_results=get_settings().sources_per_worker,
                       include_raw_content=True)


def web_search(query: str) -> list[dict]:
    """Return [{title, url, content}]. include_raw_content gives readable text."""
    res = _search.invoke({"query": query})
    results = res.get("results", res) if isinstance(res, dict) else res
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": (r.get("raw_content") or r.get("content") or "")[:6000],
        }
        for r in results
    ]
```

> 🔗 Tools and toolkits: [`../03-tools-and-agents/02-tools.md`](../03-tools-and-agents/02-tools.md).

---

## 🧭 Step 3 — Supervisor (plan + reflect)

The supervisor never does research itself. It **plans** (decompose) and later **reflects** (find gaps and decide whether to continue). Both use structured output.

### `research/supervisor.py`

```python
"""Supervisor: decomposition (plan) and gap analysis (reflect)."""
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from config import get_settings
from research.state import Finding

_llm = ChatAnthropic(model=get_settings().planner_model, temperature=0)


# --- Plan ----------------------------------------------------------------
class Plan(BaseModel):
    sub_questions: list[str] = Field(
        description="3-5 focused, non-overlapping sub-questions that together "
                    "answer the main question."
    )

_plan_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a research lead. Break the user's question into focused, "
               "independent sub-questions a team can research in parallel. "
               f"At most {get_settings().max_subquestions}."),
    ("human", "Question: {question}"),
])
planner = _plan_prompt | _llm.with_structured_output(Plan)


# --- Reflect -------------------------------------------------------------
class Reflection(BaseModel):
    complete: bool = Field(description="True if the report adequately answers the question.")
    gaps: list[str] = Field(default_factory=list,
                            description="New sub-questions to fill remaining gaps.")

_reflect_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a critical reviewer. Given the question and the draft report, "
               "decide whether it's complete. If not, list specific follow-up "
               "sub-questions that would close the gaps."),
    ("human", "Question: {question}\n\nDraft report:\n{report}"),
])
reflector = _reflect_prompt | _llm.with_structured_output(Reflection)


def format_findings(findings: list[Finding]) -> str:
    return "\n\n".join(
        f"### {f.sub_question}\n{f.summary}\nSources: {', '.join(f.citations)}"
        for f in findings
    )
```

> 🔗 Planning and reflection patterns: [`../05-reasoning-patterns/02-planning.md`](../05-reasoning-patterns/02-planning.md), [`../05-reasoning-patterns/03-reflection.md`](../05-reasoning-patterns/03-reflection.md), [`../07-langgraph-advanced/07-reflection-loops.md`](../07-langgraph-advanced/07-reflection-loops.md).

---

## 👷 Step 4 — Researcher Worker

Each worker takes one sub-question, searches, reads, and produces a grounded `Finding`. It returns into the shared `findings` list (additive reducer merges all workers).

### `research/worker.py`

```python
"""A single researcher worker: search -> read -> write grounded findings."""
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from config import get_settings
from research.state import Finding, WorkerInput
from research.tools import web_search

_llm = ChatAnthropic(model=get_settings().worker_model, temperature=0)

_prompt = ChatPromptTemplate.from_messages([
    ("system", "Research the sub-question using ONLY the provided sources. "
               "Write a tight, factual summary. Cite source URLs you used. "
               "If sources don't cover it, say so."),
    ("human", "Sub-question: {sub_question}\n\nSources:\n{sources}"),
])
_writer = _prompt | _llm.with_structured_output(Finding)


def research_worker(state: WorkerInput) -> dict:
    """Runs once per sub-question (dispatched via Send). Returns one Finding,
    appended to the shared `findings` list by the reducer."""
    sub_q = state["sub_question"]
    sources = web_search(sub_q)
    rendered = "\n\n".join(
        f"[{s['url']}] {s['title']}\n{s['content']}" for s in sources
    )
    finding: Finding = _writer.invoke({"sub_question": sub_q, "sources": rendered})
    # Ensure the sub_question is recorded even if the model omits it.
    finding.sub_question = sub_q
    return {"findings": [finding]}
```

---

## ✍️ Step 5 — Writer (synthesis)

### `research/writer.py`

```python
"""Synthesize all findings into a single cited report."""
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import get_settings
from research.supervisor import format_findings
from research.state import ResearchState

_llm = ChatAnthropic(model=get_settings().writer_model, temperature=0.2)

_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a technical writer. Synthesize the research findings into a "
               "well-structured report that answers the question. Preserve inline "
               "citations as [url]. Use headings. Do not invent facts beyond findings."),
    ("human", "Question: {question}\n\nFindings:\n{findings}"),
])
_chain = _prompt | _llm | StrOutputParser()


def synthesize(state: ResearchState) -> dict:
    report = _chain.invoke({
        "question": state["question"],
        "findings": format_findings(state["findings"]),
    })
    return {"report": report}
```

---

## 🕸️ Step 6 — Top-Level Graph (Send fan-out + reflection loop)

The `Send` API is how we dispatch one worker invocation per sub-question, in parallel. A conditional edge after reflection decides whether to loop back into planning.

### `research/graph.py`

```python
"""Top-level orchestration: plan -> (fan-out workers) -> synthesize -> reflect -> loop?"""
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from config import get_settings
from research.state import ResearchState
from research.supervisor import planner, reflector
from research.worker import research_worker
from research.writer import synthesize


def plan_node(state: ResearchState) -> dict:
    """First round: decompose the main question."""
    plan = planner.invoke({"question": state["question"]})
    return {"sub_questions": plan.sub_questions, "round": state.get("round", 0) + 1}


def dispatch_workers(state: ResearchState):
    """Conditional edge that returns a list of Send() — one parallel worker
    per sub-question. This is the map step of map-reduce."""
    return [Send("researcher", {"sub_question": sq}) for sq in state["sub_questions"]]


def reflect_node(state: ResearchState) -> dict:
    """Critic decides completeness; emits gaps as next-round sub-questions."""
    r = reflector.invoke({"question": state["question"], "report": state["report"]})
    return {"gaps": [] if r.complete else r.gaps}


def reflect_decision(state: ResearchState) -> str:
    """Loop into another research round only if there are gaps AND budget remains."""
    s = get_settings()
    if state.get("gaps") and state.get("round", 1) < s.max_research_rounds:
        return "replan"
    return END


def replan_node(state: ResearchState) -> dict:
    """Turn the critic's gaps into the next round's sub-questions."""
    return {"sub_questions": state["gaps"], "round": state.get("round", 1) + 1}


def build_research_graph():
    g = StateGraph(ResearchState)
    g.add_node("plan", plan_node)
    g.add_node("researcher", research_worker)
    g.add_node("synthesize", synthesize)
    g.add_node("reflect", reflect_node)
    g.add_node("replan", replan_node)

    g.add_edge(START, "plan")
    # Fan out: 'plan' -> many 'researcher' invocations in parallel.
    g.add_conditional_edges("plan", dispatch_workers, ["researcher"])
    # Fan in: all researchers complete -> synthesize (reducer has merged findings).
    g.add_edge("researcher", "synthesize")
    g.add_edge("synthesize", "reflect")
    g.add_conditional_edges("reflect", reflect_decision, {"replan": "replan", END: END})
    # Loop: replan fans out a new round of workers.
    g.add_conditional_edges("replan", dispatch_workers, ["researcher"])

    return g.compile()
```

> 🔗 The `Send` API and map-reduce parallelism: [`../07-langgraph-advanced/04-workflow-orchestration.md`](../07-langgraph-advanced/04-workflow-orchestration.md), [`../08-multi-agent-systems/02-supervisor-patterns.md`](../08-multi-agent-systems/02-supervisor-patterns.md).

---

## ▶️ Step 7 — Run It

### `run.py`

```python
"""CLI: python run.py 'your research question'"""
import sys
from dotenv import load_dotenv
from research.graph import build_research_graph

load_dotenv()


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else \
        "Compare leading approaches to long-context LLMs and their trade-offs."
    graph = build_research_graph()

    print(f"🔬 Researching: {question}\n")
    for step in graph.stream({"question": question}, stream_mode="updates",
                             config={"recursion_limit": 50}):
        for node, update in step.items():
            if node == "plan" or node == "replan":
                print(f"📋 {node}: {len(update.get('sub_questions', []))} sub-questions")
            elif node == "researcher":
                print(f"   ✔ worker finished a sub-question")
            elif node == "synthesize":
                print("📝 synthesized report")
            elif node == "reflect":
                print(f"🔍 reflect: gaps={update.get('gaps')}")

    final = graph.invoke({"question": question}, config={"recursion_limit": 50})
    print("\n" + "=" * 60 + "\nFINAL REPORT\n" + "=" * 60)
    print(final["report"])


if __name__ == "__main__":
    main()
```

```bash
python run.py "What are the trade-offs between RAG and long-context for enterprise QA?"
```

### Sample run

```text
🔬 Researching: What are the trade-offs between RAG and long-context...

📋 plan: 4 sub-questions
   ✔ worker finished a sub-question
   ✔ worker finished a sub-question
   ✔ worker finished a sub-question
   ✔ worker finished a sub-question
📝 synthesized report
🔍 reflect: gaps=['How do costs compare at 1M-token scale?']
📋 replan: 1 sub-questions
   ✔ worker finished a sub-question
📝 synthesized report
🔍 reflect: gaps=[]

============================================================
FINAL REPORT
============================================================
# RAG vs. Long-Context for Enterprise QA

## Summary
... [https://...]

## Accuracy & Grounding
RAG retrieves targeted evidence, which improves citation accuracy [https://...].
Long-context models avoid retrieval errors but ... [https://...].

## Cost & Latency
... [https://...]
```
*Notice: four workers ran in parallel, the critic found one gap, a second round filled it, then the loop exited.*

---

## ✅ How To Evaluate It

| Dimension | Metric | Method |
|-----------|--------|--------|
| Plan quality | Coverage / non-overlap of sub-questions | LLM-as-judge on the plan vs. question |
| Citation grounding | Every claim has a real source | Parse `[url]`; verify each appears in findings |
| Faithfulness | Report claims supported by findings | LLM-as-judge (report vs. concatenated findings) |
| Completeness | Does it answer the question? | Rubric grader; compare to a reference outline |
| Efficiency | Rounds, worker count, tokens, latency | Read from trace metadata |

### `eval/run_eval.py`

```python
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from research.graph import build_research_graph

load_dotenv()
graph = build_research_graph()
judge = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


class Score(BaseModel):
    completeness: int = Field(ge=1, le=5)
    grounding: int = Field(ge=1, le=5)
    reasoning: str


rubric = ChatPromptTemplate.from_messages([
    ("system", "Grade the research report 1-5 on completeness (answers the question) "
               "and grounding (claims are cited)."),
    ("human", "Question: {q}\n\nReport:\n{r}"),
]) | judge.with_structured_output(Score)


def evaluate_question(q: str) -> Score:
    out = graph.invoke({"question": q}, config={"recursion_limit": 50})
    return rubric.invoke({"q": q, "r": out["report"]})


if __name__ == "__main__":
    s = evaluate_question("Trade-offs between RAG and long-context for enterprise QA?")
    print(s)
```

> 🔗 Evaluating agentic/multi-agent systems: [`../10-observability-and-evaluation/04-evaluation-frameworks.md`](../10-observability-and-evaluation/04-evaluation-frameworks.md). Inspect the parallel worker spans in LangSmith.

---

## 🏭 Productionization Notes

```mermaid
flowchart LR
    subgraph Prod["Production concerns"]
        BUD["Budget guard<br/>(rounds · workers · $)"]
        CKP[("Checkpointer<br/>resumable runs")]
        RL["Rate limiting<br/>(search API)"]
        DEDUP["Source dedup<br/>+ caching"]
    end
    classDef n fill:#eef,stroke:#558,color:#000
    class BUD,CKP,RL,DEDUP n
```

- **Bound the budget.** Cap rounds (`max_research_rounds`), workers per round, and total token spend. Always set `recursion_limit`. Deep research is the easiest way to burn money — measure cost per report.
- **Parallelism limits.** Many workers = many simultaneous search/LLM calls. Throttle with a concurrency cap and back off on 429s.
- **Make it resumable.** Compile with `PostgresSaver` so an hour-long research run can survive a crash and resume ([`../07-langgraph-advanced/10-durable-execution.md`](../07-langgraph-advanced/10-durable-execution.md), bridges to [Project 09](./09-long-running-agent-workflow.md)).
- **Source hygiene.** Dedupe URLs across workers, cache fetched pages, and treat web content as untrusted input (prompt-injection defense — [`../10-observability-and-evaluation/05-guardrails.md`](../10-observability-and-evaluation/05-guardrails.md)).
- **HITL checkpoint.** Optionally interrupt after planning so a human can approve/edit the sub-questions before workers spend money (reuse [Project 03's](./03-ai-assistant.md) approval pattern).
- **Citation integrity.** Post-process the report to verify every `[url]` traces to a real source; drop or flag the rest.

---

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Only one finding in the report | `findings` not using an additive reducer | Annotate with `operator.add` (Step 1) |
| Workers don't run in parallel | Returning node names instead of `Send` | Use `Send("researcher", {...})` per sub-question |
| `GraphRecursionError` | Reflection loop never exits | Bound `max_research_rounds`; ensure `replan` updates round |
| Report invents facts | Synthesis prompt too loose | "Do not invent facts beyond findings"; lower temperature |
| Citations don't resolve | Workers hallucinate URLs | Force citations to come only from provided sources; verify post-hoc |
| Runaway cost | Too many rounds/workers | Cap workers per round and total rounds; log token usage |

---

## 🛠️ Extensions & Exercises

1. **Worker as a full ReAct sub-agent.** Replace the single search→write worker with `create_react_agent` that can search multiple times and follow links.
2. **Source ranking.** Have workers score source credibility and prefer primary sources.
3. **Streaming report.** Stream the synthesis tokens to the client as the report is written.
4. **Human plan approval.** Interrupt after `plan` to let a user edit sub-questions before research starts.
5. **Citation footnotes.** Convert inline `[url]` to numbered footnotes with a deduped reference list at the end.
6. **Cross-link to coding.** Swap the domain: a "codebase research" agent whose workers read files instead of the web (bridges to [Project 05](./05-coding-agent.md)).

---

## 🎯 Key Takeaways

- The **supervisor (orchestrator-worker)** pattern separates *planning* from *doing*: the supervisor plans and reflects; workers research.
- **`Send` + an additive reducer** is the LangGraph idiom for **map-reduce parallelism** — fan out workers, fan in findings.
- A **bounded reflection loop** turns a one-shot answer into an iteratively improved report — but always cap rounds and cost.
- **Citations are a design requirement**, not an afterthought: workers cite, the writer preserves, and you verify.
- Deep research is **expensive and long-running** — budget guards, concurrency limits, and resumability are not optional in production.

---

## 🔗 Related Topics

- [`../08-multi-agent-systems/06-research-agents.md`](../08-multi-agent-systems/06-research-agents.md) — the concept lesson behind this build
- [`../08-multi-agent-systems/02-supervisor-patterns.md`](../08-multi-agent-systems/02-supervisor-patterns.md) · [`../08-multi-agent-systems/05-multi-agent-coordination.md`](../08-multi-agent-systems/05-multi-agent-coordination.md)
- [`../07-langgraph-advanced/04-workflow-orchestration.md`](../07-langgraph-advanced/04-workflow-orchestration.md) · [`../07-langgraph-advanced/07-reflection-loops.md`](../07-langgraph-advanced/07-reflection-loops.md) · [`../07-langgraph-advanced/08-planning-loops.md`](../07-langgraph-advanced/08-planning-loops.md)
- **Previous:** [`./03-ai-assistant.md`](./03-ai-assistant.md) · **Next:** [`./05-coding-agent.md`](./05-coding-agent.md)
