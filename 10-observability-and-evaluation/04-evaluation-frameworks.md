# Evaluation Frameworks

> **Level:** 🔴 Advanced
> **Section:** 10-observability-and-evaluation · **Prerequisites:** [01-langsmith](./01-langsmith.md), [03-tracing](./03-tracing.md), [02-rag/06-rag-fundamentals](../02-rag/06-rag-fundamentals.md)
> **You'll be able to:** measure LLM quality systematically — build datasets, pick the right evaluator, run the LangSmith `evaluate()` API with code and LLM-as-judge evaluators, evaluate RAG and agents specifically, and wire eval into CI to catch regressions.

## 📌 What You'll Learn
- Why evaluating LLMs is genuinely hard, and **offline vs online** eval.
- **Datasets & ground truth** — and how to cope when you don't have labels.
- The evaluator taxonomy: **exact · embedding · criteria · LLM-as-judge · pairwise**.
- The LangSmith **`evaluate()`** API with both **code** and **LLM** evaluators.
- **RAG-specific** metrics (the faithfulness/relevance triad) and **agent trajectory** eval.
- **Regression testing in CI** so quality can't silently degrade.

## 🧠 Intuition First (Why This Exists)

In normal software, a test is `assert add(2, 2) == 4`. There's one right answer and it never changes. LLMs break both assumptions: there are **many acceptable answers** ("5–7 business days" ≈ "about a week"), outputs are **non-deterministic**, and "correct" often means *helpful, grounded, on-tone, and safe* — not string-equal to a gold label. So `==` is useless, and "it looked good when I tried it" is not a metric you can defend, regression-test, or improve against.

**LLM evaluation** is the discipline of turning that fuzzy "is it good?" into **repeatable, comparable scores** over a **fixed dataset**, so you can prove that prompt v2 beats prompt v1, that the new model is worth the cost, and that today's deploy didn't quietly get worse. Without it you're flying blind: every change is a vibe, every regression is discovered by an angry user.

> Analogy: unit tests pin down *deterministic* behavior. LLM evals are more like **graded essays** — you need a rubric and a grader (sometimes a human, sometimes another LLM) to score work that has no single right answer.

## 🏗️ Mental Model — The Eval Pipeline

```mermaid
flowchart LR
    DS["Dataset<br/>{inputs, reference?}"] --> Tgt["Target system<br/>(your chain/agent)"]
    Tgt --> Out["Predictions"]
    Out --> Ev["Evaluators<br/>(code + LLM-judge)"]
    Ref["Reference outputs"] -.-> Ev
    Ev --> Scores["Scores / feedback"]
    Scores --> Exp["Experiment<br/>(comparable run)"]
    Exp --> Cmp["Compare vs baseline"]

    classDef data fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef proc fill:#fff3cd,stroke:#f57f17,color:#000
    classDef out fill:#e3f2fd,stroke:#1565c0,color:#000
    class DS,Ref data
    class Tgt,Ev proc
    class Out,Scores,Exp,Cmp out
```
*Notice the shape: **run the system over a dataset → score each output with evaluators → roll up into one comparable experiment.** Change one thing (prompt, model, retriever), re-run, compare.*

**Offline vs online:**
- **Offline eval** — run your system over a *fixed dataset* before shipping. Reproducible, used in CI and for model/prompt comparison. (This file's main focus.)
- **Online eval** — score *live production traffic* (sampled) with automated evaluators, feeding the quality metric from [02-observability](./02-observability.md). Catches drift and real-world failures offline tests miss.

```mermaid
flowchart TD
    subgraph Offline["Offline (pre-ship)"]
      D["Fixed dataset"] --> Run["evaluate()"] --> Gate["CI gate / compare"]
    end
    subgraph Online["Online (in prod)"]
      Live["Sampled live traffic"] --> Auto["Async evaluators"] --> Mon["Quality dashboard + alerts"]
    end
    Mon -.->|new failure cases| D

    classDef off fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef on fill:#fff3cd,stroke:#f57f17,color:#000
    class D,Run,Gate off
    class Live,Auto,Mon on
```
*Notice the feedback arrow: online failures become offline test cases. Eval is a flywheel, not a one-off.*

## ⚙️ How It Works

### Datasets & ground truth

A dataset is a list of examples: `{inputs, outputs?}` where `outputs` is the **reference/ground-truth** answer (optional). Sources, best→worst signal:
1. **Curated from production traces** (real inputs; see [01-langsmith](./01-langsmith.md)).
2. **Expert-labeled** via annotation queues.
3. **Synthetic** (LLM-generated QA pairs) — fast to bootstrap, but verify a sample by hand.

**What if you have no ground truth?** Use **reference-free** evaluators — criteria checks ("is it concise?"), LLM-as-judge on a rubric, or RAG faithfulness (grounding doesn't need a gold answer, just the retrieved context). Many of the most useful production evals are reference-free.

### The evaluator taxonomy

```mermaid
flowchart TD
    E["Evaluators"] --> H["Heuristic / code<br/>(deterministic, free, fast)"]
    E --> M["Model-based"]
    H --> Exact["Exact match / regex"]
    H --> Emb["Embedding similarity<br/>(cosine)"]
    H --> Struct["Schema / JSON valid"]
    M --> Crit["Criteria<br/>(rubric checks)"]
    M --> Judge["LLM-as-judge<br/>(score vs reference/rubric)"]
    M --> Pair["Pairwise<br/>(A vs B preference)"]

    classDef code fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef model fill:#f8d7da,stroke:#c62828,color:#000
    class H,Exact,Emb,Struct code
    class M,Crit,Judge,Pair model
```
*Notice the trade: **code evaluators** are free/fast/deterministic but rigid; **model evaluators** handle nuance but cost money, add latency, and have their own variance. Use code where you can, models where you must.*

| Evaluator | Use when | Watch out for |
|---|---|---|
| **Exact / regex** | Classification, extraction, fixed format | Brittle to paraphrase |
| **Embedding similarity** | "Semantically close to reference" | High similarity ≠ correct |
| **Schema/JSON** | Structured output | Valid JSON can still be wrong content |
| **Criteria** | Reference-free quality (concise, helpful) | Rubric must be specific |
| **LLM-as-judge** | Open-ended correctness/quality | Bias, variance, cost — needs calibration |
| **Pairwise** | "Is v2 better than v1?" | Position bias; randomize order |

### The `evaluate()` API — code evaluator first

The target is a function `inputs -> outputs`. An evaluator receives `(run, example)` (or kwargs like `outputs`, `reference_outputs`) and returns a score.

```python
from langsmith import Client, evaluate
from langchain_openai import ChatOpenAI

client = Client()
model = ChatOpenAI(model="gpt-4o", temperature=0)

# The system under test. `inputs` matches the dataset's example inputs.
def target(inputs: dict) -> dict:
    answer = model.invoke(f"Answer concisely: {inputs['question']}").content
    return {"answer": answer}

# A CODE evaluator: deterministic, free, fast.
def is_concise(outputs: dict, **kwargs) -> dict:
    n = len(outputs["answer"].split())
    return {"key": "concise", "score": 1.0 if n <= 40 else 0.0}

def mentions_reference(outputs: dict, reference_outputs: dict, **kwargs) -> dict:
    # crude containment check against ground truth
    hit = reference_outputs["answer"].lower() in outputs["answer"].lower()
    return {"key": "contains_reference", "score": float(hit)}

results = evaluate(
    target,
    data="refund-qa",                       # dataset name from 01-langsmith
    evaluators=[is_concise, mentions_reference],
    experiment_prefix="gpt-4o-baseline",     # names the experiment for comparison
    max_concurrency=4,
)
# Results appear in LangSmith as an experiment with per-example + aggregate scores.
```

### LLM-as-judge evaluator

When correctness is fuzzy, grade with an LLM against a **rubric**. Use `temperature=0` and **structured output** so the score is parseable.

```python
from pydantic import BaseModel, Field

class Grade(BaseModel):
    score: int = Field(description="1-5: how correct & grounded is the answer?")
    reasoning: str = Field(description="one sentence justification")

judge = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(Grade)

def llm_correctness(inputs: dict, outputs: dict, reference_outputs: dict, **kwargs) -> dict:
    prompt = (
        "You are a strict grader. Score 1-5 how well the ANSWER matches the "
        "REFERENCE and answers the QUESTION.\n\n"
        f"QUESTION: {inputs['question']}\n"
        f"REFERENCE: {reference_outputs['answer']}\n"
        f"ANSWER: {outputs['answer']}"
    )
    g: Grade = judge.invoke(prompt)
    return {"key": "llm_correctness", "score": g.score / 5.0, "comment": g.reasoning}

results = evaluate(target, data="refund-qa",
                   evaluators=[llm_correctness], experiment_prefix="gpt-4o-judge")
```

```mermaid
sequenceDiagram
    participant Ev as evaluate()
    participant T as Target system
    participant J as Judge LLM
    loop each example
        Ev->>T: inputs
        T-->>Ev: prediction
        Ev->>J: question + reference + prediction + rubric
        J-->>Ev: {score, reasoning}
    end
    Ev->>Ev: aggregate -> experiment
    Note over Ev,J: judge runs at temp=0 with<br/>structured output for stable scores
```
*Notice the judge is itself an LLM call per example — calibrate it against human labels before trusting it, and keep it deterministic.*

> 🔑 **Calibrate your judge.** Have a human label ~30 examples, then check the judge agrees. An uncalibrated LLM judge can be confidently wrong and is biased toward verbose, confident, first-listed answers.

### RAG-specific metrics — the eval triad

RAG has *two* things to evaluate: the **retriever** and the **generator**. The classic **RAG triad** (RAGAS-style) covers both, and most of it is **reference-free**:

```mermaid
flowchart TD
    Q["Question"] --> R["Retrieved context"]
    R --> A["Generated answer"]
    Q -. "Context Relevance<br/>(is context on-topic?)" .- R
    R -. "Faithfulness / Groundedness<br/>(is answer supported by context?)" .- A
    Q -. "Answer Relevance<br/>(does answer address question?)" .- A

    classDef n fill:#d4f4dd,stroke:#2e7d32,color:#000
    class Q,R,A n
```
*Notice each edge is a metric. **Faithfulness** (answer ⊆ context) catches hallucination; **context relevance** grades the retriever; **answer relevance** grades helpfulness. Low faithfulness + good context = generation bug; bad context = retriever bug.*

- **Faithfulness / groundedness** — every claim in the answer is supported by the retrieved context. The single most important RAG-quality metric; it directly measures hallucination.
- **Context relevance / precision** — did the retriever pull context that's actually relevant? Poor here → fix chunking/retriever (see [02-rag/07-advanced-rag](../02-rag/07-advanced-rag.md)).
- **Answer relevance** — does the answer address what was asked (not just say something true)?

Each is typically an **LLM-as-judge** evaluator with a targeted rubric (e.g., "List each claim; mark supported/unsupported by context; faithfulness = supported/total").

### Agent trajectory evaluation

For agents, the *final answer* being right isn't enough — you also care **how** it got there: did it call the right tools, in a sane order, without redundant loops? **Trajectory eval** scores the sequence of steps, read straight from the trace ([03-tracing](./03-tracing.md)).

```python
def trajectory_match(run, example) -> dict:
    """Compare the ordered list of tool calls to an expected trajectory."""
    expected = example.outputs["expected_tools"]          # e.g. ["search", "calculator"]
    actual = [c["name"] for c in run.outputs.get("tool_calls", [])]
    # strict: exact ordered match. (Looser: set overlap / subsequence.)
    return {"key": "trajectory", "score": float(actual == expected)}
```

Variants: **exact-order match** (strict), **tool-set match** (order-agnostic), **superset** (allowed extra steps), or an **LLM judge** rating whether the trajectory was reasonable. Pair trajectory eval with final-answer eval for full coverage.

### Regression testing in CI

The payoff: make eval a **gate**, so a PR that drops quality fails just like a broken unit test.

```mermaid
flowchart LR
    PR["Pull request"] --> CI["CI job"]
    CI --> Ev["evaluate() on golden dataset"]
    Ev --> Chk{"mean score ≥<br/>baseline − ε ?"}
    Chk -->|yes| Pass["✅ merge"]
    Chk -->|no| Fail["❌ block + link experiment"]

    classDef ok fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef no fill:#f8d7da,stroke:#c62828,color:#000
    class Pass ok
    class Fail no
```
*Notice the gate compares to a **baseline with tolerance ε** — LLM scores wobble run-to-run, so don't gate on exact equality; gate on "not meaningfully worse."*

```python
# ci_eval.py  — exits non-zero to fail the build if quality regresses.
import sys
from statistics import mean
from langsmith import evaluate

results = evaluate(target, data="refund-qa",
                   evaluators=[is_concise, llm_correctness],
                   experiment_prefix="ci")

scores = [r["evaluation_results"]["results"][0].score
          for r in results if r.get("evaluation_results")]
avg = mean(scores) if scores else 0.0
BASELINE, EPSILON = 0.80, 0.03
print(f"mean score = {avg:.3f} (baseline {BASELINE})")
sys.exit(0 if avg >= BASELINE - EPSILON else 1)   # non-zero fails CI
```

> 💡 Keep the CI dataset small and fast (20–100 high-signal examples) so it runs on every PR; run the big nightly suite on a schedule. See [07-langgraph-advanced/06-evaluation-loops](../07-langgraph-advanced/06-evaluation-loops.md) for eval *inside* a running graph.

## 🌍 Real-World Connection

A docs-QA team wants to switch from GPT-4o to a cheaper model to cut cost. Vibes say "the cheap one seems fine." They build a 60-example dataset from real questions, write a faithfulness judge plus a code-based citation-format check, and run `evaluate()` for both models as two experiments. The comparison view shows the cheap model is 40% cheaper but faithfulness drops from 0.93 → 0.78 — it hallucinates citations. They keep GPT-4o for generation but route *retrieval reranking* to the cheap model, re-run, and land 25% cost savings with faithfulness intact. The dataset becomes their permanent CI gate.

## ✅ Best Practices
- **Start tiny, grow from production.** 20 real examples beat 1000 synthetic ones.
- **Prefer code evaluators** for anything deterministic; reserve LLM judges for genuine nuance.
- **Calibrate LLM judges** against human labels; pin `temperature=0` + structured output.
- **Evaluate RAG with the triad** (faithfulness first) and agents with **trajectory + answer**.
- **Gate CI with tolerance**, and **keep online eval** running on sampled prod traffic.

## ❌ Anti-Patterns
- "It looked good in the demo" as your only eval.
- Exact-match scoring open-ended answers (everything fails for trivial paraphrase reasons).
- Trusting an uncalibrated LLM judge as ground truth.
- A dataset of only easy/happy cases — you need the hard, adversarial, and historically-failed ones.
- Judge and target sharing the same model with no awareness of self-preference bias.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Scores swing wildly between runs | Non-determinism in target or judge | Set `temperature=0`; average over N runs; widen CI ε |
| Judge always scores high | Lenient/vague rubric, verbosity bias | Make rubric strict & specific; force structured 1-5 + reasoning |
| Good answers marked wrong | Exact-match on open-ended text | Switch to embedding similarity or LLM-judge |
| RAG faithful but unhelpful | Only measuring faithfulness | Add answer-relevance + context-relevance |
| Agent passes answer eval, bad in prod | No trajectory eval | Add trajectory evaluator over tool-call sequence |
| CI flaky | Gating on exact score equality | Compare to baseline − ε; enlarge dataset |

## 🛠️ Exercise / Mini-Challenge
1. Build a 5-example dataset and run `evaluate()` with the `is_concise` code evaluator. Read the per-example scores in the experiment.
2. Add the `llm_correctness` judge. Hand-label the 5 examples yourself and check whether the judge agrees (calibration).
3. Write a `faithfulness` LLM-judge evaluator that takes retrieved context + answer and scores grounding. *(Hint: rubric = "list claims, mark each supported/unsupported by context, score = supported/total.")*
4. Wrap (1)+(2) in a `ci_eval.py` that exits non-zero below a baseline.

## 🎯 Key Takeaways
- LLM eval converts fuzzy "is it good?" into **repeatable scores over a fixed dataset** — vibes don't scale.
- Pick evaluators on a spectrum: **code (cheap, rigid) → LLM-judge (nuanced, costly)**; calibrate judges.
- The **`evaluate()`** API runs target × dataset × evaluators into a **comparable experiment**.
- **RAG → the faithfulness/relevance triad; agents → trajectory + answer.** Gate CI with a tolerance.

## 🔗 Related Topics
- [01-langsmith](./01-langsmith.md) — datasets, experiments, annotation queues.
- [03-tracing](./03-tracing.md) — trajectory eval reads the trace structure.
- [05-guardrails](./05-guardrails.md) — online faithfulness checks double as runtime hallucination guards.
- [02-rag/07-advanced-rag](../02-rag/07-advanced-rag.md) — what to fix when context relevance is low.
- [07-langgraph-advanced/06-evaluation-loops](../07-langgraph-advanced/06-evaluation-loops.md) — eval *inside* a running graph.

## 📚 Interview Notes / Further Reading
- *"Why can't you unit-test an LLM like normal code?"* — Many valid answers + non-determinism; "correct" is multi-dimensional, not `==`.
- *"Offline vs online eval?"* — Offline = fixed dataset pre-ship (CI); online = scoring sampled live traffic.
- *"What is the RAG triad?"* — Context relevance, faithfulness/groundedness, answer relevance.
- *"How do you evaluate an agent?"* — Final-answer eval **plus** trajectory eval over the tool-call sequence.
- Docs: [LangSmith evaluation](https://docs.smith.langchain.com/evaluation), RAGAS metrics.
