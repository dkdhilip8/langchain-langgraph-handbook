# 🔭 10 · Observability & Evaluation

> **Section:** 10-observability-and-evaluation
> **You'll be able to:** see *inside* your LLM app, measure whether it's actually any good, and stop it from doing harmful or off-policy things in production.

A model that works in your notebook is not a system you can trust in production. Once an LLM app is live, three questions dominate every on-call rotation and every standup:

1. **What is it doing?** — Can I *see* each request flow through prompts, retrievers, tools, and agents? (**Observability & Tracing**)
2. **Is it any good?** — Can I *measure* quality, not just vibe-check it, and catch regressions before users do? (**Evaluation**)
3. **Is it safe?** — Can I stop it emitting PII, toxic content, hallucinations, or off-topic answers? (**Guardrails**)

This section answers all three. It is the bridge between "I built a cool prototype" and "I run this for thousands of users."

---

## 🗺️ How These Topics Relate

```mermaid
flowchart LR
    subgraph App["Your LLM App"]
      U["User request"] --> G["Graph / chain / agent"]
    end

    G -->|emits runs| T["TRACE<br/>(LangSmith)"]
    T --> O["OBSERVE<br/>metrics · logs · dashboards"]
    T --> E["EVALUATE<br/>datasets · evaluators · LLM-judge"]
    G -.->|checks| GR["GUARD<br/>input/output guardrails"]
    GR -.->|block / fix / log| G

    O --> Insight["Insight & alerts"]
    E --> Insight
    Insight -->|improve prompts, models, retrieval| App

    classDef app fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef obs fill:#fff3cd,stroke:#f57f17,color:#000
    classDef guard fill:#f8d7da,stroke:#c62828,color:#000
    class U,G app
    class T,O,E,Insight obs
    class GR guard
```
*Notice the loop: you **trace** to **observe** and **evaluate**, then feed insight back to improve the app — while **guardrails** wrap the whole thing as a real-time safety layer.*

The mnemonic for the whole section: **trace → observe → evaluate → guard**.

---

## 📁 Files in This Section

| # | File | What it covers | Level |
|---|------|----------------|-------|
| 01 | [LangSmith](./01-langsmith.md) | The platform: projects, runs, traces, datasets, annotation queues, prompt hub | 🟡 |
| 02 | [Observability](./02-observability.md) | Three pillars (traces/metrics/logs), what to monitor, callbacks, OpenTelemetry, dashboards & alerting | 🟡 |
| 03 | [Tracing](./03-tracing.md) | Spans & runs, nested agents/tools, `@traceable`, metadata/tags, sampling, redaction | 🟡 |
| 04 | [Evaluation Frameworks](./04-evaluation-frameworks.md) | Offline vs online eval, evaluator types, `evaluate()` API, RAG metrics, agent trajectory, CI regression | 🔴 |
| 05 | [Guardrails](./05-guardrails.md) | Input/output guards: PII, prompt injection, toxicity, schema, grounding, topical boundaries | 🔴 |

---

## 📖 Recommended Reading Order

```mermaid
flowchart TD
    A["01 · LangSmith<br/>the platform & vocabulary"] --> B["03 · Tracing<br/>how runs/spans actually work"]
    B --> C["02 · Observability<br/>metrics, logs, alerting on top of traces"]
    C --> D["04 · Evaluation<br/>measure quality systematically"]
    D --> E["05 · Guardrails<br/>enforce safety in real time"]

    classDef step fill:#e3f2fd,stroke:#1565c0,color:#000
    class A,B,C,D,E step
```
*Notice we read 01 → 03 before 02: you need the vocabulary of runs/traces (01) and the mechanics of spans (03) before observability dashboards (02) make sense. Then evaluation (04) and guardrails (05) build on that foundation.*

**Why this order:**
- **01 LangSmith** gives you the vocabulary (project, run, trace) and the tool you'll use everywhere.
- **03 Tracing** drills into *how* runs nest — the core mechanic behind everything else.
- **02 Observability** zooms back out to the metrics/logs/alerting view production teams live in.
- **04 Evaluation** is where you turn "looks fine" into measurable, regression-tested quality.
- **05 Guardrails** is the real-time enforcement layer that keeps the system safe and on-policy.

> 💡 If you only have 20 minutes: read **01** (set `LANGSMITH_TRACING=true` and watch a trace appear) and skim the **04** `evaluate()` example. Those two give 80% of the production value.

---

## 🧰 What You'll Set Up

By the end of this section you should have, in a `.env` file:

```bash
LANGSMITH_TRACING=true            # turn on automatic tracing
LANGSMITH_API_KEY=lsv2_...        # from smith.langchain.com → Settings
LANGSMITH_PROJECT=my-app-prod     # group runs by environment/app
# optional self-hosted / EU:
# LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

…and the packages:

```bash
pip install -U langsmith langchain langchain-core langgraph \
  langchain-openai langchain-anthropic python-dotenv
```

---

## 🔗 Related Sections

- [09 · MCP Integration](../09-mcp-integration/README.md) — tools you'll be tracing often come from MCP servers.
- [07 · LangGraph Advanced](../07-langgraph-advanced/README.md) — durable graphs whose every node you'll want to trace, especially [06-evaluation-loops](../07-langgraph-advanced/06-evaluation-loops.md).
- [11 · Production](../11-production/README.md) — deployment, scaling, cost, and [security best practices](../11-production/05-security-best-practices.md) build directly on this section.
- [13 · Interview Prep](../13-interview-prep/README.md) — observability & eval show up constantly in system-design rounds.
