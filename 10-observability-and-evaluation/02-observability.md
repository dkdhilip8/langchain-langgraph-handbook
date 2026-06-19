# Observability

> **Level:** 🟡 Intermediate
> **Section:** 10-observability-and-evaluation · **Prerequisites:** [01-langsmith](./01-langsmith.md), [01-langchain-core/06-chains-and-lcel](../01-langchain-core/06-chains-and-lcel.md)
> **You'll be able to:** instrument an LLM app with the three pillars (traces, metrics, logs), decide *what* to monitor, wire up callbacks/OpenTelemetry, and build dashboards & alerts that catch problems before users do.

## 📌 What You'll Learn
- The **three pillars** of observability — traces, metrics, logs — and how they apply to LLM apps specifically.
- The signals that actually matter: **latency, tokens, cost, error rate, quality**.
- How LangChain's **callback system** is the foundation of all instrumentation.
- The **OpenTelemetry (OTel)** angle for plugging into existing infra (Grafana, Datadog).
- How to design **dashboards and alerts** that page you for the right things.

## 🧠 Intuition First (Why This Exists)

**Monitoring** answers questions you already knew to ask ("is CPU above 80%?"). **Observability** is the property of a system that lets you answer questions you *didn't* anticipate ("why are German-language refund questions suddenly costing 3× and timing out?"). LLM apps desperately need the second kind, because their failure modes are weird, emergent, and data-dependent. A deploy that passes every unit test can still degrade quality the moment a prompt change interacts with a long-tail input.

Traditional web observability already gives us a vocabulary — **traces, metrics, logs** ("the three pillars") — and LLM apps inherit all of it. But LLM apps add dimensions classic services never had: **token usage**, **dollar cost per request**, **non-deterministic output**, and a notion of **quality** that isn't a 200-vs-500 status code. Observability for LLM apps = the three pillars **plus** these LLM-native signals.

> Analogy: traditional observability is the **dashboard of a car** (speed, fuel, engine temp). LLM observability adds a **co-pilot that also rates how well you're driving** — because "the engine ran fine" doesn't mean "you arrived at the right place."

## 🏗️ Mental Model — The Observability Stack

```mermaid
flowchart TD
    subgraph App["LLM Application"]
      R["Runnables / Graph nodes"]
      CB["Callback handlers<br/>(the instrumentation seam)"]
      R --> CB
    end

    CB --> Traces["TRACES<br/>request flow, spans<br/>(LangSmith / OTel)"]
    CB --> Metrics["METRICS<br/>latency, tokens, cost,<br/>error rate, QPS (Prometheus)"]
    CB --> Logs["LOGS<br/>structured events,<br/>errors, decisions"]

    Traces --> Dash["Dashboards"]
    Metrics --> Dash
    Logs --> Dash
    Metrics --> Alert["Alerting<br/>(thresholds / anomalies)"]
    Traces --> Alert
    Alert --> Pager["On-call / Slack"]

    classDef app fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef pillar fill:#fff3cd,stroke:#f57f17,color:#000
    classDef out fill:#e3f2fd,stroke:#1565c0,color:#000
    class R,CB app
    class Traces,Metrics,Logs pillar
    class Dash,Alert,Pager out
```
*Notice the **callback handler is the single seam**: every pillar is fed from the same callback events, so you instrument once and route to many backends.*

The three pillars, mapped to LLM apps:

| Pillar | Classic meaning | LLM-app meaning | Tool |
|---|---|---|---|
| **Traces** | Distributed request spans | The nested chain/agent/tool/llm run tree | LangSmith, OTel |
| **Metrics** | Counters/gauges/histograms | Latency, tokens, $cost, error rate, QPS, quality score | Prometheus/Grafana, LangSmith dashboards |
| **Logs** | Text/structured events | Tool errors, guardrail blocks, routing decisions | stdout JSON, Loki, ELK |

## ⚙️ How It Works

### What to monitor (the five signals)

```mermaid
flowchart LR
    Req["Request"] --> M1["⏱️ Latency<br/>p50 / p95 / p99<br/>+ time-to-first-token"]
    Req --> M2["🔢 Tokens<br/>input / output<br/>per call & per trace"]
    Req --> M3["💲 Cost<br/>$/request, $/user,<br/>daily burn"]
    Req --> M4["❌ Error rate<br/>exceptions, timeouts,<br/>tool failures, rate limits"]
    Req --> M5["⭐ Quality<br/>👍/👎, eval scores,<br/>guardrail block rate"]

    classDef m fill:#fff3cd,stroke:#f57f17,color:#000
    class M1,M2,M3,M4,M5 m
```
*Notice quality (M5) is the LLM-native signal classic monitoring lacks — and the hardest to get right (that's all of [04-evaluation-frameworks](./04-evaluation-frameworks.md)).*

- **Latency** — track **percentiles, not averages** (p95/p99). For streaming UIs, **time-to-first-token (TTFT)** matters more than total time. Break down by step: a slow p99 is often the retriever or a tool, not the model.
- **Tokens** — input vs output, per call and per trace. Token spikes predict cost spikes and context-window errors.
- **Cost** — derived from tokens × model pricing. Watch **$/request** and **daily burn**; a runaway agent loop shows up here first.
- **Error rate** — not just HTTP 5xx: tool exceptions, JSON-parse failures, rate-limit (429) retries, content-filter rejections, agent step-limit hits.
- **Quality** — human feedback (👍/👎), online eval scores, guardrail block rate, "I don't know" rate. The one metric users actually feel.

### Callbacks — the instrumentation foundation

Everything above is fed by LangChain's **callback system**. A callback handler receives lifecycle events for every Runnable: `on_chain_start`, `on_llm_start`, `on_llm_end` (with token usage), `on_tool_start/end`, `on_retriever_end`, `on_*_error`. LangSmith's tracer is *just a callback handler*. You can add your own to push metrics anywhere.

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
import time

class MetricsHandler(BaseCallbackHandler):
    """Minimal handler that emits latency, token, and error metrics.
    In production these `_emit` calls would push to Prometheus/StatsD/OTel."""

    def on_llm_start(self, serialized, prompts, **kwargs):
        self._t0 = time.perf_counter()

    def on_llm_end(self, response, **kwargs):
        latency = time.perf_counter() - self._t0
        usage = (response.llm_output or {}).get("token_usage", {})
        self._emit("llm.latency_seconds", latency)
        self._emit("llm.input_tokens", usage.get("prompt_tokens", 0))
        self._emit("llm.output_tokens", usage.get("completion_tokens", 0))

    def on_llm_error(self, error, **kwargs):
        self._emit("llm.errors", 1, tags={"type": type(error).__name__})

    def _emit(self, name, value, tags=None):
        print(f"[metric] {name}={value} {tags or ''}")  # replace with real client

model = ChatOpenAI(model="gpt-4o", temperature=0)
# Attach per-call (or globally via config). Coexists with LangSmith tracing.
model.invoke("Hello", config={"callbacks": [MetricsHandler()]})
```

> 🔑 Built-in helpers like `get_openai_callback()` already aggregate token/cost for a block of calls. Use them for quick local checks; use a real metrics handler (or LangSmith) for production.

### The metric flow (request → dashboard → page)

```mermaid
sequenceDiagram
    participant U as User
    participant App as LLM App
    participant CB as Callbacks
    participant TS as Time-series DB
    participant D as Dashboard
    participant A as Alertmanager
    participant O as On-call

    U->>App: request
    App->>CB: on_llm_start / on_tool_start
    App-->>U: streamed response
    App->>CB: on_llm_end (tokens, latency)
    CB->>TS: push metrics (async)
    TS->>D: query (p95 latency, $/req)
    TS->>A: evaluate alert rules
    A->>O: page if p99 > 8s for 5m
    Note over O: O opens trace in LangSmith,<br/>finds the slow span
```
*Notice metrics tell you **that** something broke; you then jump to the **trace** to find **where**. Metrics + traces are complementary, not redundant.*

### The OpenTelemetry angle

If your org already runs Grafana/Datadog/Honeycomb, you don't have to silo LLM telemetry. **OpenTelemetry (OTel)** is the vendor-neutral standard for traces/metrics/logs, and there's a growing **GenAI semantic-convention** (standard attribute names like `gen_ai.usage.input_tokens`, `gen_ai.request.model`). LangSmith can **export traces in OTel format** (and ingest OTel), and instrumentation libraries (e.g., OpenLLMetry / OpenInference) emit OTel spans from LangChain.

```mermaid
flowchart LR
    App["LangChain app"] --> Inst["OTel instrumentation<br/>(GenAI conventions)"]
    Inst --> Col["OTel Collector"]
    Col --> LS["LangSmith"]
    Col --> Graf["Grafana / Tempo"]
    Col --> DD["Datadog / Honeycomb"]

    classDef a fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef b fill:#e3f2fd,stroke:#1565c0,color:#000
    class App,Inst a
    class Col,LS,Graf,DD b
```
*Notice OTel lets one instrumentation layer fan out to LangSmith **and** your existing APM, so LLM telemetry lives next to the rest of your stack.*

**When to choose what:** Use **LangSmith** for LLM-native trace inspection and evaluation; layer **OTel/Prometheus/Grafana** when you must correlate LLM behavior with the surrounding service mesh, DB, and infra you already monitor. They're complementary.

### Dashboards & alerting

A good LLM dashboard has rows for each signal: latency percentiles, token/cost trend, error-rate breakdown by type, and a quality panel (feedback + online eval). Alerts should be **symptom-based and burn-aware**:

- p99 latency > 8s for 5 min → page.
- Error rate > 2% over 10 min → page.
- Daily cost > 1.3× trailing 7-day average → notify (cost runaway / loop).
- 👎 rate > 10% over 1h → notify (quality regression).
- Guardrail block rate spike → notify (possible attack or prompt regression).

> ❌ Don't alert on raw averages or single requests — you'll either miss real problems (averages hide tail latency) or drown in noise (single-request alerts). Alert on **percentiles over a window**.

## 🌍 Real-World Connection

A fintech copilot team runs Datadog for their whole platform. They add OpenInference OTel instrumentation so LLM spans land in Datadog *and* LangSmith. One morning Datadog pages: p99 latency doubled. The dashboard shows tokens-per-request also doubled at the same timestamp — a clue. They open the slowest trace in LangSmith and see a new "summarize history" node is stuffing the entire conversation into the prompt. Because metrics (Datadog) and traces (LangSmith) shared a request ID via OTel, root-causing took minutes. They cap history length, deploy, and the percentile drops back.

## ✅ Best Practices
- **Instrument once at the callback seam**, fan out to many backends (LangSmith + OTel).
- **Track percentiles** (p95/p99) and **TTFT**, not averages.
- **Attribute cost per feature/user/tenant** via metadata so you know *what* to optimize.
- **Use structured (JSON) logs** with a `trace_id` so logs link back to traces.
- **Alert on windows and burn rate**, page only on user-facing symptoms.

## ❌ Anti-Patterns
- Logging full prompts/outputs at INFO with no redaction (PII leak; see [03-tracing](./03-tracing.md)).
- Monitoring only infra (CPU/RAM) and ignoring tokens/cost/quality — the LLM-native signals.
- One giant log line per request with no structure — ungreppable, uncorrelatable.
- Alert fatigue from per-request thresholds; nobody reads a channel that pages 200×/day.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Cost dashboard flat then a cliff | Agent retry/reflection loop | Add step limits; alert on $/request; inspect the loop's trace |
| Latency "fine" but users complain | Averaging hides p99; no TTFT metric | Switch to percentiles; track time-to-first-token for streaming |
| Token usage from callback is 0 | Streaming responses don't always populate `llm_output` | Enable `stream_usage=True` / read usage from chunks or LangSmith |
| Logs can't be tied to a trace | No correlation ID | Inject `trace_id`/`run_id` into every log line |
| OTel spans missing token attrs | Instrumentation predates GenAI conventions | Upgrade instrumentation; map to `gen_ai.*` attributes |

## 🛠️ Exercise / Mini-Challenge
1. Attach the `MetricsHandler` above to a small LCEL chain and confirm you see latency + token metrics printed for each call.
2. Extend it with `on_tool_start`/`on_tool_end` to time tool calls separately from LLM calls.
3. Sketch (on paper or in Grafana) a 4-panel dashboard — latency p95/p99, $/request, error rate by type, 👎 rate — and write one alert rule for each. *(Hint: every rule should be a percentile/rate over a time window.)*

## 🎯 Key Takeaways
- Observability = **traces + metrics + logs**, plus LLM-native signals **tokens, cost, quality**.
- The **callback handler** is the universal instrumentation seam — instrument once, route everywhere.
- **OpenTelemetry** integrates LLM telemetry with your existing APM via GenAI semantic conventions.
- **Alert on percentiles/rates over windows**; jump from a metric alert to the **trace** to find the cause.

## 🔗 Related Topics
- [01-langsmith](./01-langsmith.md) — the trace pillar in detail.
- [03-tracing](./03-tracing.md) — span mechanics, sampling, redaction.
- [04-evaluation-frameworks](./04-evaluation-frameworks.md) — the quality signal, measured rigorously.
- [11-production/03-performance-optimization](../11-production/03-performance-optimization.md) & [04-cost-optimization](../11-production/04-cost-optimization.md) — acting on latency/cost data.

## 📚 Interview Notes / Further Reading
- *"Monitoring vs observability?"* — Monitoring watches known signals; observability lets you ask unanticipated questions from rich telemetry.
- *"What would you monitor for an LLM API?"* — Latency percentiles + TTFT, input/output tokens, $/request, error rate by type, and a quality signal (feedback/eval).
- *"How do callbacks relate to tracing?"* — Tracing is implemented as a callback handler; both consume the same lifecycle events.
- Docs: [OpenTelemetry GenAI conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), [LangSmith dashboards](https://docs.smith.langchain.com/).
