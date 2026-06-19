# Production Deployments

> **Level:** 🟡 Intermediate
> **Section:** 11-production · **Prerequisites:** [LangGraph Architecture](../00-foundations/05-langgraph-architecture.md), [Durable Execution](../07-langgraph-advanced/10-durable-execution.md)
> **You'll be able to:** Take a LangGraph app from a notebook cell to a containerized, streaming, health-checked HTTP service that ships through CI/CD.

## 📌 What You'll Learn

- How to **package** a LangChain/LangGraph app so it runs identically on your laptop and in production.
- How to **serve** a graph over HTTP with FastAPI — including async endpoints and **SSE streaming** of `.astream`.
- How to **containerize** with a multi-stage Docker build and orchestrate with docker-compose.
- How to manage **config and secrets** safely with `.env` + `pydantic-settings` — and why you never hardcode keys.
- How to add **liveness/readiness health checks** and wire up a **GitHub Actions CI/CD** pipeline.
- When to skip all of the above and use **LangGraph Platform / LangGraph Server** instead (`langgraph.json`, `langgraph dev/up/deploy`).

## 🧠 Intuition First (Why This Exists)

In a notebook, your graph is a Python object you `invoke()` from a cell. You are the only user, the API keys live in your shell, and "deployment" means re-running the cell. That works right up until someone else needs to use it.

Think of the difference between **cooking dinner for yourself** and **running a restaurant**. At home you grab whatever's in the fridge, taste as you go, and if you burn something you just start over. A restaurant has to serve many strangers at once, every plate identical, with allergens labeled, the kitchen inspected, and the recipe written down so a new cook can reproduce it. None of that makes the food taste better — it makes the kitchen *survivable at scale*.

Production deployment is the same shift. The problems that appear are not "make the LLM smarter" problems; they are operational:

- **Reproducibility** — "works on my machine" is not a deployment. Pinned dependencies + a container image fix this.
- **Concurrency** — one user at a time becomes hundreds. A single blocking Python process won't do; you need an async server and multiple workers.
- **Latency perception** — a 30-second LLM response feels broken if the user stares at a spinner. Streaming tokens as they arrive fixes the *felt* latency without changing the *actual* latency.
- **Secrets** — your `ANTHROPIC_API_KEY` cannot live in the source tree or the image. It must be injected at runtime.
- **Observability of health** — the orchestrator (Kubernetes, ECS, Fly, Render) needs a way to ask "are you alive?" and "are you ready for traffic?" without sending a real request.

The rest of this lesson builds that restaurant kitchen, one station at a time.

## 🏗️ Mental Model

A production LangGraph deployment is layers wrapping your compiled graph. The graph itself barely changes — what changes is everything *around* it.

```mermaid
flowchart TD
    subgraph Client["Clients"]
        B["Browser / SDK"]
    end
    subgraph Edge["Edge"]
        LB["Load<br/>balancer"]
    end
    subgraph Service["Container (Docker)"]
        UV["uvicorn<br/>workers"]
        API["FastAPI<br/>app"]
        G["Compiled<br/>LangGraph"]
        CFG["pydantic-settings<br/>(env)"]
    end
    subgraph Ext["External"]
        LLM["Anthropic /<br/>OpenAI API"]
        CP["Checkpointer<br/>(Postgres)"]
    end

    B --> LB --> UV --> API --> G
    G --> LLM
    G --> CP
    CFG -.config.-> API
    API -.->|"/healthz<br/>/readyz"| LB

    classDef svc fill:#dbeafe,stroke:#1e40af;
    classDef ext fill:#fef3c7,stroke:#92400e;
    class UV,API,G,CFG svc;
    class LLM,CP ext;
```

*Notice: your graph (`G`) is unchanged from the notebook — the new boxes are the server, the config loader, the container boundary, and the health-check path the load balancer probes.*

The request lifecycle for a *streaming* call threads through every layer and back:

```mermaid
sequenceDiagram
    direction LR
    actor U as User
    participant LB as Load<br/>balancer
    participant API as FastAPI
    participant G as LangGraph
    participant M as Model API
    U->>LB: POST /chat/stream
    LB->>API: forward
    API->>G: graph.astream(state)
    G->>M: messages (async)
    M-->>G: token deltas
    G-->>API: state updates
    API-->>LB: SSE: data: {...}
    LB-->>U: SSE chunk
    Note over API,U: connection stays open<br/>until graph finishes
    API-->>U: SSE: data: [DONE]
```

*Notice: the HTTP connection stays open for the whole graph run — each token round-trips back through the load balancer as a Server-Sent Event, so the user sees progress instead of a frozen spinner.*

## ⚙️ How It Works

**1. Packaging.** Production code is a *package*, not a notebook. You split the graph definition (`graph.py`) from the server (`app.py`) so the graph can be imported by FastAPI, by tests, and by LangGraph Server alike. Dependencies are pinned in `pyproject.toml` or `requirements.txt`. A lockfile (`uv.lock`, `poetry.lock`) guarantees the same versions everywhere.

**2. Serving with FastAPI.** FastAPI gives you async request handling, automatic OpenAPI docs, and Pydantic request/response validation. Each endpoint is an `async def` so a single worker can handle many concurrent requests while they wait on the (I/O-bound) model API. You run it under **uvicorn** (the ASGI server); in front of uvicorn you can run **gunicorn** as a process manager spawning multiple uvicorn workers (`gunicorn -k uvicorn.workers.UvicornWorker -w 4`).

**3. Streaming with SSE.** LangGraph's `.astream()` / `.astream_events()` yield incremental output. FastAPI's `StreamingResponse` with media type `text/event-stream` turns that async generator into Server-Sent Events. SSE is one-directional (server→client), text-based, and rides over plain HTTP — simpler than WebSockets and ideal for token streaming.

**4. Containerization.** A **multi-stage Docker build** keeps the final image small: stage one installs build tools and dependencies, stage two copies only the installed packages and your code. You run as a non-root user and never bake secrets into the image.

**5. Config & secrets.** `pydantic-settings` reads environment variables (and a local `.env` for dev) into a typed `Settings` object. Keys come from the environment at runtime — injected by the orchestrator's secret store (Kubernetes Secrets, AWS Secrets Manager, etc.). The `.env` file is git-ignored and never deployed.

**6. Health checks.** **Liveness** (`/healthz`) answers "is the process alive?" — if it fails, restart the container. **Readiness** (`/readyz`) answers "can I serve traffic?" — it verifies dependencies (checkpointer DB, model key present); if it fails, stop routing traffic but don't restart.

**7. CI/CD.** GitHub Actions runs lint + tests on every push, builds the Docker image, and on the main branch pushes the image and triggers a deploy.

**8. LangGraph Platform.** Instead of hand-rolling all of the above, LangGraph Server provides a production-grade API (threads, runs, streaming, persistence, cron) from a single `langgraph.json`. You choose self-hosted (`langgraph up` → Docker) or cloud (`langgraph deploy`).

## 💻 Code Examples

### Step 1 — Minimal: the graph as an importable module

```python
# app/graph.py
"""The compiled graph — identical to your notebook, just in a module."""
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from app.config import settings  # see Step 4


class State(TypedDict):
    messages: Annotated[list, add_messages]


# Model reads its key from the environment via settings — never hardcoded.
model = ChatAnthropic(
    model="claude-sonnet-4-6",
    api_key=settings.anthropic_api_key,
    max_tokens=1024,
)


async def chatbot(state: State) -> dict:
    # .ainvoke keeps the node non-blocking under an async server.
    response = await model.ainvoke(state["messages"])
    return {"messages": [response]}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile()


graph = build_graph()
```

### Step 2 — Realistic: a FastAPI app with sync + streaming endpoints

```python
# app/app.py
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.graph import graph
from app.config import settings


class ChatRequest(BaseModel):
    message: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: warm anything expensive (DB pools, model handshakes) here.
    app.state.ready = True
    yield
    # Shutdown: close pools, flush traces.
    app.state.ready = False


app = FastAPI(title="LangGraph Service", lifespan=lifespan)


@app.post("/chat")
async def chat(req: ChatRequest) -> dict:
    """Non-streaming: wait for the full graph result with .ainvoke."""
    result = await graph.ainvoke({"messages": [("user", req.message)]})
    return {"reply": result["messages"][-1].content}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Streaming: forward LangGraph token deltas as SSE."""

    async def event_generator():
        # stream_mode="messages" yields (token_chunk, metadata) tuples.
        async for chunk, _meta in graph.astream(
            {"messages": [("user", req.message)]},
            stream_mode="messages",
        ):
            if chunk.content:
                # SSE frame: "data: <payload>\n\n"
                yield f"data: {chunk.content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering (nginx)
        },
    )
```

### Step 3 — Production: health checks + config-aware endpoints

```python
# app/health.py
from fastapi import APIRouter, Response, status

from app.config import settings

router = APIRouter()


@router.get("/healthz")
async def liveness() -> dict:
    """Liveness: is the process up? Cheap, no external calls.
    A failure here tells the orchestrator to RESTART the container."""
    return {"status": "alive"}


@router.get("/readyz")
async def readiness(response: Response) -> dict:
    """Readiness: can we serve traffic? Check real dependencies.
    A failure here tells the orchestrator to STOP routing (no restart)."""
    checks = {
        "api_key_present": bool(settings.anthropic_api_key),
        # In a real app also ping the checkpointer DB, e.g.:
        # "checkpointer": await ping_postgres(settings.database_url),
    }
    if not all(checks.values()):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "checks": checks}
    return {"status": "ready", "checks": checks}
```

```python
# add to app/app.py
from app.health import router as health_router

app.include_router(health_router)
```

### Step 4 — Config & secrets with pydantic-settings

```python
# app/config.py
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Reads from env vars; falls back to .env in local dev only.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: str = Field(..., alias="ANTHROPIC_API_KEY")
    openai_api_key: str | None = Field(None, alias="OPENAI_API_KEY")
    database_url: str | None = Field(None, alias="DATABASE_URL")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # LangSmith tracing is opt-in via env, never hardcoded.
    langsmith_tracing: bool = Field(False, alias="LANGSMITH_TRACING")


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
```

```bash
# .env  (LOCAL DEV ONLY — git-ignored, never committed, never in the image)
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
LOG_LEVEL=INFO
LANGSMITH_TRACING=true
```

```gitignore
# .gitignore
.env
.env.*
*.key
__pycache__/
```

> **Rule:** the `.env` file exists only on your laptop. In production the same variable names are populated by the platform's secret manager. If `ANTHROPIC_API_KEY` is missing, `Settings()` raises at startup — fail fast, loudly, before serving a single request.

### Step 5 — Optional: LangServe for chain endpoints

If you have a plain LCEL chain (not a full graph), `langserve` auto-generates `/invoke`, `/batch`, and `/stream` routes:

```python
# Only for LCEL Runnables. LangGraph graphs are usually served via
# the FastAPI routes above or via LangGraph Server (Step 8).
from fastapi import FastAPI
from langserve import add_routes
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI()
chain = ChatPromptTemplate.from_template("Summarize: {text}") | ChatAnthropic(
    model="claude-sonnet-4-6"
)
add_routes(app, chain, path="/summarize")  # gives /summarize/stream for free
```

### Step 6 — Multi-stage Dockerfile

```dockerfile
# Dockerfile
# ---- Stage 1: build dependencies ----
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Install into an isolated venv so we can copy just the venv to stage 2.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Stage 2: slim runtime ----
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH"
WORKDIR /app

# Run as a non-root user — never run app containers as root.
RUN useradd --create-home --uid 10001 appuser

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser app/ ./app/

USER appuser
EXPOSE 8000

# Liveness probe at the image level (Docker/compose can read this).
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; \
    sys.exit(0) if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else sys.exit(1)"

# gunicorn manages multiple uvicorn workers; tune -w to CPU cores.
CMD ["gunicorn", "app.app:app", \
     "-k", "uvicorn.workers.UvicornWorker", \
     "-w", "4", "-b", "0.0.0.0:8000", \
     "--timeout", "120"]
```

> **Why secrets aren't in the Dockerfile:** baking `ANTHROPIC_API_KEY` via `ENV` or `ARG` leaks it into the image layers — anyone who pulls the image can extract it. Inject it at *run* time instead (`docker run -e`, compose `env_file`, K8s Secret).

### Step 7 — docker-compose for local prod-like runs

```yaml
# docker-compose.yml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env            # injected at runtime, NOT in the image
    depends_on:
      db:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "python", "-c",
             "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/readyz').status==200 else 1)"]
      interval: 15s
      timeout: 5s
      retries: 3

  db:                    # Postgres checkpointer for durable execution
    image: postgres:16
    environment:
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 10s
      timeout: 5s
      retries: 5
```

### Step 8 — LangGraph Server / Platform (the managed path)

Instead of the FastAPI plumbing, point LangGraph Server at your graph with a `langgraph.json`:

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./app/graph.py:graph"
  },
  "env": ".env",
  "python_version": "3.12"
}
```

```bash
# Local hot-reloading dev server (in-memory persistence)
langgraph dev

# Build + run the production server locally in Docker (Postgres-backed)
langgraph up

# Deploy to LangGraph Cloud (managed, auto-scaling)
langgraph deploy
```

`langgraph up`/`deploy` give you threads, runs, streaming endpoints, a built-in checkpointer, cron jobs, and a Studio UI — without writing the FastAPI layer yourself.

## 🌍 Real-World Connection

A support-copilot team ships their LangGraph agent as a container behind an internal load balancer. Their pipeline mirrors this lesson exactly:

- **Self-hosted vs cloud trade-off:** they started on **LangGraph Cloud** (`langgraph deploy`) to get streaming + persistence for free while iterating, then moved the high-volume tier to **self-hosted** (`langgraph up` in their own VPC) once data-residency rules required keeping conversation state in-house.
- **SSE streaming** is what makes the agent feel responsive — agents can take 10–40 seconds across multiple tool calls, and watching tokens stream beats a frozen spinner.
- **Readiness checks** gate the rollout: during a deploy, new pods report `not_ready` until the Postgres checkpointer connection is live, so the load balancer never sends a user to a pod that can't resume threads.
- **Secrets** live in their cloud secret manager; the same `Settings` class reads them in prod and reads `.env` on a developer's laptop.

## ✅ Best Practices

- **Split graph from server.** `graph.py` is importable by tests, FastAPI, and LangGraph Server alike.
- **Async all the way down.** Use `async def` endpoints and `.ainvoke`/`.astream` so one worker serves many concurrent, I/O-bound requests.
- **Pin dependencies and use a lockfile.** Reproducible builds start here.
- **Multi-stage Docker + non-root user + `.dockerignore`.** Small images, smaller attack surface.
- **Inject secrets at runtime** via env vars / secret managers; load them through `pydantic-settings`.
- **Two distinct health checks.** Liveness = restart signal; readiness = traffic signal. Don't conflate them.
- **Fail fast on missing config.** Let `Settings()` raise at startup rather than 500-ing on the first request.
- **Stream long responses.** SSE for token output; flush each chunk and disable proxy buffering.
- **Set sane worker counts and timeouts.** `gunicorn -w (2×cores)+1`, with a `--timeout` longer than your slowest agent run.
- **Prefer LangGraph Server** when you need threads, persistence, and streaming and don't want to maintain bespoke API plumbing.

## ❌ Anti-Patterns

- **Hardcoding API keys** in source, Dockerfiles, or committed `.env` files. One leaked commit = one revoked key.
- **Blocking calls in async endpoints.** Calling synchronous `graph.invoke()` (no `a`) inside `async def` stalls the whole event loop.
- **`reload=True` / `langgraph dev` in production.** Dev servers use in-memory state and a single process — they lose threads on restart.
- **One giant image with build tools and source secrets.** Bloated, slow to pull, and leaky.
- **A single health endpoint used for both probes.** A DB hiccup then triggers an unnecessary restart loop.
- **Buffering the whole LLM response then returning it** when the UX needs streaming — kills perceived performance.
- **Running as root** in the container.
- **No lockfile**, so prod silently picks up a breaking minor version.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| SSE response arrives all at once at the end | A proxy (nginx) or `gunicorn` buffers the stream | Send `X-Accel-Buffering: no`, `Cache-Control: no-cache`; ensure you `yield` per chunk and don't `await` the full result first |
| Server hangs / throughput collapses under load | Sync `graph.invoke()` called inside an `async def` endpoint | Switch to `await graph.ainvoke()` / `graph.astream()` |
| Container starts then immediately restarts | Liveness probe hitting a path that does heavy work or 404s | Make `/healthz` trivial; put dependency checks in `/readyz` only |
| `ValidationError: ANTHROPIC_API_KEY field required` at startup | Secret not injected into the container env | Add it to `env_file`/secret manager; confirm with `docker exec env` |
| Works locally, 500s in the image | A dependency only on your laptop, or unpinned versions drifted | Pin everything; rebuild from a clean checkout; use a lockfile |
| Threads/conversations lost after every deploy | In-memory checkpointer (`MemorySaver`) | Use a Postgres/SQLite checkpointer or LangGraph Server persistence |
| `langgraph up` can't find the graph | Wrong path/variable in `langgraph.json` | Point `graphs` at `./app/graph.py:graph` (file path + `:variable`) |
| Health check 503 forever during deploy | `/readyz` checks a dependency that isn't reachable yet | Verify DB URL/network; add a `start-period` so probes don't fire too early |

## 🛠️ Exercise / Mini-Challenge

Take the Step 2 app and harden it:

1. Add a `POST /chat/events` endpoint that uses `graph.astream_events(..., version="v2")` and emits SSE frames **only** for `on_chat_model_stream` events, ignoring the rest.
2. Extend `/readyz` to actually `await` a real check — connect to a Postgres checkpointer and run `SELECT 1`, returning 503 if it fails.
3. Add a `.dockerignore` (exclude `.env`, `.git`, `__pycache__`, tests) and rebuild — confirm the final image does **not** contain your key (`docker history` / `docker run ... env`).
4. **Stretch:** convert the same graph to run under `langgraph up`. Write the `langgraph.json`, start the server, and hit its `/threads`/`runs` streaming endpoint. Compare the developer effort against the hand-rolled FastAPI version.

*Success criteria:* tokens stream incrementally in `curl -N`, `/readyz` returns 503 when Postgres is down, and the image has no secret baked in.

## 🎯 Key Takeaways

- Production = wrapping your **unchanged** graph in layers: async server → container → config/secrets → health checks → CI/CD.
- **FastAPI + uvicorn/gunicorn** serves the graph; **`async` + `.ainvoke`/`.astream`** keeps it concurrent.
- **SSE via `StreamingResponse`** turns `.astream` into perceived-instant token output.
- **Multi-stage Docker**, non-root user, and runtime-injected secrets keep images small and safe.
- **Liveness ≠ readiness:** one restarts, the other gates traffic.
- **`pydantic-settings`** centralizes typed config; the key never lives in code.
- **LangGraph Server / Platform** (`langgraph.json`, `dev/up/deploy`) is the managed alternative — choose self-hosted for control/residency, cloud for speed.

## 🔗 Related Topics

- [Scaling Considerations](./02-scaling-considerations.md) — workers, autoscaling, concurrency limits.
- [Performance Optimization](./03-performance-optimization.md) — caching, latency, token budgets.
- [Security Best Practices](./05-security-best-practices.md) — secret rotation, network policy, auth.
- [Enterprise Architectures](./06-enterprise-architectures.md) — multi-tenant, VPC, data residency.
- [Observability](../10-observability-and-evaluation/02-observability.md) — tracing deployed graphs with LangSmith.
- [Durable Execution](../07-langgraph-advanced/10-durable-execution.md) — checkpointers that survive restarts.
- [Enterprise Copilot Project](../12-projects/07-enterprise-copilot.md) — an end-to-end deployed agent.

## 📚 Interview Notes / Further Reading

- **"How do you stream an LLM response over HTTP?"** — SSE (`text/event-stream`) via `StreamingResponse` wrapping an async generator over `.astream`; WebSockets only if you need bidirectional.
- **"Liveness vs readiness?"** — liveness → restart on failure; readiness → stop routing traffic, no restart. Keep them separate endpoints.
- **"Why multi-stage Docker?"** — build deps stay out of the runtime image: smaller, faster pulls, smaller attack surface.
- **"Where do secrets go?"** — runtime env injection via a secret manager, loaded with `pydantic-settings`; never in source, image layers, or committed `.env`.
- **"uvicorn vs gunicorn?"** — uvicorn is the ASGI server; gunicorn is a process manager that runs multiple uvicorn workers for multi-core concurrency.
- **"When LangGraph Server vs custom FastAPI?"** — Server gives threads/persistence/streaming/cron out of the box; roll your own only when you need custom routing the platform doesn't offer.
- Further reading: LangGraph Platform docs (`langgraph.json`, deployment options), FastAPI streaming responses, pydantic-settings, the Twelve-Factor App (config & disposability), and the LangServe README for LCEL chain serving.
