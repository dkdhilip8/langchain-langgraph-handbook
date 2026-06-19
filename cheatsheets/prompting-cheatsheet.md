# 🎯 Prompting Cheatsheet

> **Level:** 🟢🟡 Beginner→Intermediate
> **Section:** cheatsheets · **Prerequisites:** [03-prompts-and-prompt-templates](../01-langchain-core/03-prompts-and-prompt-templates.md)
> **You'll be able to:** pick the right prompt template, do few-shot, design system prompts, prompt for structured output and RAG, and avoid common traps.

Prompts are the **interface to model behavior**. In LangChain, prompts are *templates* (Runnables) that turn variables into messages — reusable, composable, traceable.

---

## 🧱 Prompt Template Patterns

```python
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate, MessagesPlaceholder

# Chat (the default for chat models)
chat = ChatPromptTemplate.from_messages([
    ("system", "You are a {persona}. Be concise."),
    ("human", "{question}"),
])

# Single-string (completion-style)
string = PromptTemplate.from_template("Translate to {lang}: {text}")

# With history slot (memory / agents)
with_history = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
```

| Pattern | API | Use |
|---|---|---|
| Chat template | `ChatPromptTemplate.from_messages` | chat models |
| String template | `PromptTemplate.from_template` | completion / sub-prompts |
| Message list slot | `MessagesPlaceholder("name")` | inject prior turns / scratchpad |
| Pre-fill vars | `.partial(persona="tutor")` | fix some variables early |
| Compose | `prompt1 + prompt2` | concatenate templates |

> 🐛 Curly braces are special. To output a **literal `{`**, escape it as `{{` (e.g. when your prompt contains JSON examples).

---

## 🧩 Anatomy of a Good Prompt

```mermaid
flowchart TD
    R["Role / persona"] --> T["Task & goal"]
    T --> C["Context / inputs"]
    C --> CN["Constraints & format"]
    CN --> E["Examples (few-shot)"]
    E --> O["Output spec"]
    classDef k fill:#d4f4dd,stroke:#2e7d32,color:#000
    class R,T,O k
```
*Notice: order roughly = system (role+task+constraints) then human (context+question); examples sit between.*

---

## 💡 Few-Shot Prompting

```python
from langchain_core.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate

examples = [
    {"input": "2+2", "output": "4"},
    {"input": "3*3", "output": "9"},
]
example_prompt = ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")])
few_shot = FewShotChatMessagePromptTemplate(examples=examples, example_prompt=example_prompt)

final = ChatPromptTemplate.from_messages([
    ("system", "You are a calculator. Answer with only the number."),
    few_shot,
    ("human", "{input}"),
])
```

```python
# Dynamic example selection (semantic — pick the most similar examples):
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
selector = SemanticSimilarityExampleSelector.from_examples(examples, emb, Chroma, k=2)
few_shot = FewShotChatMessagePromptTemplate(
    example_selector=selector, example_prompt=example_prompt, input_variables=["input"],
)
```

| Few-shot style | When |
|---|---|
| Fixed examples | small, stable example set |
| `SemanticSimilarityExampleSelector` | large pool; pick most relevant per query |
| `LengthBasedExampleSelector` | fit as many examples as token budget allows |

> 💡 2–5 well-chosen examples usually beat 20 random ones. Show the **format and edge cases**, not just easy cases.

---

## 🧑‍🏫 System-Prompt Design

A strong system prompt covers: **role**, **task**, **constraints**, **tone/format**, and **what to do when unsure**.

```python
SYSTEM = """You are a senior support engineer for ACME Cloud.

Goals:
- Resolve the user's issue accurately and concisely.

Rules:
- Use ONLY the provided context; never invent product features.
- If the context is insufficient, say so and ask one clarifying question.
- Cite the doc section in [brackets] when you use it.

Format: short paragraphs, then a numbered action list."""
```

| Do | Don't |
|---|---|
| State the role and audience | Leave behavior implicit |
| Give explicit "when unsure" fallback | Assume the model will refuse to hallucinate |
| Specify output format precisely | Say "be nice" with no concrete spec |
| Put stable rules in system, variables in human | Cram dynamic data into the system prompt |

---

## 🏗️ Structured-Output Prompting

**Preferred:** use native structured output instead of asking for JSON in prose.

```python
from pydantic import BaseModel, Field

class Ticket(BaseModel):
    """A parsed support ticket."""
    severity: str = Field(description="one of: low, medium, high")
    summary: str = Field(description="one-sentence summary")

chain = ChatPromptTemplate.from_template("Parse this ticket:\n{text}") | model.with_structured_output(Ticket)
chain.invoke({"text": "Site is down for all users!"})   # Ticket(severity='high', ...)
```

If you must prompt for JSON manually (no tool calling available):

```python
from langchain_core.output_parsers import PydanticOutputParser
parser = PydanticOutputParser(pydantic_object=Ticket)
prompt = ChatPromptTemplate.from_template(
    "Parse the ticket.\n{format_instructions}\n\nTicket: {text}"
).partial(format_instructions=parser.get_format_instructions())
chain = prompt | model | parser
```

> 💡 Field **descriptions guide the model** — treat them as mini-instructions. See [05-structured-outputs](../01-langchain-core/05-structured-outputs.md).

---

## 📚 RAG Prompt Template

```python
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. "
     "If the answer is not in the context, say \"I don't know based on the provided documents.\" "
     "Cite sources as [n]."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
```

Checklist for a RAG prompt:
- ✅ "Use ONLY the context" — bounds the model to retrieved data.
- ✅ Explicit "I don't know" fallback — reduces hallucination.
- ✅ Ask for citations — enables verification.
- ✅ Keep context clearly delimited from the question.

See [rag-cheatsheet](./rag-cheatsheet.md) and [06-rag-fundamentals](../02-rag/06-rag-fundamentals.md).

---

## 🧠 Reasoning Prompts

| Technique | Prompt cue | Use |
|---|---|---|
| **Chain-of-thought** | "Think step by step before answering." | multi-step reasoning/math |
| **Plan-then-execute** | "First outline a plan, then carry it out." | complex tasks/agents |
| **ReAct** | interleave Thought / Action / Observation | tool-using agents |
| **Reflection / self-critique** | "Review your answer for errors and revise." | quality-critical outputs |
| **Decomposition** | "Break this into sub-questions." | multi-hop questions |

```python
# Separate reasoning from the final answer so the UI shows only the answer:
prompt = ChatPromptTemplate.from_template(
    "Reason step by step in <scratchpad>...</scratchpad>, "
    "then give the final answer after 'ANSWER:'.\n\nQuestion: {q}"
)
```

> 💡 With modern reasoning models, heavy CoT prompting is often unnecessary (they reason internally). Test whether it helps before adding it. See [05-reasoning-patterns](../05-reasoning-patterns/).

---

## 🧪 Prompt Composition & Reuse

```python
base = ChatPromptTemplate.from_messages([("system", "You are {persona}.")])
task = ChatPromptTemplate.from_messages([("human", "{question}")])
full = base + task                                  # concatenate
specialized = full.partial(persona="a Python tutor")  # fix the persona
```
Version and trace prompts with LangSmith Hub for production. See [10-observability-and-evaluation](../10-observability-and-evaluation/).

---

## 🐛 Common Pitfalls (quick)

| Symptom | Cause | Fix |
|---|---|---|
| `KeyError` / missing variable | template var not in input dict | match keys exactly or `.partial` them |
| Literal `{}` breaks template | unescaped braces | escape as `{{ }}` |
| JSON output unreliable | asking for JSON in prose | use `with_structured_output` |
| Model ignores format | format buried mid-prompt | put format rules last + be explicit |
| Hallucinations in RAG | no "use only context" rule | add bound + "I don't know" fallback |
| Few-shot examples confuse | examples don't match real format | mirror exact input/output shape |
| Bloated system prompt | dynamic data in system msg | keep system stable, vary the human msg |

Full tables → [common-pitfalls](../troubleshooting/common-pitfalls.md).

---

## 🎯 Key Takeaways
- Prompts are **templates (Runnables)** — compose, `.partial`, and reuse them.
- A good prompt = role + task + context + constraints + format (+ examples).
- Prefer **`with_structured_output`** over hand-asking for JSON.
- RAG prompts must **bound to context** and offer an "I don't know" exit.
- Match few-shot examples to the **exact** target format; fewer good ones win.

## 🔗 Related Topics
- [langchain-cheatsheet](./langchain-cheatsheet.md) · [rag-cheatsheet](./rag-cheatsheet.md) · [agents-cheatsheet](./agents-cheatsheet.md)
- [01-langchain-core](../01-langchain-core/) · [05-reasoning-patterns](../05-reasoning-patterns/)
