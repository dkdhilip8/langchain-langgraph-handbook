# 🦜 LangChain Cheatsheet

> **Level:** 🟢🟡 Beginner→Intermediate
> **Section:** cheatsheets · **Prerequisites:** [01-langchain-core](../01-langchain-core/)
> **You'll be able to:** recall the exact import and signature for models, messages, prompts, parsers, structured output, embeddings, vector stores, and retrievers.

Dense quick reference for **LangChain v0.3+** primitives. Every snippet assumes `from dotenv import load_dotenv; load_dotenv()` ran first. Swap model IDs for ones available in *your* account.

---

## 📦 Import Map (where things live)

| You want… | Import from |
|---|---|
| Chat models | `langchain_anthropic`, `langchain_openai`, `langchain_google_genai`, `langchain_aws` |
| Embeddings | same provider packages (e.g. `langchain_openai.OpenAIEmbeddings`) |
| Prompts | `langchain_core.prompts` |
| Output parsers | `langchain_core.output_parsers` |
| Messages | `langchain_core.messages` |
| Tools | `langchain_core.tools` |
| Runnables (LCEL) | `langchain_core.runnables` |
| Vector stores | `langchain_chroma`, `langchain_community.vectorstores`, `langchain_pinecone`, … |
| Document loaders / splitters | `langchain_community.document_loaders`, `langchain_text_splitters` |
| Retrievers | returned by `.as_retriever()` or `langchain.retrievers` |

> ❌ **Deprecated:** `from langchain.llms import OpenAI`, `from langchain.chat_models import ChatOpenAI`, `LLMChain`. Use provider packages + LCEL instead.

---

## 🤖 Chat Models

```python
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0, max_tokens=1024)
# model = ChatOpenAI(model="gpt-4o", temperature=0)

resp = model.invoke("Explain LCEL in one sentence.")
print(resp.content)          # the text
print(resp.usage_metadata)   # {'input_tokens': ..., 'output_tokens': ...}
print(resp.response_metadata) # provider stop reason, model name, etc.
```

| Method | Returns | Use for |
|---|---|---|
| `.invoke(input)` | single `AIMessage` | one-shot calls |
| `.stream(input)` | iterator of chunks | token-by-token UX |
| `.batch([a, b])` | list of results | parallel independent calls |
| `.ainvoke` / `.astream` / `.abatch` | awaitable | async servers |

Common constructor params: `temperature`, `max_tokens`, `timeout`, `max_retries`, `model_kwargs={...}`. See [02-chat-models](../01-langchain-core/02-chat-models.md).

```python
# Streaming
for chunk in model.stream("Write a haiku about retrieval."):
    print(chunk.content, end="", flush=True)
```

---

## 💬 Messages

```python
from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, ToolMessage, AIMessageChunk,
)

messages = [
    SystemMessage("You are a terse assistant."),
    HumanMessage("Capital of France?"),
    AIMessage("Paris."),
    HumanMessage("Population?"),
]
model.invoke(messages)
```

| Message | Role | Notes |
|---|---|---|
| `SystemMessage` | system | instructions / persona; usually first |
| `HumanMessage` | user | user input |
| `AIMessage` | assistant | model output; holds `.tool_calls` |
| `ToolMessage` | tool | result of a tool call; needs `tool_call_id` |
| `AIMessageChunk` | — | streamed partial; chunks add with `+` |

```python
# Tuple shorthand accepted by models & ChatPromptTemplate:
model.invoke([("system", "Be brief."), ("human", "Hi")])
```

---

## 📝 Prompts

```python
from langchain_core.prompts import (
    ChatPromptTemplate, PromptTemplate, MessagesPlaceholder, FewShotChatMessagePromptTemplate,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Answer in {language}."),
    MessagesPlaceholder("history"),   # injects a list of prior messages
    ("human", "{question}"),
])

msgs = prompt.invoke({"role": "tutor", "language": "English",
                      "history": [], "question": "What is RAG?"})
```

| Class | Use for |
|---|---|
| `ChatPromptTemplate.from_messages([...])` | chat models (the default) |
| `PromptTemplate.from_template("...")` | string/completion prompts |
| `MessagesPlaceholder("name")` | slot a variable-length message list (memory/agent scratchpad) |
| `FewShotChatMessagePromptTemplate` | few-shot examples (see [prompting-cheatsheet](./prompting-cheatsheet.md)) |
| `.partial(var=value)` | pre-fill some variables |

```python
prompt | model | StrOutputParser()   # the canonical chain
```

See [03-prompts-and-prompt-templates](../01-langchain-core/03-prompts-and-prompt-templates.md).

---

## 🔧 Output Parsers

```python
from langchain_core.output_parsers import (
    StrOutputParser, JsonOutputParser, CommaSeparatedListOutputParser,
)

chain = prompt | model | StrOutputParser()   # → plain str
```

| Parser | Output | Notes |
|---|---|---|
| `StrOutputParser` | `str` | extracts `.content` |
| `JsonOutputParser` | `dict` | tolerant JSON; can take a Pydantic schema; **streamable** |
| `CommaSeparatedListOutputParser` | `list[str]` | quick lists |
| `PydanticOutputParser` | Pydantic obj | inject `.get_format_instructions()` into the prompt |

> 💡 For structured data prefer **`with_structured_output`** (below) over manual parsers — it uses native tool/function calling and is far more reliable. See [04-output-parsers](../01-langchain-core/04-output-parsers.md).

---

## 🏗️ Structured Output (preferred)

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    """A person extracted from text."""
    name: str = Field(description="full name")
    age: int | None = Field(default=None, description="age in years")

structured = model.with_structured_output(Person)
person = structured.invoke("Ada Lovelace was 36.")
print(person.name, person.age)   # Ada Lovelace 36
```

| Schema form | When |
|---|---|
| Pydantic `BaseModel` | richest: validation, defaults, descriptions |
| `TypedDict` | lightweight, no validation |
| JSON schema `dict` | dynamic / generated schemas |

Options: `with_structured_output(Schema, method="json_schema" | "function_calling" | "json_mode", include_raw=True)`. `include_raw=True` returns `{"raw", "parsed", "parsing_error"}` so a parse failure doesn't crash. See [05-structured-outputs](../01-langchain-core/05-structured-outputs.md).

---

## 🧮 Embeddings

```python
from langchain_openai import OpenAIEmbeddings
emb = OpenAIEmbeddings(model="text-embedding-3-small")

vec = emb.embed_query("hello")             # list[float], single text
vecs = emb.embed_documents(["a", "b"])     # list[list[float]], batch
```

| Method | Use |
|---|---|
| `embed_query(text)` | embed one query |
| `embed_documents(texts)` | embed many docs (batched) |
| `aembed_query` / `aembed_documents` | async |

> 💡 Embed **queries and documents with the same model**. Picking dimensionality/model is a cost vs. quality trade-off. See [01-embeddings](../02-rag/01-embeddings.md).

---

## 🗄️ Vector Stores

```python
from langchain_chroma import Chroma
from langchain_core.documents import Document

docs = [Document(page_content="LangGraph adds state.", metadata={"src": "docs"})]

store = Chroma.from_documents(docs, embedding=emb, persist_directory="./chroma")
# or incremental:
store = Chroma(embedding_function=emb, persist_directory="./chroma")
store.add_documents(docs)

hits = store.similarity_search("what adds state?", k=3)
hits_scored = store.similarity_search_with_score("...", k=3)   # [(Document, score)]
```

| Operation | Method |
|---|---|
| Build from docs | `VectorStore.from_documents(docs, embedding)` |
| Add later | `.add_documents(docs)` |
| Search | `.similarity_search(q, k=4)` |
| Search + scores | `.similarity_search_with_score(q, k=4)` |
| MMR (diverse) | `.max_marginal_relevance_search(q, k=4, fetch_k=20)` |
| To retriever | `.as_retriever(...)` |

Common stores: `Chroma`, `FAISS` (`langchain_community.vectorstores.FAISS`), `PGVector`, `Pinecone`, `Qdrant`, `Weaviate`. See [02-vector-stores](../02-rag/02-vector-stores.md).

---

## 🔎 Retrievers

```python
retriever = store.as_retriever(
    search_type="mmr",                  # "similarity" | "mmr" | "similarity_score_threshold"
    search_kwargs={"k": 4, "fetch_k": 20, "filter": {"src": "docs"}},
)
docs = retriever.invoke("what adds state?")   # retrievers are Runnables
```

| Retriever | From | Why |
|---|---|---|
| Vector store retriever | `.as_retriever()` | the default |
| `MultiQueryRetriever` | `langchain.retrievers` | LLM rewrites query into variants |
| `ContextualCompressionRetriever` | `langchain.retrievers` | rerank/compress hits |
| `EnsembleRetriever` | `langchain.retrievers` | hybrid (e.g. BM25 + dense) |
| `ParentDocumentRetriever` | `langchain.retrievers` | small chunks → return parents |

See [05-retrievers](../02-rag/05-retrievers.md) and the [rag-cheatsheet](./rag-cheatsheet.md).

---

## 📄 Loaders & Splitters (ingestion)

```python
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = PyPDFLoader("paper.pdf").load()           # list[Document]
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)
```

| Loader | Source |
|---|---|
| `TextLoader`, `DirectoryLoader` | local files |
| `PyPDFLoader`, `UnstructuredFileLoader` | PDFs / mixed |
| `WebBaseLoader`, `RecursiveUrlLoader` | web pages |
| `CSVLoader`, `JSONLoader` | structured |

> 💡 `RecursiveCharacterTextSplitter` is the safe default; it splits on paragraphs → lines → words to keep semantic units intact. See [03-document-loaders](../02-rag/03-document-loaders.md) and [04-text-splitters](../02-rag/04-text-splitters.md).

---

## 🔗 The Canonical Chain (LCEL)

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Summarize: {text}")
chain = prompt | model | StrOutputParser()

chain.invoke({"text": "LangChain composes LLM apps from small pieces."})
```

The `|` pipes the output of one Runnable into the next. Full Runnable interface, parallelism, fallbacks, retries, config → [lcel-cheatsheet](./lcel-cheatsheet.md).

```mermaid
flowchart LR
    P["ChatPromptTemplate"] --> M["ChatModel"] --> O["StrOutputParser"] --> R["str"]
```
*Notice: each box is a Runnable; `.invoke` flows left→right.*

---

## ⚡ Config, Callbacks, Tags

```python
chain.invoke(
    {"text": "..."},
    config={
        "run_name": "summary",
        "tags": ["prod", "v2"],
        "metadata": {"user_id": "u123"},
        "max_concurrency": 5,
    },
)
```
These power LangSmith traces and let you bind runtime values without changing the chain. See [10-observability-and-evaluation](../10-observability-and-evaluation/).

---

## 🐛 Common Pitfalls (quick)

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError` on `langchain.llms` | deprecated path | use provider pkg (`langchain_openai`) |
| Model returns markdown JSON, parse fails | manual JSON parsing | use `with_structured_output` |
| Prompt vars not filled | mismatched keys | input dict keys must match `{vars}` |
| `KeyError` in retriever filter | store-specific filter syntax | check the vector store's filter format |
| Embedding mismatch | query/doc embedded with different models | use one embeddings model everywhere |

Full tables → [troubleshooting/common-pitfalls.md](../troubleshooting/common-pitfalls.md).

---

## 🎯 Key Takeaways
- Import models from **provider packages**, compose with **LCEL** (`prompt | model | parser`).
- Prefer **`with_structured_output`** over manual parsers for typed data.
- A retriever is just a Runnable; tune it via `search_type` + `search_kwargs`.
- Use the **same embeddings model** for queries and documents.

## 🔗 Related Topics
- [lcel-cheatsheet](./lcel-cheatsheet.md) · [rag-cheatsheet](./rag-cheatsheet.md) · [prompting-cheatsheet](./prompting-cheatsheet.md)
- [01-langchain-core](../01-langchain-core/) · [02-rag](../02-rag/)
