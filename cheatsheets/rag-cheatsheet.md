# 📚 RAG Cheatsheet

> **Level:** 🟡🔴 Intermediate→Advanced
> **Section:** cheatsheets · **Prerequisites:** [02-rag](../02-rag/)
> **You'll be able to:** stand up an ingestion pipeline, tune retrieval, build a minimal RAG chain, and reach for advanced techniques + eval metrics.

RAG = **Retrieval-Augmented Generation**: fetch relevant context at query time and stuff it into the prompt so the LLM answers from *your* data, not just its training. Two phases: **ingestion** (offline) and **retrieval + generation** (online).

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (offline)"]
        L["Load"] --> S["Split"] --> E["Embed"] --> V["Vector Store"]
    end
    subgraph Query["Query (online)"]
        Q["Question"] --> R["Retrieve top-k"] --> C["Format context"] --> P["Prompt"] --> M["LLM"] --> A["Answer"]
    end
    V -. similarity search .-> R
    classDef store fill:#fff3cd,stroke:#f57f17,color:#000
    class V store
```
*Notice: the LLM never sees raw documents — only retrieved, formatted chunks.*

---

## 1️⃣ Ingestion: Load → Split → Embed → Store

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# Load
docs = PyPDFLoader("handbook.pdf").load()                      # list[Document]

# Split
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)

# Embed + Store
emb = OpenAIEmbeddings(model="text-embedding-3-small")
store = Chroma.from_documents(chunks, embedding=emb, persist_directory="./db")
```

| Step | Tool | Knobs |
|---|---|---|
| Load | `PyPDFLoader`, `WebBaseLoader`, `DirectoryLoader` | source format |
| Split | `RecursiveCharacterTextSplitter` | `chunk_size`, `chunk_overlap` |
| Embed | `OpenAIEmbeddings`, provider embeddings | model, dimensionality |
| Store | `Chroma`, `FAISS`, `PGVector`, `Pinecone`, `Qdrant` | metadata, index params |

> 💡 **Chunking is the highest-leverage knob.** Too big → diluted context & wasted tokens; too small → lost meaning. Start ~800–1200 chars with ~10–15% overlap, then tune. See [04-text-splitters](../02-rag/04-text-splitters.md).

---

## 2️⃣ Retrieval Options

```python
retriever = store.as_retriever(
    search_type="similarity",            # "similarity" | "mmr" | "similarity_score_threshold"
    search_kwargs={"k": 4},
)

# MMR for diversity (reduce near-duplicate chunks):
retriever = store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5},
)

# Threshold to drop weak hits:
retriever = store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.75, "k": 6},
)

# Metadata filtering:
retriever = store.as_retriever(search_kwargs={"k": 4, "filter": {"source": "handbook"}})
```

| `search_type` | What it does | When |
|---|---|---|
| `similarity` | top-k nearest | default |
| `mmr` | relevance + diversity | many near-duplicate chunks |
| `similarity_score_threshold` | drop below threshold | precision over recall |

See [05-retrievers](../02-rag/05-retrievers.md).

---

## 3️⃣ Minimal RAG Chain (LCEL)

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template(
    "Answer using ONLY the context. If the answer isn't there, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | model | StrOutputParser()
)
rag.invoke("How does checkpointing work?")
```

```python
# Return sources alongside the answer:
from langchain_core.runnables import RunnableParallel
rag_with_sources = RunnableParallel(
    {"context": retriever, "question": RunnablePassthrough()}
).assign(answer=(
    lambda x: {"context": format_docs(x["context"]), "question": x["question"]}
) | prompt | model | StrOutputParser())
```

See [06-rag-fundamentals](../02-rag/06-rag-fundamentals.md) and the [lcel-cheatsheet](./lcel-cheatsheet.md).

---

## 4️⃣ Advanced Techniques Checklist

| Technique | What it fixes | How |
|---|---|---|
| **Hybrid search** | dense misses exact terms/keywords | `EnsembleRetriever([bm25, dense])` |
| **Reranking** | top-k has relevant-but-not-best order | Cohere Rerank / cross-encoder via `ContextualCompressionRetriever` |
| **Query rewriting** | vague/under-specified queries | `MultiQueryRetriever` (LLM generates variants) |
| **HyDE** | query/doc vocabulary mismatch | embed a hypothetical answer, search with it |
| **Parent-document** | small chunks lose context | `ParentDocumentRetriever` (search small, return parent) |
| **Contextual compression** | noisy chunks waste tokens | compress/extract relevant spans before the LLM |
| **Metadata filtering** | wrong-scope retrieval | filter by `source`, `date`, `tenant` |
| **Self-query** | natural-language filters | `SelfQueryRetriever` parses query → metadata filter |
| **Multi-vector / summary index** | tables/images don't embed well | embed summaries, link to raw |

```python
# Hybrid (BM25 + dense)
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
bm25 = BM25Retriever.from_documents(chunks); bm25.k = 4
hybrid = EnsembleRetriever(retrievers=[bm25, store.as_retriever()], weights=[0.4, 0.6])

# Reranking
from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
compressed = ContextualCompressionRetriever(
    base_compressor=CohereRerank(model="rerank-english-v3.0", top_n=3),
    base_retriever=store.as_retriever(search_kwargs={"k": 20}),
)

# Multi-query
from langchain.retrievers.multi_query import MultiQueryRetriever
mq = MultiQueryRetriever.from_llm(retriever=store.as_retriever(), llm=model)
```

> 💡 **Order of operations that usually wins:** retrieve wide (`k=20`) → rerank → keep top 3–5. Add hybrid if you have keyword-heavy queries (IDs, names, code). See [07-advanced-rag](../02-rag/07-advanced-rag.md).

---

## 5️⃣ Agentic RAG (when one-shot retrieval isn't enough)

```python
from langgraph.prebuilt import create_react_agent
from langchain.tools.retriever import create_retriever_tool

retriever_tool = create_retriever_tool(
    store.as_retriever(), "search_docs", "Search the handbook for relevant passages.",
)
agent = create_react_agent(model, tools=[retriever_tool])
agent.invoke({"messages": [("user", "Compare checkpointers and explain trade-offs.")]})
```
The agent decides *whether*, *what*, and *how many times* to retrieve. See [08-agentic-rag](../02-rag/08-agentic-rag.md).

---

## 6️⃣ Evaluation Metrics

| Metric | Question it answers | Notes |
|---|---|---|
| **Context recall** | Did we retrieve the docs that contain the answer? | retrieval quality |
| **Context precision** | Are retrieved docs actually relevant (ranked high)? | reranking quality |
| **Faithfulness / groundedness** | Is the answer supported by the context (no hallucination)? | LLM-as-judge |
| **Answer relevancy** | Does the answer address the question? | LLM-as-judge |
| **Correctness** | Does it match a reference answer? | needs labels |

```python
# Sketch: LangSmith evaluation
from langsmith import Client
from langsmith.evaluation import evaluate
evaluate(lambda x: rag.invoke(x["question"]),
         data="rag-eval-set",
         evaluators=[faithfulness_evaluator, relevancy_evaluator])
```
Tools: **RAGAS**, LangSmith evaluators, custom LLM-as-judge. **Separate retrieval metrics from generation metrics** — they fail for different reasons. See [04-evaluation-frameworks](../10-observability-and-evaluation/04-evaluation-frameworks.md).

---

## 🐛 Common Pitfalls (quick)

| Symptom | Cause | Fix |
|---|---|---|
| Retrieval returns junk | chunks too big/small, wrong embeddings | tune chunking; verify query/doc same embed model |
| Answer ignores context | weak prompt, context not injected | enforce "use ONLY context"; check `{context}` filled |
| Hallucinated facts | low groundedness | rerank, add "say I don't know", measure faithfulness |
| Misses keyword queries | pure dense search | add BM25 hybrid |
| Slow / costly | huge `k`, no caching | retrieve-then-rerank; cache embeddings |
| Stale answers | index not refreshed | re-ingest / incremental updates |

Full tables → [common-pitfalls](../troubleshooting/common-pitfalls.md).

---

## 🎯 Key Takeaways
- Ingestion = **load → split → embed → store**; chunking is the top knob.
- Tune retrieval via `search_type` + `search_kwargs`; **retrieve wide → rerank → keep few**.
- Reach for hybrid/rerank/multi-query/parent-doc when basic retrieval underperforms.
- **Evaluate retrieval and generation separately**; faithfulness catches hallucination.

## 🔗 Related Topics
- [langchain-cheatsheet](./langchain-cheatsheet.md) · [lcel-cheatsheet](./lcel-cheatsheet.md) · [agents-cheatsheet](./agents-cheatsheet.md)
- [02-rag](../02-rag/) · [10-observability-and-evaluation](../10-observability-and-evaluation/)
