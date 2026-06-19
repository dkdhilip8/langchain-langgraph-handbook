# Document Loaders

> **Level:** 🟢 Beginner
> **Section:** 02-rag · **Prerequisites:** [RAG overview](./README.md), [01 · Embeddings](./01-embeddings.md)
> **You'll be able to:** load content from PDFs, web pages, CSVs, Markdown, code, and SaaS sources into a uniform `Document` shape, choose `.load` vs `.lazy_load`, attach metadata that powers filtering and citations, and dodge the classic ingestion bugs (encoding, OCR, tables).

## 📌 What You'll Learn
- The **`Document`** schema — `page_content` + `metadata` — and why it's the universal currency of RAG.
- The landscape of **loaders** (PDF, web, CSV, Markdown, code, Notion, and many more) and how they normalize messy sources.
- **`.load()` vs `.lazy_load()`** (and async) — when eager vs streaming matters.
- How to build **good metadata** so you get filtering, freshness, and citations for free.
- Common **ingestion problems**: encoding, scanned PDFs (OCR), and tables — and how to handle them.

---

## 🧠 Intuition First (Why This Exists)

Your knowledge lives in a hundred incompatible formats: PDFs, Confluence pages, a CSV export, Markdown docs in a repo, Notion databases, Slack threads, S3 buckets. Each has its own library, quirks, and failure modes. If every downstream RAG component had to understand every format, the system would be unbuildable.

**Document loaders solve this with a single normalization step: whatever the source, the output is always a list of `Document` objects.** A `Document` is just *text* (`page_content`) plus a *dictionary of metadata* (`metadata`). Once your content is in this shape, the rest of the pipeline — splitters, embeddings, vector stores, retrievers — neither knows nor cares whether it started life as a PDF or a tweet.

> 🧠 **Analogy — the mailroom.** Imagine a company receiving mail as letters, faxes, emails, and packages. The mailroom doesn't forward the raw fax machine to the recipient — it opens everything, extracts the contents, stamps each with metadata (who sent it, when, which department), and puts it in a *standard envelope*. Document loaders are the mailroom of RAG: they open arbitrary sources and emit standardized, labeled `Document`s.

```mermaid
flowchart LR
    subgraph Sources["Many messy sources"]
        PDF["📄 PDF"]
        WEB["🌐 Web page"]
        CSV["📊 CSV"]
        MD["📝 Markdown"]
        NOTION["🗂️ Notion"]
        CODE["💻 Code repo"]
    end
    PDF & WEB & CSV & MD & NOTION & CODE --> L["Document Loaders<br/>(one per source type)"]
    L --> DOC["List of <b>Document</b><br/>page_content + metadata"]
    DOC --> NEXT["→ Splitters → Embeddings → Vector Store"]

    classDef src fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef out fill:#d4f4dd,stroke:#2e7d32,color:#000
    class PDF,WEB,CSV,MD,NOTION,CODE src
    class DOC out
```
*Notice the **fan-in**: dozens of source-specific loaders converge to one output type. This is why you can mix a PDF manual, a website, and a CSV into the same index — they're all just `Document`s by the time they're embedded.*

---

## 🏗️ Mental Model — the `Document`

The entire RAG pipeline is, at heart, a series of transformations on a list of `Document`s. Understanding this one object is understanding RAG's data flow.

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Reset your password from Settings → Security.",   # the text the LLM will see
    metadata={                                                       # everything else about it
        "source": "help/account.pdf",   # where it came from  (citations + dedup)
        "page": 3,                       # location within the source (citations)
        "title": "Account Management",   # human label
        "topic": "auth",                 # for metadata filtering
        "created_at": "2024-11-02",      # for freshness filtering / time-weighting
    },
)
```

```mermaid
flowchart TB
    subgraph DOC["Document"]
        PC["<b>page_content: str</b><br/>the text that gets chunked,<br/>embedded, and shown to the LLM"]
        MD["<b>metadata: dict</b><br/>source · page · title · topic · date · author · url …<br/>used for FILTERING, CITATIONS, FRESHNESS"]
    end

    classDef pc fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef md fill:#fff3cd,stroke:#f57f17,color:#000
    class PC pc
    class MD md
```
*Notice the division of labor: **`page_content` is what gets embedded and read by the model; `metadata` is what you filter, cite, and sort on.** Both flow through the entire pipeline. Garbage in `page_content` → garbage retrieval. Missing metadata → no filtering and no citations.*

> 🧠 **Why metadata is not optional.** A `Document` with great text but empty metadata can be retrieved — but you can't filter it ("only 2024 docs"), can't cite it ("answer is on page 3 of account.pdf"), and can't deduplicate it. In production, **metadata is what turns a search toy into a trustworthy system.**

---

## ⚙️ How It Works

### One interface, two access patterns

Every loader implements the `BaseLoader` interface with two ways to get documents:

```mermaid
flowchart LR
    subgraph load[".load()"]
        L1["Read entire source"] --> L2["Build ALL Documents in memory"]
        L2 --> L3["Return list[Document]"]
    end
    subgraph lazy[".lazy_load()"]
        Z1["Read source incrementally"] --> Z2["yield ONE Document at a time"]
        Z2 --> Z3["Generator (streaming)"]
    end

    classDef e fill:#f8d7da,stroke:#c62828,color:#000
    classDef s fill:#d4f4dd,stroke:#2e7d32,color:#000
    class L1,L2,L3 e
    class Z1,Z2,Z3 s
```
*Notice: `.load()` is eager (simple, fine for small sources); `.lazy_load()` streams one `Document` at a time so you can process a 5,000-page corpus without holding it all in RAM. `aload()`/`alazy_load()` are the async variants.*

- **`.load()`** → returns a full `list[Document]`. Convenient; use for small/medium sources.
- **`.lazy_load()`** → returns a *generator* yielding one `Document` at a time. Memory-friendly; use for large sources and stream straight into splitting/embedding.
- **`.aload()` / `.alazy_load()`** → async versions for I/O-bound concurrency (lots of URLs, API-backed sources).

### Where the metadata comes from

Loaders auto-populate *some* metadata (PDFs add `page`; web loaders add `source` URL and often `title`). You typically **enrich** it with your own fields. The rule: capture metadata at load time, while you still know the source context — recovering it later is painful.

---

## 💻 Code Examples

> Most loaders live in **`langchain_community.document_loaders`**. Many need an extra dependency (noted inline). Install only what you use.

### 1 — PDF (the most common RAG source)

```python
from langchain_community.document_loaders import PyPDFLoader   # pip install pypdf

loader = PyPDFLoader("docs/account-guide.pdf")

# Eager: all pages at once. PyPDFLoader yields one Document PER PAGE, with metadata["page"].
pages = loader.load()
print(len(pages), "pages")
print(pages[2].page_content[:200])
print(pages[2].metadata)   # {'source': 'docs/account-guide.pdf', 'page': 2, ...}

# Memory-friendly streaming for big PDFs:
for page in loader.lazy_load():
    process(page)          # split + embed one page at a time; constant memory
```

> 💡 **PDF loader zoo.** `PyPDFLoader` (fast, per-page, good default). `PyMuPDFLoader` (fastest, rich metadata). `UnstructuredPDFLoader` (best at layout/tables, heavier deps). `PDFPlumberLoader` (great for tables). Pick based on your PDFs — text-heavy → PyPDF; table/layout-heavy → Unstructured/PDFPlumber.

### 2 — Web pages

```python
from langchain_community.document_loaders import WebBaseLoader   # pip install beautifulsoup4

loader = WebBaseLoader(["https://example.com/docs/auth",
                        "https://example.com/docs/billing"])
loader.requests_per_second = 2     # be polite; avoid hammering the site
docs = loader.load()               # one Document per URL; metadata has source + title

# For JS-rendered sites, WebBaseLoader (which fetches raw HTML) won't see client-rendered
# content. Use a browser-based loader instead:
# from langchain_community.document_loaders import PlaywrightURLLoader  # renders JS
```

> 🐛 **Web loaders grab boilerplate too** — nav bars, footers, cookie banners — which pollutes embeddings. Prefer loaders that extract main content, or post-process with `bs4` (`WebBaseLoader(..., bs_kwargs={"parse_only": SoupStrainer("article")})`) to keep only the article body.

### 3 — CSV (one row → one Document, by default)

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="data/faq.csv",
    metadata_columns=["category", "updated_at"],   # promote these columns into metadata
    csv_args={"delimiter": ","},
)
docs = loader.load()
print(docs[0].page_content)   # "question: How do I...\nanswer: Go to..."
print(docs[0].metadata)       # {'source': 'data/faq.csv', 'row': 0, 'category': 'auth', ...}
```
*Each row becomes a `Document`; `metadata_columns` pulls structured columns into `metadata` so you can filter on them later. This is a clean way to turn tabular FAQs/knowledge into RAG.*

### 4 — Markdown and code

```python
# Markdown
from langchain_community.document_loaders import UnstructuredMarkdownLoader
md_docs = UnstructuredMarkdownLoader("README.md").load()

# A whole directory of source files (great for code RAG / repo Q&A)
from langchain_community.document_loaders import DirectoryLoader, TextLoader
repo = DirectoryLoader(
    "src/",
    glob="**/*.py",                               # only Python files
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},          # ⚠️ set encoding explicitly (see pitfalls)
    show_progress=True,
)
code_docs = repo.load()
# Tip: code is best split with a language-aware splitter — see lesson 04.
```

### 5 — SaaS sources (Notion, Confluence, Google Drive, S3, …)

```python
# Notion export (a .zip of Markdown/CSV) — fully local, no API needed
from langchain_community.document_loaders import NotionDirectoryLoader
notion_docs = NotionDirectoryLoader("notion_export/").load()

# Notion via API (live)            → NotionDBLoader(integration_token=..., database_id=...)
# Confluence                       → ConfluenceLoader(url=..., username=..., api_key=...)
# Google Drive                     → GoogleDriveLoader(folder_id=..., credentials_path=...)
# S3 bucket / directory            → S3DirectoryLoader(bucket="my-bucket")
# Slack export                     → SlackDirectoryLoader("slack_export.zip")
```
*There are 150+ community loaders. The pattern is always the same: configure the source, call `.load()`/`.lazy_load()`, get `Document`s. When in doubt, search the [integrations docs](https://python.langchain.com/docs/integrations/document_loaders/).*

### 6 — Enriching metadata at load time (do this!)

```python
import hashlib
from datetime import date

def enrich(docs, *, source_system: str, team: str):
    """Add metadata you'll want for filtering, freshness, citations, and dedup."""
    for d in docs:
        d.metadata["source_system"] = source_system      # e.g. 'confluence'
        d.metadata["team"] = team                         # for access filtering
        d.metadata["ingested_at"] = date.today().isoformat()
        # stable content hash → use as a chunk id later to dedupe / upsert (see lesson 02)
        d.metadata["content_hash"] = hashlib.sha256(d.page_content.encode()).hexdigest()[:16]
    return docs

docs = enrich(PyPDFLoader("docs/account-guide.pdf").load(),
              source_system="help-center", team="support")
```

> ✅ Capture metadata **at ingest**, near the source, where the context is known. Trying to reconstruct "which team owns this?" from chunk text three stages later is a recurring source of pain.

### 7 — Streaming a large corpus straight into the pipeline

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter   # lesson 04
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

def ingest_lazily(loader, vector_store):
    """Constant-memory ingest: load → split → embed, one document at a time."""
    for doc in loader.lazy_load():            # generator, not list — never all in RAM
        chunks = splitter.split_documents([doc])   # metadata is carried onto each chunk
        vector_store.add_documents(chunks)
```
*This is the production ingest shape: `lazy_load` + per-document split + batched add. It scales to corpora far larger than memory.*

---

## 🌍 Real-World Connection

A fintech support team ingests three sources into one Chroma index: a 600-page product PDF (`PyMuPDFLoader`), 1,200 help-center web pages (`WebBaseLoader` with a `SoupStrainer` to strip nav/footer), and a CSV of canned answers (`CSVLoader` with `metadata_columns=["category"]`). Every loaded `Document` is enriched with `source_system`, `team`, and `ingested_at`. Because the metadata is uniform across all three sources, a single retriever can filter by `team` for access control and surface citations like *"Account Guide, p.42"* — even though the underlying formats are completely different. When the PDF had scanned (image) pages, plain extraction returned empty text; they added an OCR fallback (below) to recover them.

---

## ✅ Best Practices
- **Normalize early, enrich early.** Get everything into `Document`s and attach metadata (`source`, `title`, date, owner, url, content hash) at load time.
- **Set encoding explicitly** for text/CSV/code loaders (`encoding="utf-8"`); never rely on the OS default.
- **Use `.lazy_load()`** for large sources and stream into splitting/embedding for constant memory.
- **Strip boilerplate** from web pages before embedding (main-content extraction / `SoupStrainer`).
- **Pick the right PDF loader for your PDFs** — text-heavy vs table/layout-heavy need different tools.
- **Add a `content_hash`** to metadata so you can dedupe and upsert downstream ([lesson 02](./02-vector-stores.md)).
- **Be a polite crawler** — set `requests_per_second`, respect `robots.txt`, identify your bot.

## ❌ Anti-Patterns
- ❌ **Reading files yourself with ad-hoc string parsing** instead of a loader — you'll reinvent encoding handling, page tracking, and metadata, badly.
- ❌ **Loading huge corpora with `.load()`** and OOM-ing the process when `.lazy_load()` would stream.
- ❌ **Embedding raw web HTML** including nav/footer/cookie banners — pollutes the vector space with repeated boilerplate.
- ❌ **Discarding metadata** ("I'll just embed the text") — kills filtering and citations.
- ❌ **Assuming a PDF has extractable text** — scanned PDFs are images and yield empty `page_content` without OCR.
- ❌ **Ignoring tables** — naive extraction flattens a table into unreadable runs of numbers.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `UnicodeDecodeError` on load | Wrong/assumed encoding (e.g., latin-1 file read as utf-8) | Pass `encoding=` explicitly; for `TextLoader` use `autodetect_encoding=True` or detect with `charset-normalizer`. |
| PDF pages load but `page_content` is empty | Scanned/image PDF — no text layer | Run OCR: `UnstructuredPDFLoader(strategy="hi_res")` or `pytesseract`/`RapidOCR`; some loaders accept `extract_images=True`. |
| Tables become gibberish (numbers run together) | Loader flattens 2-D layout to 1-D text | Use a table-aware loader (`PDFPlumberLoader`, `UnstructuredPDFLoader`, or Camelot/Tabula → Markdown tables). |
| Web docs full of menus/footers | Loader grabbed whole HTML | Extract main content (`SoupStrainer`/readability) before embedding. |
| Retrieved chunks have no `source`/`page` to cite | Metadata not captured/enriched at load | Enrich at load time; verify with `print(doc.metadata)`. |
| JS-rendered page returns near-empty text | `WebBaseLoader` fetches raw HTML, not rendered DOM | Use `PlaywrightURLLoader`/`SeleniumURLLoader` to render JS first. |
| Process runs out of memory on big ingest | Eager `.load()` of a massive source | Switch to `.lazy_load()` and stream into the splitter. |
| Same document ingested twice → duplicates | No content hash / id to dedupe | Add `content_hash` metadata; use as id for upsert (see [lesson 02](./02-vector-stores.md)). |

---

## 🛠️ Exercise / Mini-Challenge

1. **Multi-source fan-in.** Load a small PDF (`PyPDFLoader`), a web page (`WebBaseLoader`), and a CSV (`CSVLoader`) into one combined `list[Document]`. Print each document's `metadata` and confirm they share a common shape after you run an `enrich()` pass adding `source_system`. *(Hint: concatenate the three lists, then enrich.)*
2. **Lazy vs eager.** For a multi-page PDF, compare `len(loader.load())` with the count from iterating `loader.lazy_load()`. Confirm they match, and note that the lazy version never built a full list. *(Solution sketch: `sum(1 for _ in loader.lazy_load())`.)*
3. **Encoding trap.** Save a text file as `latin-1` containing `café`, then load it with `TextLoader(..., encoding="utf-8")` and observe the error; fix it by setting the correct encoding (or `autodetect_encoding=True`).

---

## 🎯 Key Takeaways
- A **`Document`** = `page_content` (the text the model reads) + `metadata` (what you filter, cite, and dedupe on); it's the universal currency of the whole RAG pipeline.
- **Loaders normalize** 150+ source types into `Document`s, so downstream stages are source-agnostic (the fan-in).
- Use **`.lazy_load()`** (and async) to stream large corpora with constant memory; `.load()` is fine for small sources.
- **Build rich metadata at load time** — it's what enables filtering, freshness, and citations later.
- Plan for the **messy reality**: explicit encodings, OCR for scanned PDFs, table-aware extraction, and boilerplate stripping for web pages.

## 🔗 Related Topics
- Next: [04 · Text Splitters](./04-text-splitters.md) — cut these `Document`s into retrieval-sized chunks (and carry metadata onto each).
- [02 · Vector Stores](./02-vector-stores.md) — `content_hash` → stable ids for dedup/upsert; metadata → filtering.
- [01 · Embeddings](./01-embeddings.md) — clean `page_content` in means meaningful vectors out.
- [06 · RAG Fundamentals](./06-rag-fundamentals.md) — citations rely on the metadata you capture here.

## 📚 Interview Notes / Further Reading
- **"What's in a LangChain `Document`?"** `page_content: str` (embedded/read by the LLM) and `metadata: dict` (source, page, date, owner — used for filtering, citations, dedup).
- **"`.load()` vs `.lazy_load()`?"** Eager full list vs a generator yielding one `Document` at a time; lazy keeps memory constant for large corpora, plus async `aload`/`alazy_load`.
- **"How do you handle scanned PDFs?"** They have no text layer; run OCR (`UnstructuredPDFLoader(strategy="hi_res")`, `pytesseract`, RapidOCR).
- **"Why is metadata important in RAG?"** It enables metadata filtering (multi-tenancy/freshness), citations, and deduplication — the things that make RAG trustworthy.
- Docs: [LangChain Document Loaders](https://python.langchain.com/docs/concepts/document_loaders/), [integrations list](https://python.langchain.com/docs/integrations/document_loaders/), [`Document` API](https://python.langchain.com/api_reference/core/documents/langchain_core.documents.base.Document.html).
