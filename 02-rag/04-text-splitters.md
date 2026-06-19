# Text Splitters

> **Level:** 🟢 Beginner → 🟡 Intermediate
> **Section:** 02-rag · **Prerequisites:** [03 · Document Loaders](./03-document-loaders.md), [01 · Embeddings](./01-embeddings.md)
> **You'll be able to:** explain why chunking exists, reason about the chunk-size/overlap trade-off, choose the right splitter (recursive, token-based, Markdown/HTML/code-aware, semantic), preserve metadata across chunks, and connect chunking choices to retrieval quality.

## 📌 What You'll Learn
- **Why we chunk** documents instead of embedding them whole.
- The **chunk-size ↔ overlap** trade-off and how it shapes retrieval.
- The workhorse **`RecursiveCharacterTextSplitter`**, plus **token-based** splitting.
- **Structure-aware** splitters: Markdown, HTML, and code (by language).
- **Semantic chunking**, **metadata preservation**, and how chunking decides whether retrieval succeeds.

---

## 🧠 Intuition First (Why This Exists)

You've loaded a 60-page PDF into `Document`s. Why not just embed each page (or the whole PDF) as-is? Two hard limits force you to cut it up.

1. **Embedding models have a context window.** Feed a model more text than it accepts and it truncates — silently dropping the end. Even within the limit, **one vector for a huge passage is a blurry average** of many topics, so it matches everything weakly and nothing strongly.
2. **Retrieval should return *precise* context.** When the answer is one paragraph, you want to retrieve *that paragraph*, not the whole chapter it lives in. Small, focused chunks let the retriever pinpoint the relevant passage and keep the LLM's prompt tight (cheaper, less distracted).

**Text splitting (chunking) cuts each `Document` into smaller pieces that are big enough to be meaningful but small enough to be precise** — and tries hard not to slice through the middle of a sentence or idea.

> 🧠 **Analogy — indexing a textbook.** You don't index a textbook by "Chapter 3, somewhere." You index it by section and paragraph, so a lookup lands on the exact spot. But if you indexed it letter-by-letter, each entry would be meaningless. Chunking is choosing that sweet-spot granularity: small enough to be specific, large enough to carry a complete thought.

```mermaid
flowchart LR
    D["📄 Document<br/>(long text)"] --> SP["Text Splitter"]
    SP --> C1["Chunk 1<br/>~800 chars"]
    SP --> C2["Chunk 2<br/>~800 chars"]
    SP --> C3["Chunk 3<br/>~800 chars"]
    C1 & C2 & C3 --> E["each → embedded → stored as its own vector"]

    classDef d fill:#cfe8ff,stroke:#1565c0,color:#000
    classDef c fill:#d4f4dd,stroke:#2e7d32,color:#000
    class D d
    class C1,C2,C3 c
```
*Notice: **the chunk — not the document — is the unit of retrieval.** Each chunk gets its own vector and can be returned independently. Your chunking strategy literally defines what the retriever is able to find.*

> 🎯 **The thesis of this lesson:** RAG quality is bottlenecked by retrieval, and retrieval is bottlenecked by chunking. Get chunking wrong and no model, prompt, or vector store can save you. This is the highest-leverage, most-underrated stage.

---

## 🏗️ Mental Model — size vs overlap

Two parameters dominate every splitter: **chunk size** (how big each piece is) and **chunk overlap** (how much consecutive chunks share). They pull in opposite directions.

```mermaid
flowchart TB
    subgraph small["🔹 SMALL chunks (e.g. 256 tokens)"]
        S["✅ precise — pinpoints the exact passage<br/>✅ tight, cheap prompts<br/>❌ may lose surrounding context<br/>❌ an idea spanning chunks gets split"]
    end
    subgraph large["🔸 LARGE chunks (e.g. 2000 tokens)"]
        L["✅ keeps full context / complete ideas<br/>❌ blurry vector (averages many topics)<br/>❌ retrieves irrelevant text alongside the answer<br/>❌ bloats the prompt (cost, distraction)"]
    end

    classDef s fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef l fill:#fff3cd,stroke:#f57f17,color:#000
    class S s
    class L l
```
*Notice: there is no universally "correct" size — it's a dial between **precision** (small) and **context** (large). Start around 500–1000 tokens with 10–20% overlap and tune on your own data.*

**Overlap** exists to heal the cuts. If a key sentence sits exactly at a chunk boundary, neither chunk contains the whole thought. Overlapping consecutive chunks by ~10–20% means boundary-straddling ideas appear *intact* in at least one chunk.

```mermaid
flowchart LR
    subgraph nooverlap["overlap = 0"]
        A1["...the refund window<br/>is 30"] -.cut.- A2["days from the date<br/>of purchase..."]
    end
    subgraph withoverlap["overlap ≈ 15%"]
        B1["...the refund window<br/>is 30 days from"]
        B2["window is 30 days from<br/>the date of purchase..."]
    end
    nooverlap --> BAD["❌ 'refund window is 30 days'<br/>split across two chunks → neither matches well"]
    withoverlap --> GOOD["✅ the full phrase lives intact<br/>in chunk B2"]

    classDef bad fill:#f8d7da,stroke:#c62828,color:#000
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    class BAD bad
    class GOOD good
```
*Notice: overlap is insurance against bad cuts. Too little → ideas get severed; too much → storage/cost balloon and you retrieve near-duplicate chunks. ~10–20% of chunk size is the usual sweet spot.*

---

## ⚙️ How It Works

### Character count vs token count

Splitters measure size in either **characters** or **tokens**. The LLM and embedding model think in *tokens* (≈ ¾ of a word in English), and context limits are in tokens — so **token-based splitting is more accurate** for staying under model limits. Character-based is a fast approximation (roughly 1 token ≈ 4 characters for English). For multilingual or code content, token counting is safer because the chars-per-token ratio varies wildly.

### The recursive strategy (why it's the default)

The naive splitter chops every N characters — which gleefully cuts mid-word. `RecursiveCharacterTextSplitter` is smarter: it tries a **prioritized list of separators**, splitting on the most semantically meaningful boundary that keeps chunks under the size limit.

```mermaid
flowchart TD
    T["Text to split"] --> S1{"Split on<br/>paragraph breaks<br/>(\\n\\n)?"}
    S1 -->|chunks fit| DONE1["✅ keep paragraphs whole"]
    S1 -->|still too big| S2{"Split on<br/>line breaks (\\n)?"}
    S2 -->|chunks fit| DONE2["✅ keep lines whole"]
    S2 -->|still too big| S3{"Split on<br/>sentences (. )?"}
    S3 -->|chunks fit| DONE3["✅ keep sentences whole"]
    S3 -->|still too big| S4["Split on words / chars<br/>(last resort)"]

    classDef ok fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef last fill:#f8d7da,stroke:#c62828,color:#000
    class DONE1,DONE2,DONE3 ok
    class S4 last
```
*Notice the priority: paragraphs → lines → sentences → words → characters. It only descends to a finer (more disruptive) separator when a chunk still exceeds the size limit. This keeps semantic units intact whenever possible — which is exactly why it's the recommended general-purpose splitter.*

---

## 💻 Code Examples

> Splitters live in **`langchain_text_splitters`** (the modern package; the old `langchain.text_splitter` path is deprecated).

### 1 — `RecursiveCharacterTextSplitter` (your default)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # target max size (in characters here)
    chunk_overlap=150,      # ~15% overlap to heal boundary cuts
    length_function=len,    # how "size" is measured (len = characters)
    separators=["\n\n", "\n", ". ", " ", ""],   # priority order (paragraph → … → char)
)

text = open("docs/account-guide.txt", encoding="utf-8").read()
chunks = splitter.split_text(text)              # -> list[str]
print(len(chunks), "chunks; first:", chunks[0][:120])
```

### 2 — Splitting `Document`s (metadata is carried automatically)

In a real pipeline you split `Document`s (from loaders), not bare strings — so each chunk **inherits its parent's metadata**, which is how citations and filtering survive chunking.

```python
from langchain_core.documents import Document

docs = [Document(page_content=text,
                 metadata={"source": "account-guide.pdf", "page": 3, "topic": "auth"})]

chunked = splitter.split_documents(docs)        # -> list[Document]
for c in chunked[:2]:
    print(c.metadata)                           # source/page/topic preserved on EVERY chunk
# {'source': 'account-guide.pdf', 'page': 3, 'topic': 'auth'}  (per chunk)
```
*Notice: `split_documents` copies the parent metadata onto each child chunk. After this, every chunk still knows it came from "account-guide.pdf, page 3" — so a retrieved chunk can be cited.*

### 3 — Token-based splitting (respect the real limit)

```python
# Option A: count tokens with tiktoken (OpenAI-style tokenization)
token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    model_name="text-embedding-3-small",
    chunk_size=512,          # now measured in TOKENS, not characters
    chunk_overlap=64,
)

# Option B: count tokens with a HuggingFace tokenizer (for local/HF embedding models)
from transformers import AutoTokenizer
hf_tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
hf_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    hf_tok, chunk_size=256, chunk_overlap=32,
)
```
*Use token-based splitting when you need to guarantee chunks fit your embedding/LLM context window — especially for multilingual or code content where chars-per-token varies.*

### 4 — Structure-aware: Markdown (split by headers, keep hierarchy in metadata)

Generic splitters ignore document structure. For Markdown, splitting **on headers** keeps each section coherent and stores the heading path in metadata — gold for retrieval and citations.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

md = """# Account Guide
## Passwords
Reset from Settings → Security. Use a unique password.
## Billing
Refunds within 30 days.
"""

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2")],   # capture heading levels into metadata
)
sections = header_splitter.split_text(md)
for s in sections:
    print(s.metadata, "->", s.page_content[:40])
# {'h1': 'Account Guide', 'h2': 'Passwords'} -> Reset from Settings...
# {'h1': 'Account Guide', 'h2': 'Billing'}   -> Refunds within 30 days.

# Sections can still be too long — chain a recursive splitter to enforce a size cap:
final = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60).split_documents(sections)
```
*Notice: the heading path (`h1`/`h2`) lands in metadata. Now a chunk "knows" it's under *Account Guide → Passwords*, which improves both filtering and the citation you show the user.*

### 5 — Structure-aware: HTML and code

```python
# HTML by header (similar idea to Markdown)
from langchain_text_splitters import HTMLHeaderTextSplitter
html_splitter = HTMLHeaderTextSplitter(headers_to_split_on=[("h1", "h1"), ("h2", "h2")])

# Code: split along language syntax (functions/classes), not arbitrary lines
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

py_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,     # also JS, TS, GO, RUST, JAVA, MARKDOWN, HTML, ...
    chunk_size=800, chunk_overlap=0,
)
code = open("src/app.py", encoding="utf-8").read()
code_chunks = py_splitter.split_text(code)   # tries to keep functions/classes intact
```
*For code, language-aware separators (e.g. `\nclass `, `\ndef ` for Python) keep functions and classes whole — far better than slicing a function in half. See [03 · Document Loaders](./03-document-loaders.md) for loading code.*

### 6 — Semantic chunking (split where meaning shifts)

Instead of a fixed size, **semantic chunking** finds *where the topic changes* by embedding sentences and cutting at points of low similarity between neighbors. Chunks become variable-length but topically coherent.

```python
from langchain_experimental.text_splitter import SemanticChunker   # pip install langchain-experimental
from langchain_openai import OpenAIEmbeddings

semantic = SemanticChunker(
    OpenAIEmbeddings(model="text-embedding-3-small"),
    breakpoint_threshold_type="percentile",   # cut where inter-sentence distance spikes
)
sem_chunks = semantic.create_documents([text])
```

```mermaid
flowchart LR
    SENT["Sentences in order"] --> EMB["Embed each sentence"]
    EMB --> CMP["Compare adjacent<br/>similarity"]
    CMP --> BREAK{"Big drop in<br/>similarity?"}
    BREAK -->|yes| CUT["✂️ chunk boundary<br/>(topic changed)"]
    BREAK -->|no| KEEP["keep in same chunk"]

    classDef e fill:#cfe8ff,stroke:#1565c0,color:#000
    class EMB,CMP e
```
*Notice: semantic chunking cuts at **topic shifts**, not at character counts — chunks align with ideas. The cost: it embeds the source twice (once to chunk, once to index) and is slower. Worth it for heterogeneous prose; overkill for uniform docs where recursive splitting suffices.*

### 7 — How chunking changes retrieval (the whole point)

```python
# Toy A/B: same corpus, two chunk sizes, observe what gets retrieved.
from langchain_chroma import Chroma
emb = OpenAIEmbeddings(model="text-embedding-3-small")

for size in (300, 1500):
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=int(size * 0.15))
    store = Chroma.from_documents(sp.split_documents(docs), emb,
                                  collection_name=f"chunk_{size}")
    hits = store.similarity_search("how long is the refund window?", k=2)
    print(f"\n--- chunk_size={size} ---")
    for h in hits:
        print(h.page_content[:90])
# Small chunks → a tight snippet that's exactly the refund sentence.
# Large chunks → the refund sentence buried in a paragraph about billing policy.
```
*This A/B is the habit to build: **always evaluate chunking against real queries.** The "best" size is empirical, not theoretical.*

---

## 🌍 Real-World Connection

A docs-search team initially embedded each web page as a single chunk; answers were vague because every vector averaged a whole page. They switched to `MarkdownHeaderTextSplitter` (their docs are Markdown) to split by section, chained a `RecursiveCharacterTextSplitter` with `chunk_size=700, overlap=100` to cap section length, and stored the `h1/h2` heading path in metadata. Retrieval precision jumped, and they could now cite *"Billing → Refunds"* directly. For their API-reference pages (dense tables and code) they added language-aware code splitting so endpoints stayed intact. The model and vector store never changed — **the chunking change alone** moved their eval scores the most.

---

## ✅ Best Practices
- **Default to `RecursiveCharacterTextSplitter`**; reach for structure-aware splitters when the source has structure (Markdown/HTML/code).
- **Start at ~500–1000 tokens with 10–20% overlap**, then tune empirically on your own queries.
- **Use token-based splitting** when you must respect a model's context window (and for multilingual/code).
- **Split `Document`s, not strings** (`split_documents`) so metadata propagates to every chunk.
- **Match chunk size to content**: short FAQs → small chunks; narrative/legal prose → larger chunks; code → language-aware.
- **Enrich chunk metadata** with section/heading path and a chunk index — better filtering and citations.
- **A/B test chunking against an eval set.** Treat chunk size/overlap/splitter as tunable hyperparameters.

## ❌ Anti-Patterns
- ❌ **Splitting on a fixed character count with no separators** — cuts mid-word/mid-sentence and wrecks embeddings.
- ❌ **Giant chunks "to keep all the context"** — blurry vectors, bloated prompts, worse precision.
- ❌ **Tiny chunks with zero overlap** — severs ideas across boundaries; key phrases match nothing.
- ❌ **Splitting bare strings and losing metadata** — no citations, no filtering downstream.
- ❌ **Using semantic chunking everywhere** — slow and costly; reserve it for genuinely heterogeneous prose.
- ❌ **Re-using one chunk size across very different sources** (tweets vs contracts) — one size does not fit all.

## 🐛 Common Pitfalls & Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Retrieved chunks are mid-sentence fragments | Fixed-size char splitting, no separators | Use `RecursiveCharacterTextSplitter` with sensible `separators`. |
| Answers vague / "averaged" | Chunks too large → blurry vectors | Reduce `chunk_size`; consider structure-aware splitting. |
| Key fact split across two chunks, retrieved neither | `chunk_overlap` too small (or 0) | Add ~10–20% overlap so boundary ideas stay intact. |
| Embedding API truncates input / errors on size | Char-based size exceeds the model's *token* limit | Use token-based splitter (`from_tiktoken_encoder` / `from_huggingface_tokenizer`). |
| Code functions cut in half | Generic splitter ignores syntax | `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, ...)`. |
| No section/page info to cite in answers | Split strings instead of `Document`s | Use `split_documents`; capture heading path with header splitters. |
| Storage/cost ballooned, many near-duplicate hits | Overlap too high (e.g. 50%) | Lower overlap toward 10–20%. |
| Markdown tables/headers mangled | Generic splitter ignores structure | `MarkdownHeaderTextSplitter` (then a recursive pass for size). |

---

## 🛠️ Exercise / Mini-Challenge

1. **Tune the dial.** Take one long document and split it at `(chunk_size, overlap)` of `(256, 0)`, `(256, 64)`, and `(1500, 200)`. For a fixed query, print the top-2 retrieved chunks for each setting and write one sentence on which felt most precise and why. *(Hint: reuse the A/B example in §7.)*
2. **Keep the structure.** Split a Markdown file with `MarkdownHeaderTextSplitter`, then chain a `RecursiveCharacterTextSplitter(chunk_size=400)`. Confirm each final chunk still carries its `h1`/`h2` metadata. *(Solution sketch: inspect `chunk.metadata` after the second pass.)*
3. **Tokens vs chars.** Build a char-based splitter at `chunk_size=2000` and a token-based one at `chunk_size=512` tokens over the same text. Count tokens per chunk (with `tiktoken`) and verify the token-based splitter's chunks reliably fit a 512-token budget while the char-based ones overflow.

---

## 🎯 Key Takeaways
- We chunk because of **context limits** and because **the chunk is the unit of retrieval** — granularity decides what the retriever can find.
- **Size vs overlap** is a precision-vs-context dial: ~500–1000 tokens, 10–20% overlap is a solid start, then tune on real queries.
- **`RecursiveCharacterTextSplitter`** (separator-aware) is the default; use **token-based** to respect model limits.
- **Structure-aware** (Markdown/HTML/code) and **semantic** splitters keep chunks coherent — and structure-aware splitting also enriches metadata.
- **Split `Document`s** so metadata (and thus citations/filters) survives, and **A/B test** chunking as a real hyperparameter.

## 🔗 Related Topics
- Previous: [03 · Document Loaders](./03-document-loaders.md) — produces the `Document`s you split (and the metadata you preserve).
- Next: [05 · Retrievers](./05-retrievers.md) — `ParentDocumentRetriever` decouples small *search* chunks from larger *returned* chunks, a direct answer to the size trade-off.
- [01 · Embeddings](./01-embeddings.md) — chunk quality determines vector quality.
- [07 · Advanced RAG](./07-advanced-rag.md) — when chunking can't fully solve precision, add reranking.
- [06 · RAG Fundamentals](./06-rag-fundamentals.md) — chunks feed the assembled RAG chain.

## 📚 Interview Notes / Further Reading
- **"Why chunk at all?"** Context-window limits and retrieval precision: one vector per huge passage is a blurry average; the chunk is the retrieval unit, so granularity controls what can be found.
- **"Chunk size vs overlap trade-off?"** Smaller = more precise but loses context and can sever ideas; larger = more context but blurrier vectors and bloated prompts. Overlap (~10–20%) heals boundary cuts.
- **"Why `RecursiveCharacterTextSplitter`?"** It splits on a priority of semantic separators (paragraph→line→sentence→word→char), keeping units intact until size forces a finer cut.
- **"What is semantic chunking?"** Cut where adjacent-sentence embedding similarity drops (topic shift), yielding topically coherent variable-length chunks — at extra embedding cost.
- **"How does chunking affect retrieval?"** Directly — it defines the candidate units; poor chunking caps recall/precision no matter the model or store.
- Docs: [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/), [how-to: recursively split text](https://python.langchain.com/docs/how_to/recursive_text_splitter/), [SemanticChunker](https://python.langchain.com/docs/how_to/semantic-chunker/).
