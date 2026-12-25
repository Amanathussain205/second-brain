# Second Brain

**Chat with your own documents, and check the source behind every answer.**

Second Brain is a personal knowledge assistant built with advanced Retrieval-Augmented Generation (RAG).
Add your notes, PDFs or Word files and ask questions in plain language.
Answers are grounded in your own documents, with numbered citations back to the exact file and section or page.

**Highlights**

- **Hybrid search and reranking:** vector search and BM25, merged with Reciprocal Rank Fusion, then reordered by a cross-encoder.
- **Measured improvement:** the right section ranks first for **88%** of test questions, up from **67%** with vector search alone (24 questions, see [Evaluation](#evaluation)).
- **Checked citations:** any citation to a source that doesn't exist is removed in code.
- **More than Q&A:** chat memory, whole-document summaries, calculations and charts.

> **Status:** in active development, and runs locally. Ingestion, hybrid search, reranking, cited answers and the chat page all work.
> Query rewriting, a FastAPI backend and RAGAS evaluation are next. See the [roadmap](#roadmap).

---

## Example

```
> python -m src.generation.rag "How does BM25 differ from semantic search?"

BM25 is a lexical (keyword-based) ranking method that scores documents by how often
the query terms appear ... Semantic search, on the other hand, embeds the query and
documents into a vector space ... [1][2]

Sources:
  [1] 02_Advanced_Retrieval_Techniques.md > 2. BM25 keyword retrieval
  [2] 02_Advanced_Retrieval_Techniques.md > 1. Why basic semantic retrieval is not always enough
  ...
```

If the answer isn't in your notes, it says so instead of guessing:

```
> python -m src.generation.rag "What is the capital of France?"

I couldn't find this in your notes.
```

---

## Features (so far)

- **Document ingestion**
  - Loads Markdown, text, PDF and Word files.
  - Splits by headings where the file has them, then by size.
  - Embeds each chunk locally.
  - Stores everything in a persistent vector database.
- **Idempotent indexing**
  - Every chunk has a stable ID, and each file's old chunks are replaced on re-index.
  - Re-running never duplicates chunks or leaves stale ones behind.
- **Hybrid search**
  - Combines vector search (meaning) with BM25 (exact words) using Reciprocal Rank Fusion.
  - Switch back to vector-only with `RETRIEVAL_MODE=vector` in `.env`.
- **Cross-encoder reranking**
  - Rereads the top candidates together with the question and reorders them.
  - Runs on the CPU through ONNX Runtime, without PyTorch. Turn it off with `RERANK=false`.
- **Grounded answers**
  - The LLM is restricted to the retrieved sources and must cite them as `[n]`.
  - Citations are checked in code, and any that point to a source that doesn't exist are removed.
  - It falls back to "I couldn't find this in your notes" when the sources don't cover the question.
- **Prompt-injection guard**
  - Retrieved text is treated as data, never as instructions.
- **Measured retrieval quality**
  - A fixed set of 24 questions, each labelled with the sections that answer it.
  - Every run saves its scores together with the settings that produced them.
- **Collections**
  - Group documents, e.g. "University" or "Work", and ask about one group only.
  - The limit applies inside both searches, before ranking, and also to summaries and chat memory.
- **Memory**
  - Follow-ups like "explain that more" or "now as a scatter plot" use the recent chat and the passages behind the last answer.
  - The chat is saved on your computer in `data/chat_history.json`, so it survives a restart. "Clear chat" deletes it.
- **Harder questions**
  - Combines and compares passages, does calculations, and questions wrong assumptions.
  - Conclusions that aren't stated in the notes are marked "My reasoning".
- **Planning and calculations**
  - Combines facts from a document with what you type, e.g. "what grades do I need for a final CGPA of 3.4?", and states its assumptions.
- **Whole-document summaries**
  - "Summarize my thesis" or "summarize all my notes" reads the whole text, not only the best-matching passages.
  - Long documents are read in parts within Groq's free limits. Up to about 100 pages are read in full. Beyond that, the answer says how much was read.
- **Charts**
  - The LLM supplies the numbers as checked JSON, and the app draws a bar, line or scatter chart.
- **Chat page**
  - Ask questions in the browser, and open each cited source to read the exact passage.
  - Upload, replace and remove notes from the sidebar.
  - PDF answers cite the page number. Scanned PDFs aren't supported, because their pages are images.
- **Central configuration**
  - Every tunable value (chunk size, `top_k`, models, paths) lives in one typed settings object.
  - Any value can be overridden from `.env`.

## Architecture

```
Ingestion:   .md / .txt / .pdf / .docx ─► load ─► split (headers → size) ─► embed (Ollama) ─► Chroma (on disk)

Query:       question ─► vector search + BM25 ─► rank fusion ─► rerank ─► top-k chunks ─► grounded prompt ─► LLM (Groq) ─► answer + sources
```

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit chat page |
| `src/config.py` | Typed settings (pydantic-settings), read from `.env` |
| `src/ingestion/loader.py` | Files → LangChain `Document`s with source metadata |
| `src/ingestion/docx_reader.py` | Word files → Markdown text, with headings and tables |
| `src/ingestion/splitter.py` | Markdown header split, then recursive size split |
| `src/ingestion/embedder.py` | Embedding model factory (Ollama `nomic-embed-text`) |
| `src/ingestion/store.py` | Chroma collection with idempotent per-file indexing |
| `src/ingestion/documents.py` | Checks, adds, moves and removes single documents, and groups them into collections |
| `src/retrieval/retriever.py` | Returns the retriever chosen in settings, and limits it to a collection |
| `src/retrieval/hybrid.py` | BM25 index, rank fusion and the hybrid retriever |
| `src/retrieval/reranker.py` | Cross-encoder that reorders the candidates |
| `src/generation/rag.py` | Grounded prompt, LLM call, answer with citations |
| `src/generation/summary.py` | Reads whole documents for summaries |
| `src/generation/llm.py` | Creates the chat models and handles usage limits |
| `src/generation/memory.py` | Picks the recent chat and passages a follow-up needs |
| `src/generation/chat_store.py` | Saves and loads the chat |
| `src/generation/charts.py` | Checks chart data from the LLM |
| `src/generation/citations.py` | Checks citations against the real sources |
| `eval/evaluate_retrieval.py` | Scores retrieval on the test set (hit rate, recall, MRR) |

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.12 | |
| RAG framework | LangChain (`langchain-core`) | Standard interfaces for documents, retrievers, and chains |
| Embeddings | Ollama + `nomic-embed-text` (768-dim) | Runs locally on CPU, reads about 8k tokens |
| Vector store | Chroma (cosine distance) | Lightweight, persistent, no server needed |
| Keyword search | `bm25s` | Small, maintained, needs only NumPy |
| Reranking | `ms-marco-MiniLM-L-6-v2` on ONNX Runtime | 91 MB, runs on CPU without PyTorch |
| LLM | Groq API: `openai/gpt-oss-120b`, with `openai/gpt-oss-20b` as backup | Fast hosted inference. The backup answers when the main model hits its usage limit |
| Frontend | Streamlit | A chat page in plain Python |
| PDF reading | `pypdf` | Small, pure Python |
| Word reading | Python standard library | A `.docx` is zipped XML, so no package is needed |
| Config | pydantic-settings | Typed, validated, `.env`-driven |

Planned: FastAPI, PostgreSQL, RAGAS evaluation.

---

## Getting started

### Prerequisites
- Python 3.12
- [Ollama](https://ollama.com) installed and running, with the embedding model pulled:
  ```
  ollama pull nomic-embed-text
  ```
- A free [Groq API key](https://console.groq.com/keys)

### Install (Windows / PowerShell)
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure
Create a `.env` file in the project root:
```
GROQ_API_KEY=your_key_here
```
Any setting in `src/config.py` can be overridden the same way, for example `CHUNK_SIZE=800`, `TOP_K=8`, or `LLM_MODEL=openai/gpt-oss-20b`.
`.env` is git-ignored. Never commit it.

The first question also downloads the 91 MB reranking model from Hugging Face.

### Use
1. Put your `.md`, `.txt`, `.pdf` or `.docx` files in `data/raw/`.
2. Build or refresh the index. It's safe to re-run:
   ```
   python -m src.ingestion.store
   ```
3. Open the chat page, then go to http://localhost:8501 if it doesn't open by itself:
   ```
   python -m streamlit run app.py
   ```
   Or ask from the terminal:
   ```
   python -m src.generation.rag "your question here"
   ```

You can also add notes from the chat page, which indexes them straight away. Removed notes move to `data/removed/`.

The chat page has no login, so it only accepts connections from your own computer.

Run every module with `python -m ...` from the project root. Running a file by its path breaks the `src` imports.

Run the tests with `python -m unittest discover -s tests -t .`

---

## Evaluation

```
python -m eval.evaluate_retrieval my-label
```

| Retrieval setup | hit@1 | hit@4 | hit@8 | recall@4 | MRR |
|---|---|---|---|---|---|
| Vector search only (baseline) | 0.667 | 0.917 | 1.000 | 0.896 | 0.782 |
| Hybrid: vector + BM25 | 0.708 | 1.000 | 1.000 | 0.931 | 0.837 |
| Hybrid + reranking, 10 candidates (current default) | 0.875 | 1.000 | 1.000 | 0.931 | 0.931 |
| Hybrid + reranking, 20 candidates | 0.875 | 1.000 | 1.000 | 0.951 | 0.931 |
| Vector + reranking, 20 candidates | 0.875 | 1.000 | 1.000 | 0.951 | 0.931 |

On a CPU, reranking adds about 0.4 seconds per question for 10 candidates and 0.9 seconds for 20. Hybrid search alone takes about 0.07 seconds.

- **hit@k:** share of questions with at least one correct section in the top k results.
- **recall@k:** share of each question's correct sections found in the top k, averaged.
- **MRR:** how high the first correct section ranks (1.0 means always first).

The test set is small (24 questions over 3 documents), so one question moves hit@k by about 4 points. Treat small differences as noise.
The questions are written for the author's own notes, which are not published. To evaluate your own documents, edit `eval/retrieval_testset.json`.

**Harder questions:** `python -m eval.run_hard_questions my-label` answers 10 multi-part, comparison and calculation questions, and saves the answers next to the points each should cover. They are judged by reading, not by a score.

---

## Project structure

```
Second Brain/
├── data/
│   ├── raw/              # your documents (git-ignored)
│   └── chroma/           # vector store, rebuilt by ingestion (git-ignored)
├── src/
│   ├── config.py
│   ├── ingestion/        # loader, splitter, embedder, store
│   ├── retrieval/        # retriever, hybrid search, reranker
│   └── generation/       # RAG answer generation
├── eval/
│   ├── retrieval_testset.json   # questions and their correct sections
│   ├── evaluate_retrieval.py
│   ├── hard_testset.json        # tricky questions and the points to cover
│   ├── run_hard_questions.py
│   └── results/                 # one JSON file per run
├── tests/
├── app.py                # Streamlit chat page
├── .streamlit/config.toml
├── requirements.txt      # pinned versions
└── .env                  # secrets and overrides (git-ignored)
```

## Roadmap

- [x] Phase 1: Foundation (project structure, configuration)
- [x] Phase 2: Document ingestion (load, split, embed, store)
- [x] Phase 3: Basic RAG pipeline (retrieve, grounded prompt, LLM, citations)
- [ ] Phase 4: Advanced retrieval (in progress)
  - [x] Retrieval test set and baseline
  - [x] BM25 and hybrid search
  - [x] Cross-encoder reranking
  - [ ] MMR, query rewriting
- [ ] Phase 5: FastAPI backend and PostgreSQL document management
- [ ] Phase 6: Streamlit frontend (in progress)
  - [x] Chat page with sources
  - [x] Upload and remove `.md`, `.txt`, `.pdf` and `.docx` files
  - [x] Collections
- [ ] Phase 7: Answer evaluation with RAGAS (faithfulness, answer relevancy)
- [ ] Phase 8: Hardening and deployment readiness

Out of scope for this project: agents, LangGraph, and multi-agent orchestration.
