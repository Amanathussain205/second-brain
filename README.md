# Second Brain

**Chat with your own documents, and check the source behind every answer.**

Second Brain is a personal knowledge assistant built with advanced Retrieval-Augmented Generation (RAG).
Add your notes, PDFs or Word files and ask questions in plain language.
Answers are grounded in your own documents, with numbered citations back to the exact file and section or page.

**Highlights**

- **Hybrid search and reranking:** vector search and BM25, merged with Reciprocal Rank Fusion, then refined by a cross-encoder.
- **It speaks first:** a briefing shows where your notes contradict each other, which dates are coming up, which notes solve each other's problems, and what changed in a new version. Every alert shows its proof from both files.
- **Deep search:** plans several searches for a hard question, checks what is missing and searches again.
- **See the proof:** every PDF citation opens the real page with the exact sentence or table row highlighted.
- **Checked maths:** the LLM writes Python for calculations, and the code and its result are shown.
- **Measured improvement:** the right section ranks first for **92%** of test questions, up from **67%** with vector search alone (24 questions, see [Evaluation](#evaluation)).
- **Checked citations:** any citation to a source that doesn't exist is removed in code.
- **More than Q&A:** live streaming answers, chat memory, whole-document summaries and charts.
- **Multilingual:** ask in Urdu or Roman Urdu about English notes, and get the answer in your language.

Curious how it works inside? Read [How Second Brain works under the hood](docs/HOW_IT_WORKS.md).

> **Status:** in active development, and runs locally. Ingestion, hybrid search, reranking, cited answers and the chat page all work.
> A FastAPI backend and RAGAS evaluation are next. See the [roadmap](#roadmap).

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
  - Rereads the top candidates, with their titles, together with the question.
  - Its ranking is merged with the ranking by meaning, so one bad judgement can't decide.
  - Runs on the CPU through ONNX Runtime, without PyTorch. Turn it off with `RERANK=false`.
- **Briefing** (the start page)
  - Reads every note once and stores its facts, each with the exact words that prove it.
  - Conflicts pass three filters: embeddings, a sorting step, and a strict check that needs proof from both notes.
  - Dates and version changes are worked out in code, without an LLM.
  - First run on 12 unseen test documents: 5 of 5 planted conflicts found, with 2 false alarms in 7 alerts.
  - After you replace a file, it lists the saved answers that relied on the old text.
- **Deep search** (a switch in the sidebar)
  - Splits a question into 2 to 4 searches, merges the results fairly, checks for gaps and searches once more.
  - The steps are fixed in code, so it always takes about 3 LLM requests. The answer lists every search it ran.
- **Live answers**
  - Text appears while it is written, and the page shows each step before that.
- **Highlighted PDF pages**
  - "Show page" draws the real page and marks only the sentence or table row that proves the answer.
  - The LLM names the proof, and code checks that those words are really in the source before marking them.
- **Checked calculations**
  - The LLM writes Python, which runs in Groq's sandbox. Turn it off with `CODE_CALCULATOR=false`.
- **Safe model changes**
  - Each embedding model has its own index. After a change, the app re-indexes your notes at the next start and can continue after an interruption.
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
- **Chats**
  - Every launch starts a new chat. Older ones are under "Earlier chats" and can be continued.
  - Chats are saved on your computer in `data/chats/`. "Delete this chat" removes one for good.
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

Deep search: question ─► plan 2-4 searches ─► run each query ─► merge ─► check for gaps ─► search again ─► answer
```

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit chat page |
| `src/config.py` | Typed settings (pydantic-settings), read from `.env` |
| `src/ingestion/loader.py` | Files → LangChain `Document`s with source metadata |
| `src/ingestion/docx_reader.py` | Word files → Markdown text, with headings and tables |
| `src/ingestion/splitter.py` | Markdown header split, then recursive size split |
| `src/ingestion/embedder.py` | Embedding model factory (Ollama `bge-m3`) |
| `src/ingestion/store.py` | Chroma collection with idempotent per-file indexing, and upgrades to a new embedding model |
| `src/ingestion/pdf_view.py` | Draws a PDF page with the exact proof highlighted |
| `src/ingestion/documents.py` | Checks, adds, moves and removes single documents, and groups them into collections |
| `src/retrieval/retriever.py` | Returns the retriever chosen in settings, and limits it to a collection |
| `src/retrieval/hybrid.py` | BM25 index, rank fusion and the hybrid retriever |
| `src/retrieval/reranker.py` | Cross-encoder that refines the ranking |
| `src/generation/rag.py` | Grounded prompt, LLM call, answer with citations |
| `src/briefing/facts.py` | Reads the facts of a document and checks each one against its text |
| `src/briefing/compare.py` | Finds conflicts and links between facts, and upcoming dates |
| `src/briefing/changes.py` | Compares two versions of a file, and finds outdated answers |
| `src/briefing/briefing.py` | Saves what was read and found, so each note is read once |
| `src/briefing/view.py` | The briefing on the start page |
| `src/generation/deep.py` | Deep search: plan, search, check for gaps, search again |
| `src/generation/evidence.py` | Finds and checks the exact words that prove an answer |
| `src/textmatch.py` | Finds a quote in a text and widens it to the full sentence or row |
| `src/generation/events.py` | Reports progress and live text to the page |
| `src/generation/summary.py` | Reads whole documents for summaries |
| `src/generation/llm.py` | Creates the chat models, streams answers, runs calculations and handles usage limits |
| `src/generation/memory.py` | Picks the recent chat and passages a follow-up needs |
| `src/generation/chat_store.py` | Saves and loads the chat |
| `src/generation/charts.py` | Checks chart data from the LLM |
| `src/generation/citations.py` | Checks citations against the real sources |
| `eval/evaluate_retrieval.py` | Scores retrieval on the test set (hit rate, recall, MRR) |
| `eval/evaluate_highlights.py` | Checks that exactly the right words are highlighted |
| `eval/evaluate_briefing.py` | Plants conflicts in made-up documents and counts hits and false alarms |
| `eval/compare_embeddings.py` | Compares embedding models on 45 harder questions |

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.12 | |
| RAG framework | LangChain (`langchain-core`) | Standard interfaces for documents, retrievers, and chains |
| Embeddings | Ollama + `bge-m3` (1024-dim) | Runs locally on CPU, multilingual, best in the comparison below |
| Vector store | Chroma (cosine distance) | Lightweight, persistent, no server needed |
| Keyword search | `bm25s` | Small, maintained, needs only NumPy |
| Reranking | `ms-marco-MiniLM-L-6-v2` on ONNX Runtime | 91 MB, runs on CPU without PyTorch |
| LLM | Groq API: `openai/gpt-oss-120b`, with `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` as backups | Fast hosted inference. The next model answers when one hits its usage limit |
| Frontend | Streamlit | A chat page in plain Python |
| PDF reading | `pypdf` | Small, pure Python |
| PDF pages as images | `pypdfium2` | The PDF engine of Chrome, with a permissive licence |
| Word reading | Python standard library | A `.docx` is zipped XML, so no package is needed |
| Config | pydantic-settings | Typed, validated, `.env`-driven |

Planned: FastAPI, PostgreSQL, RAGAS evaluation.

---

## Getting started

### Prerequisites
- Python 3.12
- [Ollama](https://ollama.com) installed and running, with the embedding model pulled:
  ```
  ollama pull bge-m3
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
| Hybrid + reranking, 10 candidates | 0.875 | 1.000 | 1.000 | 0.931 | 0.931 |
| Hybrid + reranking, 20 candidates | 0.875 | 1.000 | 1.000 | 0.951 | 0.931 |
| Vector + reranking, 20 candidates | 0.875 | 1.000 | 1.000 | 0.951 | 0.931 |
| **`bge-m3`, hybrid, reranking merged with vector ranking (current default)** | **0.917** | **1.000** | **1.000** | **0.951** | **0.958** |

The rows above the last one use `nomic-embed-text`.
A search takes about 2 seconds on a laptop CPU, most of it for reranking.

- **hit@k:** share of questions with at least one correct section in the top k results.
- **recall@k:** share of each question's correct sections found in the top k, averaged.
- **MRR:** how high the first correct section ranks (1.0 means always first).

The test set is small (24 questions over 3 documents), so one question moves hit@k by about 4 points. Treat small differences as noise.
The questions are written for the author's own notes, which are not published. To evaluate your own documents, edit `eval/retrieval_testset.json`.

**Harder search test:** `python -m eval.compare_embeddings WORK_FOLDER bge-m3 nomic-embed-text` uses 45 questions on 9 public package guides: other wordings, exact details, typos, Urdu and Roman Urdu. It needs no private files.

| Setup | hit@1 | hit@6 | MRR |
|---|---|---|---|
| `nomic-embed-text`, reranker decides (before) | 0.378 | 0.711 | 0.494 |
| `qwen3-embedding:0.6b`, reranker decides | 0.378 | 0.733 | 0.505 |
| `bge-m3`, reranker decides | 0.378 | 0.778 | 0.520 |
| **`bge-m3`, rankings merged (current default)** | **0.578** | **0.756** | **0.647** |

The merged ranking was chosen on these 45 questions and then confirmed on the 24 above.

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
│   ├── briefing/         # facts, conflicts, dates and changes
│   └── generation/       # RAG answer generation
├── eval/
│   ├── retrieval_testset.json   # questions and their correct sections
│   ├── evaluate_retrieval.py
│   ├── embedding_testset.json   # 45 harder search questions
│   ├── compare_embeddings.py
│   ├── hard_testset.json        # tricky questions and the points to cover
│   ├── run_hard_questions.py
│   ├── briefing_testset.json    # made-up documents with planted conflicts
│   ├── evaluate_briefing.py
│   └── results/                 # one JSON file per run
├── docs/HOW_IT_WORKS.md  # every feature explained in plain words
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
  - [x] Embedding model comparison
  - [x] Deep search (query decomposition and a gap check)
  - [ ] MMR
- [ ] Phase 5: FastAPI backend and PostgreSQL document management
- [ ] Phase 6: Streamlit frontend (in progress)
  - [x] Chat page with sources
  - [x] Upload and remove `.md`, `.txt`, `.pdf` and `.docx` files
  - [x] Collections
  - [x] Live answers, highlighted PDF pages, visible calculations
  - [x] Briefing: conflicts, coming dates, links and changes
- [ ] Phase 7: Answer evaluation with RAGAS (faithfulness, answer relevancy)
- [ ] Phase 8: Hardening and deployment readiness

Out of scope for this project: agents, LangGraph, and multi-agent orchestration.
