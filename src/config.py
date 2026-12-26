"""Central settings for Second Brain.

Every pipeline step imports `settings` from here instead of hard-coding
paths, chunk sizes or model names. Any value can be overridden in `.env`
(e.g. CHUNK_SIZE=800) without touching code.
"""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the folder that contains `src/`. Resolving it from this
# file's location means paths work no matter where you run Python from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # unknown keys in .env (e.g. API keys for later) won't crash startup
    )

    # --- Paths ---
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    chats_dir: Path = PROJECT_ROOT / "data" / "chats"  # one file per chat
    chat_file: Path = PROJECT_ROOT / "data" / "chat_history.json"  # the single chat of older versions
    notes_cache_file: Path = PROJECT_ROOT / "data" / "summary_notes.json"

    # --- Uploads ---
    max_upload_mb: int = 10  # keep in step with maxUploadSize in .streamlit/config.toml
    max_chunks_per_file: int = 2000  # a larger file would take too long to embed on a CPU

    # --- Chunking (step 2) ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Embeddings + vector store (steps 3 and 4) ---
    # Served by the local Ollama app. Tested together with the reranking below (see eval/).
    embedding_model: str = "bge-m3"
    ollama_base_url: str = "http://localhost:11434"
    collection_name: str = "second_brain"

    # --- Retrieval (Phase 3) ---
    top_k: int = 6  # how many chunks the retriever returns per question
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"
    hybrid_candidates: int = 20  # chunks taken from each search before merging
    rrf_k: int = 60  # rank fusion constant; higher = less weight on the very top ranks

    # --- Reranking (Phase 4) ---
    rerank: bool = True
    rerank_candidates: int = 20  # chunks the cross-encoder rescores per question
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_revision: str = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"  # exact version, for repeatable results

    # --- Chat memory ---
    memory_max_chars: int = 5000  # recent chat sent with each question (about 1,250 tokens)
    max_context_chunks: int = 8  # most passages sent to the LLM when a follow-up reuses old ones
    small_file_max_chunks: int = 8  # a file this short is given to the LLM whole when a question is about it

    # --- Deep search ---
    deep_max_searches: int = 4  # planned from the question; up to 3 more fill the gaps
    deep_context_tokens: int = 3300  # passages per request; with the reply it must stay under 8,000 a minute
    deep_memory_max_chars: int = 2000

    # --- Briefing: conflicts, dates and links ---
    briefing_file: Path = PROJECT_ROOT / "data" / "briefing.json"
    # A weaker model misses conflicts, and the result is saved. So LLM_MODEL doesn't change these.
    briefing_model: str = "openai/gpt-oss-120b"
    briefing_backup_model: str | None = "openai/gpt-oss-20b"  # only for sorting
    briefing_max_tokens: int = 3000
    facts_part_tokens: int = 1000  # text per request; the facts of a dense text take 4 times as many tokens
    facts_max_tokens: int = 4000  # with the prompt and the text it must stay under 8,000 a minute
    pair_similarity: float = 0.55  # facts less alike than this are never compared
    same_subject: float = 0.75  # facts from two notes this alike in subject always get the strict check
    pairs_per_fact: int = 3  # each request counts: Groq's free limit is 100 a day per model
    max_pairs: int = 160  # most new comparisons in one go, the most alike first

    # --- Whole-document summaries ---
    summary_part_tokens: int = 4500  # text per request; Groq's free limit is 8,000 tokens a minute
    # gpt-oss models can spend the whole reply limit on hidden reasoning. See also adapt_options in llm.py.
    summary_reasoning_effort: str | None = "low"
    summary_max_parts: int = 12  # about 100 pages; longer documents are read only partly

    # --- Generation (Phase 3) ---
    # SecretStr hides the key when printed: str(settings.groq_api_key) -> '**********'
    groq_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str | None = "openai/gpt-oss-20b"  # used when llm_model hits its usage limit
    # Answers questions when both others are at their limit. Weaker, and it can't use the calculator.
    llm_spare_model: str | None = "qwen/qwen3.8-27b"
    llm_temperature: float = 0.0  # 0 = most deterministic, best for factual answers
    code_calculator: bool = True  # lets the model run Python on Groq's servers for calculations
    llm_max_tokens: int = 3000  # stops a runaway answer from using up the whole limit


settings = Settings()
