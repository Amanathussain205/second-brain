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

    # --- Uploads ---
    max_upload_mb: int = 10  # keep in step with maxUploadSize in .streamlit/config.toml
    max_chunks_per_file: int = 2000  # a larger file would take too long to embed on a CPU

    # --- Chunking (step 2) ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Embeddings + vector store (steps 3 and 4) ---
    embedding_model: str = "nomic-embed-text"  # served by the local Ollama app
    ollama_base_url: str = "http://localhost:11434"
    collection_name: str = "second_brain"

    # --- Retrieval (Phase 3) ---
    top_k: int = 4  # how many chunks the retriever returns per question
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"
    hybrid_candidates: int = 20  # chunks taken from each search before merging
    rrf_k: int = 60  # rank fusion constant; higher = less weight on the very top ranks

    # --- Reranking (Phase 4) ---
    rerank: bool = True
    rerank_candidates: int = 10  # chunks the cross-encoder rescores per question
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_revision: str = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"  # exact version, for repeatable results

    # --- Generation (Phase 3) ---
    # SecretStr hides the key when printed: str(settings.groq_api_key) -> '**********'
    groq_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = 0.0  # 0 = most deterministic, best for factual answers


settings = Settings()
