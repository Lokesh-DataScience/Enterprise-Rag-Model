"""
Central configuration — loaded once, shared everywhere.
All values come from .env or environment variables.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # ── LLM ────────────────────────────────────────────────────
    groq_api_key: str = Field(..., env="GROQ_API_KEY")
    groq_model: str = Field("llama-3.1-8b-instant", env="GROQ_MODEL")

    # ── Database ───────────────────────────────────────────────
    database_url: str = Field(..., env="DATABASE_URL")
    redis_url: str = Field("redis://localhost:6379/0", env="REDIS_URL")

    # ── Embeddings ─────────────────────────────────────────────
    embedding_model: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(384, env="EMBEDDING_DIMENSION")

    # ── Chunking ───────────────────────────────────────────────
    chunk_size: int = Field(400, env="CHUNK_SIZE")
    chunk_overlap: int = Field(80, env="CHUNK_OVERLAP")

    # ── Retrieval ──────────────────────────────────────────────
    top_k: int = Field(5, env="TOP_K")
    hybrid_alpha: float = Field(0.7, env="HYBRID_ALPHA")  # vector weight

    # ── Cache ──────────────────────────────────────────────────
    cache_ttl_seconds: int = Field(3600, env="CACHE_TTL_SECONDS")

    # ── App ────────────────────────────────────────────────────
    app_env: str = Field("development", env="APP_ENV")
    log_level: str = Field("INFO", env="LOG_LEVEL")
    max_file_size_mb: int = Field(50, env="MAX_FILE_SIZE_MB")
    vector_store_path: str = Field("./vector_store", env="VECTOR_STORE_PATH")
    data_path: str = Field("./data", env="DATA_PATH")

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()