"""Application settings.

All configuration comes from environment variables (or a local ".env" file),
so the same code runs on your laptop, in Docker, or in the cloud without edits.
Field names map to upper-case variables: `top_k` is read from `TOP_K`.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Read from a .env file if present; ignore variables we don't define.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Database ---
    database_url: str = (
        "postgresql+psycopg://rag_user:rag_password@localhost:5432/rag_db"
    )

    # --- LLM / embedding providers ---
    openai_api_key: str = ""
    openai_base_url: str | None = None   # optional OpenAI-compatible endpoint
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    # Groq speaks the OpenAI API format, so we reuse the OpenAI client with this URL.
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Which service WRITES the answers: "openai", "anthropic" or "groq".
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"

    # Which service CREATES the embeddings: "openai" (API) or "local" (runs on your
    # machine, free, no key). Groq and Anthropic don't offer embeddings.
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"   # used when provider = openai
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"   # used when provider = local
    local_embedding_cache_dir: str = ".cache/fastembed"     # where the model is downloaded
    # Vector size. MUST match the model: 1536 for text-embedding-3-small,
    # 384 for BAAI/bge-small-en-v1.5.
    embedding_dimensions: int = 1536

    # --- RAG tuning ---
    chunk_size: int = 1000       # characters per chunk
    chunk_overlap: int = 200     # characters shared between neighbouring chunks
    top_k: int = 5               # chunks retrieved per question
    min_similarity: float = 0.25  # cosine similarity floor (0 = unrelated, 1 = identical)

    # --- Uploads ---
    max_upload_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    """Create the Settings object once and reuse it everywhere."""
    return Settings()
