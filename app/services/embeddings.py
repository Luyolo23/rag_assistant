"""Embedding model access.

An embedding turns text into a list of numbers (a vector) so that texts with
similar *meaning* end up close together. That is what makes semantic search work.

Two providers are supported (EMBEDDING_PROVIDER in .env):
  openai  calls the OpenAI embeddings API (needs OPENAI_API_KEY)
  local   runs a small model on your own machine via fastembed (free, no key)
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings
from app.exceptions import ConfigurationError


class LocalEmbeddings(Embeddings):
    """Runs an ONNX embedding model locally with fastembed.

    The model (~130 MB for the default) is downloaded from Hugging Face on first
    use and cached in LOCAL_EMBEDDING_CACHE_DIR, so later runs work offline.
    """

    def __init__(self, model_name: str, cache_dir: str):
        # Imported here so API-only users never load this package.
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # passage_embed applies any prefix the model expects for stored text.
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the prefix the model expects for search queries.
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    """Build the embedding client once and reuse it."""
    s = get_settings()

    if s.embedding_provider == "local":
        return LocalEmbeddings(s.local_embedding_model, s.local_embedding_cache_dir)

    if s.embedding_provider != "openai":
        raise ConfigurationError(
            f"Unknown EMBEDDING_PROVIDER '{s.embedding_provider}'. Use 'openai' or 'local'."
        )

    if not s.openai_api_key:
        raise ConfigurationError(
            "OPENAI_API_KEY is not set. Add it to your .env file, or set "
            "EMBEDDING_PROVIDER=local to use a free local model instead."
        )

    kwargs: dict = {}
    # The text-embedding-3 family can shorten its output; older models can't.
    if s.embedding_model.startswith("text-embedding-3"):
        kwargs["dimensions"] = s.embedding_dimensions
    # Third-party OpenAI-compatible servers don't support OpenAI's token counting.
    if s.openai_base_url:
        kwargs["check_embedding_ctx_length"] = False

    return OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=s.openai_api_key,
        base_url=s.openai_base_url or None,
        **kwargs,
    )
