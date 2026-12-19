"""Tests for provider selection (no network calls, no API keys needed)."""

import pytest
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.exceptions import ConfigurationError
from app.services import embeddings as embeddings_module
from app.services import llm as llm_module


def use_settings(monkeypatch, module, **overrides):
    """Make `module` see a Settings object built from `overrides` only."""
    settings = Settings(_env_file=None, **overrides)
    monkeypatch.setattr(module, "get_settings", lambda: settings)
    # The factories are cached; clear so each test builds a fresh client.
    getattr(module, "get_chat_model", getattr(module, "get_embeddings", None)).cache_clear()


def test_groq_uses_openai_client_pointed_at_groq(monkeypatch):
    use_settings(monkeypatch, llm_module, llm_provider="groq", groq_api_key="gsk_test",
                 llm_model="llama-3.3-70b-versatile")
    model = llm_module.get_chat_model()
    assert isinstance(model, ChatOpenAI)
    assert "api.groq.com" in str(model.openai_api_base)
    assert model.model_name == "llama-3.3-70b-versatile"


def test_groq_without_key_raises(monkeypatch):
    use_settings(monkeypatch, llm_module, llm_provider="groq", groq_api_key="")
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        llm_module.get_chat_model()


def test_unknown_llm_provider_raises(monkeypatch):
    use_settings(monkeypatch, llm_module, llm_provider="nope")
    with pytest.raises(ConfigurationError, match="Unknown LLM_PROVIDER"):
        llm_module.get_chat_model()


def test_openai_embeddings_without_key_suggests_local(monkeypatch):
    use_settings(monkeypatch, embeddings_module, embedding_provider="openai", openai_api_key="")
    with pytest.raises(ConfigurationError, match="EMBEDDING_PROVIDER=local"):
        embeddings_module.get_embeddings()


def test_unknown_embedding_provider_raises(monkeypatch):
    use_settings(monkeypatch, embeddings_module, embedding_provider="nope")
    with pytest.raises(ConfigurationError, match="Unknown EMBEDDING_PROVIDER"):
        embeddings_module.get_embeddings()


def test_local_embedding_provider_needs_no_api_key(monkeypatch):
    """The local provider must not demand any API key. We stub the model so the
    test doesn't download anything."""
    use_settings(monkeypatch, embeddings_module, embedding_provider="local", openai_api_key="")
    monkeypatch.setattr(embeddings_module, "LocalEmbeddings", lambda model, cache: ("stub", model))
    assert embeddings_module.get_embeddings() == ("stub", "BAAI/bge-small-en-v1.5")
