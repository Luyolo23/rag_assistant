"""Chat model access.

The rest of the app only needs "something that takes a prompt and returns text".
LangChain gives OpenAI, Anthropic and Groq models the same interface, so switching
provider is a one-line change in .env (LLM_PROVIDER).
"""

from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings
from app.exceptions import ConfigurationError


@lru_cache
def get_chat_model() -> BaseChatModel:
    s = get_settings()

    if s.llm_provider == "anthropic":
        if not s.anthropic_api_key:
            raise ConfigurationError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
        # Imported here so OpenAI-only users never load this package.
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=s.llm_model,
            api_key=s.anthropic_api_key,
            temperature=0,     # factual Q&A: we want consistent, not creative, answers
            max_tokens=1024,
        )

    if s.llm_provider == "groq":
        if not s.groq_api_key:
            raise ConfigurationError("LLM_PROVIDER=groq but GROQ_API_KEY is not set.")
        from langchain_openai import ChatOpenAI

        # Groq is OpenAI-compatible: same client, different address and key.
        return ChatOpenAI(
            model=s.llm_model,
            api_key=s.groq_api_key,
            base_url=s.groq_base_url,
            temperature=0,
        )

    if s.llm_provider == "openai":
        if not s.openai_api_key:
            raise ConfigurationError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=s.llm_model,
            api_key=s.openai_api_key,
            base_url=s.openai_base_url or None,
            temperature=0,
        )

    raise ConfigurationError(
        f"Unknown LLM_PROVIDER '{s.llm_provider}'. Use 'openai', 'anthropic' or 'groq'."
    )
