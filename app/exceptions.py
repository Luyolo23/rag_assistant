"""Custom exceptions.

The service layer raises these; `main.py` translates them into HTTP responses.
That keeps business logic free of web-framework details.
"""


class IngestionError(Exception):
    """The uploaded file could not be processed (bad PDF, no text, ...)."""


class ConfigurationError(Exception):
    """A required setting (e.g. an API key) is missing or invalid."""


class UpstreamServiceError(Exception):
    """An external API (embeddings or LLM) failed."""
