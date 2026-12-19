"""Pydantic models that define the JSON the API accepts and returns."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    # from_attributes lets Pydantic read values straight from an ORM object.
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    page_count: int
    chunk_count: int
    created_at: datetime


class UploadResponse(BaseModel):
    document: DocumentOut
    already_existed: bool   # True if an identical PDF had been uploaded before


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)   # override the default
    # Optional: restrict the search to specific documents.
    document_ids: list[int] | None = None


class Source(BaseModel):
    """One retrieved passage. `ref` matches the [n] markers in the answer."""

    ref: int
    document_id: int
    filename: str
    page: int
    score: float      # cosine similarity, higher = more relevant
    snippet: str      # the start of the passage, for display
    cited: bool       # did the model actually cite this passage?


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
