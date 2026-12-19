"""Retrieval: find the chunks most relevant to a question using vector search."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.exceptions import UpstreamServiceError
from app.models import Chunk, Document
from app.services.embeddings import get_embeddings


@dataclass
class RetrievedChunk:
    """A chunk returned by search, with what we need to cite it."""

    chunk_id: int
    document_id: int
    filename: str
    page_number: int
    content: str
    score: float   # cosine similarity: 1.0 = same direction, 0 = unrelated


def retrieve(
    db: Session,
    question: str,
    top_k: int | None = None,
    document_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    """Return up to `top_k` chunks most similar to `question`, best first."""
    settings = get_settings()
    top_k = top_k or settings.top_k

    # Embed the question with the SAME model used for the chunks. Vectors from
    # different models live in different "spaces" and can't be compared.
    try:
        query_vector = get_embeddings().embed_query(question)
    except Exception as exc:
        raise UpstreamServiceError(f"Embedding request failed: {exc}") from exc

    # pgvector's cosine_distance renders as SQL:  embedding <=> :query_vector
    # Distance is 0 for identical direction, so smaller = more similar.
    distance = Chunk.embedding.cosine_distance(query_vector)

    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.filename,
            Chunk.page_number,
            Chunk.content,
            distance.label("distance"),
        )
        .join(Document, Document.id == Chunk.document_id)
        .order_by(distance)   # ORDER BY ... LIMIT lets Postgres use the HNSW index
        .limit(top_k)
    )
    # Note: with an approximate index, filtering can return fewer than top_k rows
    # when the filter is very selective. Fine for this project; see pgvector's
    # docs on "iterative index scans" if you need to tighten this up.
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))

    rows = db.execute(stmt).all()

    results = [
        RetrievedChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            filename=r.filename,
            page_number=r.page_number,
            content=r.content,
            score=1.0 - float(r.distance),   # convert distance to similarity
        )
        for r in rows
    ]
    # Drop weak matches so the LLM isn't fed irrelevant text.
    return [r for r in results if r.score >= settings.min_similarity]
