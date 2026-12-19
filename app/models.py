"""Database tables.

documents  one row per uploaded PDF
chunks     many rows per document: a slice of text + its embedding vector
"""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.database import Base

EMBEDDING_DIM = get_settings().embedding_dimensions


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    # SHA-256 of the file bytes. Unique, so uploading the same PDF twice
    # doesn't create duplicate chunks (and doesn't pay for embeddings twice).
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    page_count: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Deleting a document deletes its chunks. `passive_deletes` lets the
    # database's ON DELETE CASCADE do the work instead of loading every chunk.
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)   # order within the document
    page_number: Mapped[int] = mapped_column(Integer)   # 1-based page, used for citations
    content: Mapped[str] = mapped_column(Text)
    # The embedding: a fixed-length list of floats produced by the embedding model.
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))

    document: Mapped["Document"] = relationship(back_populates="chunks")

    __table_args__ = (
        # HNSW index = fast *approximate* nearest-neighbour search.
        # Without it, Postgres compares the query against every row (exact but slow
        # on big tables). "vector_cosine_ops" matches the cosine distance (<=>)
        # operator used in retrieval.py. m / ef_construction trade build time and
        # memory for recall; these are pgvector's recommended defaults.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
