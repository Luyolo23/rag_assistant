"""Database connection setup (SQLAlchemy 2.0 + PostgreSQL)."""

from collections.abc import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

settings = get_settings()

# The engine manages a pool of connections. `pool_pre_ping` checks a connection
# is still alive before using it, which avoids errors after the DB restarts.
engine = create_engine(settings.database_url, pool_pre_ping=True)

# Each request gets its own Session (a unit of work).
# `expire_on_commit=False` lets us still read objects after committing.
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """Parent class for all ORM models."""


def init_db() -> None:
    """Enable pgvector and create tables/indexes if they don't exist yet.

    Called once when the API starts. Safe to run repeatedly.
    """
    # Imported here so the models register themselves on Base.metadata.
    from app import models  # noqa: F401

    with engine.begin() as conn:
        # The vector type must exist before any table can use it.
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: open a session per request and always close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
