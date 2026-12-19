"""Ingestion pipeline: PDF bytes -> pages -> chunks -> embeddings -> database.

Steps
  1. Validate the file and skip it if we've already stored an identical PDF.
  2. Extract text page by page (pypdf).
  3. Split each page into overlapping chunks (RecursiveCharacterTextSplitter).
  4. Turn every chunk into an embedding vector (one batched API call).
  5. Save the document and its chunks to PostgreSQL.
"""

import hashlib
import io
import os
import re

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.exceptions import IngestionError, UpstreamServiceError
from app.models import Chunk, Document
from app.services.embeddings import get_embeddings

MIN_CHUNK_CHARS = 20   # discard fragments too short to be meaningful (page numbers, etc.)


def clean_text(text: str) -> str:
    """Tidy raw PDF text so chunks are cleaner and storable in PostgreSQL."""
    # PostgreSQL text columns cannot contain NUL bytes; some PDFs include them.
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)      # collapse runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse big vertical gaps
    return text.strip()


def _load_pages(data: bytes) -> list[LCDocument]:
    """Extract one LangChain Document per PDF page.

    Each Document carries {"page": <0-based page index>} in its metadata, and the
    text splitter copies that metadata onto every chunk it creates. That is how
    we remember which page each chunk came from.
    """
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("This PDF is password-protected.")
        return [
            LCDocument(page_content=page.extract_text() or "", metadata={"page": i})
            for i, page in enumerate(reader.pages)
        ]
    except IngestionError:
        raise
    except Exception as exc:  # pypdf raises many different error types
        raise IngestionError(f"Could not read this PDF: {exc}") from exc


def ingest_pdf(db: Session, filename: str, data: bytes) -> tuple[Document, bool]:
    """Process one PDF. Returns (document, already_existed)."""
    settings = get_settings()

    # 1. Validate: real PDFs start with the "%PDF" signature.
    if not data.startswith(b"%PDF"):
        raise IngestionError("The file is not a valid PDF.")

    # Deduplicate by content hash.
    content_hash = hashlib.sha256(data).hexdigest()
    existing = db.scalar(select(Document).where(Document.content_hash == content_hash))
    if existing:
        return existing, True

    # 2. Extract text, one entry per page. Page metadata is 0-based.
    pages = _load_pages(data)
    page_count = len(pages)
    for page in pages:
        page.page_content = clean_text(page.page_content)
    pages = [p for p in pages if p.page_content]
    if not pages:
        raise IngestionError(
            "No text could be extracted. The PDF may be a scan (images only); "
            "it would need OCR first."
        )

    # 3. Chunk. Splitting page by page (not the whole document) guarantees every
    #    chunk belongs to exactly ONE page, which makes page citations accurate.
    #    The splitter tries to break on paragraphs, then lines, then sentences,
    #    then words, so chunks stay as readable as possible.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks = [
        c for c in splitter.split_documents(pages)
        if len(c.page_content.strip()) >= MIN_CHUNK_CHARS
    ]
    if not chunks:
        raise IngestionError("The PDF contains too little text to index.")

    # 4. Embed every chunk. LangChain sends the texts to the API in batches.
    try:
        vectors = get_embeddings().embed_documents([c.page_content for c in chunks])
    except Exception as exc:
        raise UpstreamServiceError(f"Embedding request failed: {exc}") from exc

    # 5. Save. The document and all its chunks go into one transaction:
    #    either everything is stored or nothing is.
    document = Document(
        filename=os.path.basename(filename)[:255] or "document.pdf",
        content_hash=content_hash,
        page_count=page_count,
        chunk_count=len(chunks),
    )
    document.chunks = [
        Chunk(
            chunk_index=i,
            page_number=int(chunk.metadata.get("page", 0)) + 1,   # -> 1-based
            content=chunk.page_content,
            embedding=vector,
        )
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    db.add(document)
    try:
        db.commit()
    except IntegrityError:
        # Two identical uploads raced each other; the other one won.
        db.rollback()
        existing = db.scalar(select(Document).where(Document.content_hash == content_hash))
        if existing:
            return existing, True
        raise
    return document, False
