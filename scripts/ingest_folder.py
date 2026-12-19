"""Bulk-ingest every PDF in a folder without using the web UI.

Usage (from the project root, with your virtual environment active):
    python -m scripts.ingest_folder ./pdfs

Inside Docker Compose:
    docker compose run --rm -v "$PWD/pdfs:/pdfs" api python -m scripts.ingest_folder /pdfs
"""

import sys
from pathlib import Path

from app.database import SessionLocal, init_db
from app.exceptions import ConfigurationError, IngestionError, UpstreamServiceError
from app.services.ingestion import ingest_pdf


def main(folder: str) -> int:
    pdf_paths = sorted(Path(folder).glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDF files found in {folder}")
        return 1

    init_db()   # make sure the extension and tables exist
    failures = 0
    with SessionLocal() as db:
        for path in pdf_paths:
            try:
                doc, existed = ingest_pdf(db, path.name, path.read_bytes())
                status = "already stored" if existed else f"added ({doc.chunk_count} chunks)"
                print(f"[ok]   {path.name}: {status}")
            except (IngestionError, UpstreamServiceError, ConfigurationError) as exc:
                failures += 1
                print(f"[fail] {path.name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.ingest_folder <folder-with-pdfs>")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
