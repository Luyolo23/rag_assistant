"""FastAPI entry point: HTTP endpoints for uploading PDFs and asking questions.

Endpoints are plain `def` (not `async def`) on purpose: they call blocking
libraries (database, PDF parsing, API clients), and FastAPI runs `def` endpoints
in a thread pool so they don't freeze the server.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db, init_db
from app.exceptions import ConfigurationError, IngestionError, UpstreamServiceError
from app.models import Document
from app.schemas import AskRequest, AskResponse, DocumentOut, UploadResponse
from app.services.ingestion import ingest_pdf
from app.services.rag import answer_question

settings = get_settings()
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: make sure pgvector and the tables exist."""
    init_db()
    yield


app = FastAPI(
    title="RAG Knowledge Assistant",
    description="Upload PDFs, then ask questions and get answers with citations.",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --- Error handling: turn service-layer exceptions into clean JSON errors -----

@app.exception_handler(IngestionError)
async def ingestion_error_handler(_: Request, exc: IngestionError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(ConfigurationError)
async def configuration_error_handler(_: Request, exc: ConfigurationError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(UpstreamServiceError)
async def upstream_error_handler(_: Request, exc: UpstreamServiceError):
    # 502 Bad Gateway: our server is fine, the external API failed.
    return JSONResponse(status_code=502, content={"detail": str(exc)})


# --- Routes -------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def index():
    """Serve the small web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health(db: Session = Depends(get_db)):
    """Check the API is up and can reach the database."""
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.post("/documents", response_model=UploadResponse, status_code=201)
def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload a PDF: extract text, chunk it, embed it and store it."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    # Read at most limit+1 bytes so we can detect oversized files without
    # loading an enormous upload fully into memory.
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB."
        )

    document, already_existed = ingest_pdf(db, file.filename, data)
    return UploadResponse(
        document=DocumentOut.model_validate(document), already_existed=already_existed
    )


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    """List all uploaded documents, newest first."""
    return db.scalars(select(Document).order_by(Document.created_at.desc())).all()


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    """Delete a document and (via cascade) all of its chunks."""
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    db.delete(document)
    db.commit()
    return Response(status_code=204)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, db: Session = Depends(get_db)):
    """Answer a question from the uploaded documents, with citations."""
    return answer_question(
        db,
        question=request.question,
        top_k=request.top_k,
        document_ids=request.document_ids,
    )
