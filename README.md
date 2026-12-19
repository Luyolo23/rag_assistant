# RAG Knowledge Assistant

Upload PDF documents, then ask questions in plain English. The assistant finds the most relevant passages and writes an answer that **cites the exact file and page** it used.

Built with **Python, FastAPI, PostgreSQL + pgvector, LangChain** and an LLM API (OpenAI, Groq or Anthropic Claude). Embeddings come from OpenAI or a free local model.

---

## How it works

RAG (Retrieval-Augmented Generation) means the LLM doesn't answer from memory. It answers from text we *retrieve* from your documents and hand to it.

```
 INGESTION (once per PDF)
 PDF -> extract text per page -> split into overlapping chunks
     -> embed each chunk (text -> vector) -> store in PostgreSQL (pgvector)

 QUESTION (every time)
 question -> embed -> vector search (top-k similar chunks)
          -> prompt = numbered chunks + question -> LLM
          -> answer with [1], [2] citations -> mapped back to file + page
```

| Concept | Where it lives |
|---|---|
| PDF extraction, chunking | `app/services/ingestion.py` |
| Embeddings | `app/services/embeddings.py` |
| Vector search (cosine similarity, HNSW index) | `app/services/retrieval.py`, `app/models.py` |
| Prompt + citation parsing | `app/services/prompting.py` |
| Orchestration (the RAG chain) | `app/services/rag.py` |
| HTTP API | `app/main.py` |
| Web UI | `app/static/index.html` |

## Project structure

```
rag-knowledge-assistant/
├── app/
│   ├── main.py            # FastAPI routes + error handling
│   ├── config.py          # Settings from environment variables
│   ├── database.py        # SQLAlchemy engine, sessions, pgvector setup
│   ├── models.py          # Document + Chunk tables
│   ├── schemas.py         # Request/response JSON shapes
│   ├── exceptions.py
│   ├── services/
│   │   ├── ingestion.py   # PDF -> chunks -> embeddings -> DB
│   │   ├── retrieval.py   # question -> most similar chunks
│   │   ├── prompting.py   # prompt text, context formatting, citation parsing
│   │   ├── rag.py         # retrieve + generate + cite
│   │   ├── embeddings.py  # embedding client
│   │   └── llm.py         # chat model (OpenAI or Anthropic)
│   └── static/index.html  # simple web UI
├── scripts/ingest_folder.py   # bulk-load a folder of PDFs
├── tests/test_helpers.py
├── docker-compose.yml     # PostgreSQL+pgvector and the API
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Setup

### Prerequisites

- **An API key for the model that writes answers**: OpenAI, Groq (https://console.groq.com/keys) or Anthropic.
- **Embeddings** need one of: an OpenAI key (a few cents for hundreds of pages, but the account needs credit), **or** the free local model (no key, ~130 MB download on first use).
- **Docker Desktop** (or Docker Engine + the Compose plugin).
- For Option B only: **Python 3.11+**.

### 1. Configure your environment (both options)

```bash
cp .env.example .env
```

Then choose ONE of these setups in `.env`:

**Setup 1: Groq + free local embeddings (no OpenAI key needed)**

```env
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=gsk_your_key

EMBEDDING_PROVIDER=local
EMBEDDING_DIMENSIONS=384
```

**Setup 2: OpenAI for everything (defaults)**

```env
OPENAI_API_KEY=sk-your-key
```

**Setup 3: Claude answers + OpenAI or local embeddings**

```env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=your-key
# plus either OPENAI_API_KEY=... or EMBEDDING_PROVIDER=local + EMBEDDING_DIMENSIONS=384
```

> **Why can't Groq do the embeddings too?** Groq runs the language model that writes answers, but it doesn't offer an embeddings API. Embeddings are a separate step (turning text into vectors for search), so they come from OpenAI or the local model.
>
> **Model names change.** If Groq reports the model doesn't exist, pick a current one from the list at https://console.groq.com/docs/models and set `LLM_MODEL`.
>
> **Already uploaded documents and now switching embedding provider or model?** Old vectors can't be compared with new ones. Reset the database: `docker compose down -v`, then start again and re-upload your PDFs.

### Option A: everything in Docker (easiest)

```bash
docker compose up --build
```

Wait until you see `Application startup complete`, then open **http://localhost:8000**.

Stop with `Ctrl+C`. Your data is kept in a Docker volume; wipe it with `docker compose down -v`.

### Option B: run the API on your machine (best for development)

Run only the database in Docker, and the API locally so code changes reload instantly.

```bash
# 1. Start PostgreSQL with pgvector
docker compose up -d db

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the API with auto-reload
uvicorn app.main:app --reload
```

Open **http://localhost:8000**. Interactive API docs are at **http://localhost:8000/docs**.

---

## Using it

### Web UI

1. Drop one or more PDFs into the sidebar (text-based PDFs only; see Limitations).
2. Type a question and press **Ask**.
3. Click a citation chip like **1** to jump to the passage, with its file name and page number, that supports the answer.
4. Tick documents in the sidebar to limit the search to just those.

### API (curl)

```bash
# Upload a PDF
curl -F "file=@./my-paper.pdf" http://localhost:8000/documents

# List documents
curl http://localhost:8000/documents

# Ask a question (optionally restrict with "document_ids": [1])
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?"}'

# Delete a document and its chunks
curl -X DELETE http://localhost:8000/documents/1
```

Example response from `/ask`:

```json
{
  "answer": "The authors conclude that the new method reduces training time by 40% [1] while matching baseline accuracy [2].",
  "sources": [
    {"ref": 1, "document_id": 1, "filename": "my-paper.pdf", "page": 8,
     "score": 0.6123, "snippet": "Our experiments show...", "cited": true},
    {"ref": 2, "document_id": 1, "filename": "my-paper.pdf", "page": 9,
     "score": 0.5870, "snippet": "Accuracy was within...", "cited": true}
  ]
}
```

### Bulk ingest from the command line

```bash
mkdir pdfs     # put some PDFs in here
python -m scripts.ingest_folder ./pdfs
```

### Run the tests

```bash
pytest
```

The tests cover the pure helper logic (text cleaning, context formatting, citation parsing) and provider selection (including Groq), and need no database or API key.

---

## Configuration reference

Set these in `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `openai` | Who writes answers: `openai`, `anthropic` or `groq` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for that provider (e.g. `llama-3.3-70b-versatile` for Groq) |
| `OPENAI_API_KEY` | | Needed for `openai` answers and/or `openai` embeddings |
| `GROQ_API_KEY` | | Needed for `groq` |
| `ANTHROPIC_API_KEY` | | Needed for `anthropic` |
| `OPENAI_BASE_URL` | | Optional OpenAI-compatible endpoint for OpenAI calls |
| `EMBEDDING_PROVIDER` | `openai` | `openai` (API) or `local` (free, on your machine) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `EMBEDDING_DIMENSIONS` | `1536` | Vector size; must match the model (`384` for the local default) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Characters per chunk / shared between neighbours |
| `TOP_K` | `5` | Chunks retrieved per question |
| `MIN_SIMILARITY` | `0.25` | Matches scoring below this are discarded |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `DATABASE_URL` | local Docker DB | SQLAlchemy connection string |

---

## Design decisions (good interview talking points)

- **Chunking per page.** Each chunk comes from exactly one page, so page citations are always accurate. The trade-off: a sentence that crosses a page break is split in two. Overlap softens this within a page.
- **Overlapping chunks.** 1000 characters with 200 overlap keeps ideas intact across chunk boundaries.
- **Cosine similarity + HNSW index.** pgvector's `<=>` operator measures the angle between vectors, which suits text embeddings. The HNSW index makes search fast on large tables by trading a little recall for a lot of speed.
- **Similarity threshold.** If no chunk is relevant enough, the app answers "not found" **without calling the LLM**, which saves cost and prevents made-up answers.
- **Grounded prompt with numbered sources.** The model must cite `[n]`. The backend parses those markers and returns only verifiable file and page references (out-of-range numbers are ignored), and flags sources the model retrieved but did not cite.
- **Prompt-injection awareness.** The prompt tells the model to treat excerpts as untrusted data, and the UI builds the page with DOM nodes (not `innerHTML`), so model output can't inject markup.
- **Content hashing.** A SHA-256 of each file prevents duplicate uploads and double embedding costs.
- **Layered code.** Routes (`main.py`) don't contain business logic; services raise custom exceptions that the API turns into proper HTTP status codes (422, 502, ...).
- **Single transaction per upload.** A document and all its chunks are saved together, so a failure never leaves half-ingested data.
- **Swappable providers.** Answers (OpenAI, Groq, Claude) and embeddings (OpenAI or local) are chosen by configuration behind small factory functions, so the rest of the code doesn't change. Groq is reached through its OpenAI-compatible API.
- **LangChain used where it earns its place:** text splitting, document objects, embeddings, prompt templates and the model interface (which made switching OpenAI/Claude a config change). Vector search is plain SQL via pgvector so the retrieval logic is visible and tunable.

## Limitations

- **Scanned PDFs** (images of text) have no extractable text and are rejected with a clear message. They need OCR (e.g. Tesseract) first.
- **Tables and multi-column layouts** may extract in a jumbled reading order.
- **Single-turn.** Each question is independent; there is no chat memory.
- **No authentication.** Anyone who can reach the server can upload and query. Add auth before exposing it publicly.
- Uploads are processed synchronously, so very large PDFs make the request wait.

## Troubleshooting

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY is not set` | Add it to `.env`, or set `EMBEDDING_PROVIDER=local` (and `EMBEDDING_DIMENSIONS=384`) to avoid needing it. |
| `GROQ_API_KEY is not set` / 401 from Groq | Check the key in `.env` starts with `gsk_` and restart the app. |
| Groq `model_not_found` | Model names change; choose a current one from Groq's model list and set `LLM_MODEL`. |
| Local model fails to download | The first run needs internet access to Hugging Face. Check your connection or proxy, then retry. |
| `connection refused` to Postgres (Option B) | Run `docker compose up -d db` and check `docker compose ps` shows it as healthy. |
| `extension "vector" is not available` | You're using plain Postgres. Use the `pgvector/pgvector:pg16` image from `docker-compose.yml`. |
| Port 5432 or 8000 already in use | Stop the other service, or change the left-hand port in `docker-compose.yml` (e.g. `"5433:5432"`). |
| `expected N dimensions, not M` | `EMBEDDING_DIMENSIONS` doesn't match the tables. Reset them with `docker compose down -v`, then restart. |
| `insufficient_quota` / 429 errors | Your OpenAI account needs credit or has hit a rate limit. |
| Every answer is "couldn't find" | Lower `MIN_SIMILARITY` (e.g. `0.15`) or rephrase the question closer to the document's wording. |

## Ideas to extend it

- Add a **reranker** (a cross-encoder) to reorder the top 20 results before sending the best 5 to the LLM.
- **Hybrid search**: combine vector search with PostgreSQL full-text search.
- **Streaming answers** with Server-Sent Events.
- **Conversation memory** so follow-up questions work.
- **Background ingestion** (FastAPI `BackgroundTasks` or Celery) with a progress status.
- **Evaluation**: write 20 question/answer pairs and measure retrieval hit rate while tuning chunk size and `TOP_K`.
- **Alembic migrations** instead of `create_all`.
- **GitHub Actions** to run `pytest` on every push.
