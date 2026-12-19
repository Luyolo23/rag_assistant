# RAG Knowledge Assistant

A small app for asking questions about PDFs. Upload a document, ask a question, and get an answer that cites the file and page it came from.

Built with Python, FastAPI, PostgreSQL + pgvector, LangChain, and a plain HTML/CSS/JS frontend.

## Features

- Upload one or more PDFs
- Ask questions in plain English
- Answers include `[1]`, `[2]` citations
- Click a citation to jump to the matching passage
- Select documents to limit what gets searched

## How it works

1. A PDF is split into chunks and each chunk is stored as a vector.
2. Your question is converted to a vector and compared with the stored chunks.
3. The closest chunks are sent to an LLM along with the question.
4. The answer cites the chunks it used, and the app maps them back to a file and page.

## Setup

You need Docker and an API key for the model that writes the answers.

1. Clone the repo:

   ```bash
   git clone https://github.com/Luyolo23/rag_assistant.git
   cd rag_assistant
   ```

2. Create your environment file:

   ```bash
   cp .env.example .env
   ```

3. Choose a provider in `.env`.

   Groq with free local embeddings (no OpenAI key needed):

   ```env
   LLM_PROVIDER=groq
   LLM_MODEL=llama-3.3-70b-versatile
   GROQ_API_KEY=gsk_your_key
   EMBEDDING_PROVIDER=local
   EMBEDDING_DIMENSIONS=384
   ```

   Or OpenAI for everything:

   ```env
   OPENAI_API_KEY=sk-your-key
   ```

   The local embedding model downloads about 130 MB the first time it runs.

4. Start the app:

   ```bash
   docker compose up --build
   ```

   Open http://localhost:8000. API docs are at http://localhost:8000/docs.

## Run locally

Use this if you want auto-reload while editing code.

```bash
docker compose up -d db

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload a PDF |
| `GET` | `/documents` | List uploaded documents |
| `DELETE` | `/documents/{id}` | Delete a document |
| `POST` | `/ask` | Ask a question |
| `GET` | `/health` | Check the API and database |

```bash
curl -F "file=@paper.pdf" http://localhost:8000/documents

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?"}'
```

## Bulk import

```bash
mkdir pdfs
python -m scripts.ingest_folder ./pdfs
```

## Tests

```bash
pytest
```

The tests cover text cleaning, context formatting, citation parsing, and provider selection. They don't need a database or API key.

## Notes

- All settings live in `.env`. See `.env.example` for the full list.
- If you change the embedding model after uploading documents, the old vectors won't match the new ones. Reset the database and upload the PDFs again:

  ```bash
  docker compose down -v
  ```

- Only text-based PDFs work. Scanned PDFs need OCR first.
- Tables and multi-column pages may extract in the wrong order.
- There is no login, so don't expose the app publicly as-is.
- Each question is independent; there is no chat history.
- Large PDFs take longer because uploads are processed in the request.
