# LegalLens – AI-Powered Legal Document Assistant

Upload a legal PDF, ask questions in plain English, and get answers that point to the page and clause
they came from. FastAPI · Qdrant · Sentence Transformers · Groq · SQLite · vanilla HTML/CSS/JS.

> LegalLens helps you understand documents. It is not a substitute for professional legal advice.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                   # Windows: copy .env.example .env
python scripts/check_connections.py    # verifies models, Qdrant and Groq
uvicorn app.main:app --reload          # http://127.0.0.1:8000
```

* **Groq key:** create one at https://console.groq.com and set `GROQ_API_KEY`.
* **Qdrant Cloud:** create a free cluster at https://cloud.qdrant.io and set `QDRANT_URL` and `QDRANT_API_KEY`.
  The collection is created automatically.
* **Local development:** leave `QDRANT_URL` empty (on-disk mode, one process at a time) or run
  `docker run -p 6333:6333 qdrant/qdrant` and set `QDRANT_URL=http://localhost:6333`.
* The first run downloads the embedding model and reranker from Hugging Face.

API docs are at `/docs`.

## How it works

```
Upload → validate → PyMuPDF (per page) → clause-aware chunks → MiniLM + BM25 vectors → Qdrant
Question → rewrite follow-up → hybrid search (one document) → rerank → threshold → context
         → Groq (JSON) → citation checks → answer + page/clause sources
```

| Folder | Responsibility |
|---|---|
| `app/routes` | HTTP only: validation, status codes |
| `app/services` | PDF, chunking, embeddings, Qdrant, retrieval, reranking, LLM, citations, RAG, insights |
| `app/database` | Schema and all SQL |
| `app/templates`, `app/static` | Frontend |

## Technical decisions (useful in interviews)

* **Small chunks (900 characters).** MiniLM silently ignores input past 256 tokens.
* **Chunks never cross pages**, so every page number is exact. Clause labels are copied from headings.
* **Hybrid search.** Dense vectors match meaning; BM25 sparse vectors match exact terms and numbers.
  Qdrant applies IDF and merges the two rankings with Reciprocal Rank Fusion.
* **Reranking.** A cross-encoder reads question and passage together. It is slower, so it only sees 20 candidates.
* **Relevance gate.** A passage passes on reranker score or cosine similarity. If none pass, Groq is not called.
* **Verified citations.** The model may only name a source label (`S1`). Page, clause and document come from the
  Qdrant payload. Quotes must appear word for word, answers with no valid source are withheld, and figures
  missing from the cited passages are flagged. These checks cannot prove an answer is *correct*.
* **Prompt injection.** Document text is wrapped in randomly tagged blocks and treated as data, the model has
  no tools, its output is validated and rendered as plain text. This lowers the risk; it does not remove it.
* **Isolation.** Every Qdrant read requires a `document_id` filter, and a conversation only works with its own document.
* **Deletion order.** Qdrant first, then the file, then SQLite, so a failure leaves a visible, retryable record.
* **Server-rendered pages.** PyMuPDF renders the PDF, so highlights use the same coordinates as extraction.

## API

| Method and path | Purpose |
|---|---|
| `POST /api/documents/upload` | Upload a PDF (202, then poll status) |
| `GET /api/documents`, `GET /api/documents/{id}` | List, inspect |
| `DELETE /api/documents/{id}` | Delete file, vectors, history |
| `POST /api/chat/{id}` | `{"question": "...", "conversation_id": null}` |
| `GET`/`POST /api/conversations/{id}` | List or create for a document |
| `GET /api/conversations/{id}/{conversation_id}` | Messages |
| `DELETE /api/conversations/{conversation_id}` | Delete one |
| `GET`/`POST /api/documents/{id}/insights` | Read or generate insights |
| `GET /api/status`, `GET`/`PUT /api/settings` | Health and preferences |

## Tests

```bash
pytest
```

Tests need no keys or downloads. Groq is mocked, embeddings are faked (model code paths run on tiny random
models), and Qdrant runs in the client's in-process local mode. They therefore **do not** measure answer quality
or verify Qdrant Cloud; `scripts/check_connections.py` covers the live connections.

## Limitations

* No OCR: scanned PDFs are rejected, and partly scanned ones show a warning.
* Clause detection is pattern based. A numbered list can be mistaken for a clause, and unnumbered headings
  keep the previous clause label. Verify clause numbers against the highlighted page.
* Whole-document summaries and insights use selected passages, so they can miss things.
* Relevance thresholds are starting values; tune them on real documents.
* English-only models.
* Groq free-tier limits are small. Insight generation makes five requests and may wait between them.
  Check your limits in the Groq console.

## Deployment

LegalLens is single-user and **has no authentication**. Do not put it on the public internet as is: anyone who
reaches it can read every document. To deploy for yourself, run
`uvicorn app.main:app --host 127.0.0.1 --port 8000` behind a reverse proxy that enforces HTTPS and login, set
`ALLOWED_HOSTS` to your domain, use Qdrant Cloud, and keep `uploads/` and the SQLite file on persistent disk.
Use one worker process (background jobs run inside it). For multiple users, add authentication and filter by the
existing `documents.owner_id` column.

PyMuPDF is AGPL-licensed (or commercial); check this before distributing a closed-source version.
