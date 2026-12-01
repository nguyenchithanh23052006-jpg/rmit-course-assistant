# RMIT Course Assistant

A **RAG chatbot** for course documents. Upload course guides,
lecture slides or policies as PDFs and ask questions. The bot answers **only from your
documents**, cites the **file and page** for every claim (`[COSC2123_guide.pdf, p.4]`), and says
so when the answer isn't in the documents instead of guessing.

Built with FastAPI, PostgreSQL + pgvector, multilingual embeddings, Google Gemini and Streamlit.

> Screenshots: _add yours to `docs/screenshots/` and link them here_
> ![Chat](docs/screenshots/chat.png) ![Documents](docs/screenshots/documents.png)

## Features

- **PDF ingestion:** text extracted per page, split into overlapping token-based chunks,
  embedded and stored in Postgres. Clear errors for scanned PDFs (no text), password-protected,
  oversized or non-PDF files.
- **Grounded answers with citations:** top-k vector search in SQL, a strict prompt, and
  citations checked against the retrieved chunks (made-up citations are dropped).
- **English answers, multilingual documents:** the bot always answers in English, and it also
  understands Vietnamese documents and questions (multilingual embeddings).
- **Chat history and feedback:** conversations are saved, with 👍/👎 on every answer.
- **Stats:** document count, questions asked, % positive feedback, all computed in SQL.
- **Evaluation harness:** hit-rate@k, MRR, LLM-as-judge accuracy and refusal accuracy across
  chunking settings, saved to CSV.
- **Swappable providers:** embeddings (`local` e5 or `gemini`) and LLM (`gemini` or `ollama`)
  sit behind small interfaces and are chosen by config.

## Architecture

```mermaid
flowchart LR
    U([Student]) --> UI[Streamlit UI]
    UI -- HTTP/JSON --> API[FastAPI]

    subgraph Backend
        API --> ING[Ingestion<br/>pypdf → chunks]
        API --> RET[Retrieval<br/>top-k SQL search]
        API --> GEN[Prompt + citations]
    end

    ING --> EMB{{Embeddings<br/>local e5-small or Gemini}}
    RET --> EMB
    GEN --> LLM{{LLM<br/>Gemini or Ollama}}

    ING --> DB[(PostgreSQL 16<br/>+ pgvector)]
    RET --> DB
    API --> DB
```

**How a question is answered** (follow-ups and non-English questions are first rewritten
into a standalone English question, and both versions are searched):

```mermaid
sequenceDiagram
    participant UI as Streamlit
    participant API as FastAPI
    participant DB as Postgres + pgvector
    participant LLM as Gemini
    UI->>API: POST /chat {question}
    API->>API: embed question ("query: ...")
    API->>DB: ORDER BY embedding <=> query LIMIT k
    DB-->>API: top-k chunks (file, page, text)
    API->>LLM: rules + <source> chunks + question
    LLM-->>API: answer with [file, p.N]
    API->>API: keep only citations that match retrieved chunks
    API->>DB: save question + answer + sources (one transaction)
    API-->>UI: answer, sources, message_id
```

**Database:** `users`, `documents`, `chunks` (`embedding vector(384)` with an HNSW cosine
index), `conversations`, `messages` (`sources JSONB`) and `feedback` (`rating IN (-1, 1)`).
See [sql/schema.sql](sql/schema.sql).

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI, Python 3.11 | Type-checked requests and responses, automatic docs at `/docs` |
| Database | PostgreSQL 16 + pgvector | One database for relational data **and** vectors, so search can JOIN filenames and users |
| Vector index | HNSW (cosine) | Fast approximate nearest-neighbour search |
| PDF | pypdf | Pure Python, per-page text |
| Embeddings | `intfloat/multilingual-e5-small` (local) or `gemini-embedding-001` (API) | Multilingual (Vietnamese); 384 dimensions |
| LLM | Google Gemini (free tier), Ollama optional | Behind an `LLMClient` interface |
| UI | Streamlit | Chat UI in pure Python |
| Deploy | Docker, docker-compose, Render Blueprint | Same images locally and in the cloud |

## Sample documents

To try the bot without real course files, upload the **fictional** PDFs in
[samples/](samples/) (every page is marked as a sample; they are not official RMIT documents):

| File | Type | Try asking |
|---|---|---|
| `COSC9100_web_programming_guide.pdf` | Course guide | "Does COSC9100 have a final exam?" |
| `COSC9200_database_concepts_guide.pdf` | Course guide | "Can I bring notes to the COSC9200 SQL test?" |
| `academic_policies_handbook.pdf` | Policies (incl. a Vietnamese page) | "What happens if I arrive 40 minutes late to an exam?" |
| `COSC9200_week3_sql_joins_slides.pdf` | Lecture slides | "Why does my LEFT JOIN behave like an INNER JOIN?" |
| [`eval/docs/sample_course_guide.pdf`](eval/docs/sample_course_guide.pdf) | Course guide (used by the evaluation) | "When is Assessment 2 due?" |

Regenerate them with `python -m samples.make_sample_docs`.

## Quick start (Docker)

You need Docker (Docker Desktop, or Colima on macOS) and a free Gemini API key from
<https://aistudio.google.com/apikey>.

```bash
cp .env.example .env          # set POSTGRES_PASSWORD (also in DATABASE_URL) and GEMINI_API_KEY
docker compose up --build     # database + API + UI
```

Open <http://localhost:8501> for the UI or <http://localhost:8000/docs> for the API docs.
The first build takes a while: it downloads CPU-only PyTorch and the embedding model.

## Development setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r frontend/requirements.txt
docker compose up -d db                       # only the database
uvicorn app.main:app --reload                 # API on :8000
streamlit run frontend/streamlit_app.py       # UI on :8501
pytest                                         # 82 tests; DB tests skip if the DB isn't running
```

| Requirements file | Contents |
|---|---|
| `requirements.txt` | Core API (Gemini embeddings, **no PyTorch**), used for deployment |
| `requirements-local.txt` | + `sentence-transformers` for the local e5 model |
| `requirements-dev.txt` | + pytest, fpdf2 |
| `frontend/requirements.txt` | Streamlit UI only |

## Configuration

All settings come from environment variables / `.env` (see [.env.example](.env.example)).
Nothing secret is hard-coded.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | (required) | Postgres connection string |
| `EMBEDDING_PROVIDER` | `local` | `local` (e5 on your CPU) or `gemini` (API) |
| `LLM_PROVIDER` | `gemini` | `gemini` or `ollama` |
| `GEMINI_API_KEY` | (empty) | Needed for Gemini answers and/or embeddings |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Chat model. Names change often; list yours with the command below |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Tokens per chunk / tokens shared between chunks |
| `TOP_K` | `5` | Chunks sent to the LLM per question |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `API_URL` | `http://localhost:8000` | Where the UI finds the API |

Which Gemini models can your key use?

```bash
python -c "from google import genai; from app.config import Settings; c = genai.Client(api_key=Settings().gemini_api_key.get_secret_value()); print([m.name for m in c.models.list() if 'generateContent' in (m.supported_actions or [])])"
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Database and pgvector check |
| `POST` | `/documents` | Upload a PDF (multipart `file`) |
| `GET` | `/documents` | List documents with page/chunk counts |
| `DELETE` | `/documents/{id}` | Delete a document and its chunks (cascade) |
| `POST` | `/chat` | `{question, conversation_id?}` → answer + sources |
| `GET` | `/conversations` | Chat history list |
| `GET` | `/conversations/{id}` | Messages with sources and feedback |
| `DELETE` | `/conversations/{id}` | Delete a conversation (its messages and feedback cascade) |
| `POST` | `/feedback` | `{message_id, rating: 1 \| -1, comment?}` (upsert) |
| `DELETE` | `/feedback/{message_id}` | Remove a rating (thumb un-clicked) |
| `GET` | `/stats` | Documents, questions asked, % positive feedback (current user) |

## QA tester (end-to-end)

`pytest` checks the code piece by piece with fakes. [qa/run.py](qa/run.py) checks the
**running** system like a user would, over HTTP with the real LLM, plus the Streamlit UI via
Streamlit's `AppTest`. It writes a Markdown bug report to `qa/reports/`.

```bash
docker compose up -d
python -m qa.run              # 35 checks (~12 Gemini calls)
python -m qa.run --skip-llm   # only the free checks
```

It uploads its own fictional PDF and deletes everything it created afterwards. Checks cover
upload validation (fake, empty, scanned, password-protected, oversized, duplicate files and
unsafe filenames), question validation, answer quality (facts, page citations, English
answers to Vietnamese questions, refusals, prompt injection in questions *and* documents,
follow-ups), feedback, stats and the UI.

**Bugs found by testing and fixed** (together with an exploratory AI tester run):
whitespace-only and NUL-character questions reaching the LLM (the second crashed with a 500);
duplicate uploads polluting search; a filename containing `"` faking page numbers in the
prompt; `[ ]` in filenames breaking citations; follow-up questions ("tell me more about that")
ignoring the conversation; Vietnamese questions missing English pages; upload errors vanishing
in the UI; un-clicking a thumb not removing the rating; `rating: true` accepted; stats counting
every user.

## Evaluation

`eval/` holds a **fictional** 10-page bilingual course guide
([eval/docs/sample_course_guide.pdf](eval/docs/sample_course_guide.pdf)) and
[40 questions](eval/questions.json): 35 answerable (English, Vietnamese and cross-language)
and 5 that the documents can't answer.

```bash
python -m eval.run_eval                                                   # retrieval grid (no API calls)
python -m eval.run_eval --chunk-sizes 128 256 --overlaps 0 32 --top-ks 3 5
python -m eval.run_eval --answers --chunk-sizes 256 --overlaps 32 --top-ks 5   # + LLM-as-judge (uses quota)
```

**Metrics**
- **hit_rate@k:** share of questions where a chunk from the correct page is in the top k.
- **MRR@k:** mean of 1/rank of the first correct chunk (rewards ranking it *first*).
- **answer_accuracy:** an LLM judge scores each answer 0/1 against the reference answer.
- **refusal_accuracy:** for unanswerable questions, did the bot say it couldn't find it?

**Retrieval results** (local e5-small, all rows in [eval/results.csv](eval/results.csv)):

| chunk_size | top_k | hit_rate | hit_rate EN | hit_rate VI | MRR |
|---|---|---|---|---|---|
| 64 | 5 | 0.743 | 0.92 | 0.30 | 0.608 |
| 128 | 5 | 0.914 | 1.00 | 0.70 | 0.629 |
| **256** | **5** | **0.971** | **1.00** | **0.90** | **0.734** |
| 256 | 1 | 0.600 | 0.80 | 0.10 | 0.600 |
| 256 | 10 | 1.000 | 1.00 | 1.00 | 0.737 |

Answer accuracy: _not measured yet. Run with `--answers` once `GEMINI_API_KEY` is set._

**Findings**
1. **Larger chunks win on this document.** Each page fits in one 256-token chunk, so a chunk
   keeps a whole topic together; 64-token chunks split facts from their context. 256 and 500
   score the same here because no page is longer than 256 tokens.
2. **Cross-language retrieval is the weak spot.** For Vietnamese questions about English
   pages, the correct page is almost never ranked first (hit@1 = 0.10 vs 0.91 for same-language
   questions). The model pulls the question towards Vietnamese pages whatever the topic.
3. **`top_k=5` is the default** because it recovers most of that loss (VI hit@5 = 0.90) while
   keeping the prompt short; `k=10` adds only 3 points.

These numbers come from a single small document; re-run on real course PDFs before
generalising.

## Deployment (Render, free plan)

[render.yaml](render.yaml) is a Render Blueprint for **API + UI + Postgres**, all on the free plan.

**Why the deployed API uses Gemini embeddings.** Measured in Docker, the API with the local e5
model (PyTorch + 470 MB of weights) uses about **930 MB of RAM**, and the free plan allows
**512 MB**. An int8 ONNX version still needed about 550 MB. So the deployed API sets
`EMBEDDING_PROVIDER=gemini` and is built **without PyTorch**:

| API image | Size | RAM (idle → 200-page PDF) |
|---|---|---|
| `LOCAL_EMBEDDINGS=true` (local e5) | 2.84 GB | ~930 MB |
| default (Gemini embeddings) | 503 MB | **~175 → 188 MB** |

Token counting for chunking uses e5's 5 MB SentencePiece model instead of `tokenizer.json`
(which alone took ~290 MB), and gives identical chunks.

**Steps**
1. Push this repository to GitHub.
2. In Render: **New → Blueprint**, pick the repo. Render creates `rmit-api`, `rmit-frontend`
   and `rmit-db`.
3. When asked, enter `GEMINI_API_KEY` (for `rmit-api`) and `API_URL` = the API's URL,
   e.g. `https://rmit-api.onrender.com` (for `rmit-frontend`).
4. The API creates the pgvector extension and tables on first start
   (`sql/schema.sql` is idempotent and runs at every startup).

**Free-plan caveats:** services sleep after 15 minutes idle (the first request then takes
about a minute); the free database expires after 30 days.

## Design decisions

- **One database for everything.** Vectors live next to relational data, so retrieval is a
  single SQL query with JOINs and per-user filtering, and deletes cascade transactionally.
- **Chunks never cross page borders,** so every citation's page number is exact.
- **Token-based chunking with the model's own tokenizer.** Chunks never exceed the model's
  512-token limit (no silent truncation).
- **Citations are verified:** only `[file, p.N]` citations that match a retrieved chunk are
  returned.
- **A fixed "not found" sentence** instead of a similarity threshold. e5 similarity scores are
  bunched together (unrelated text still scores ~0.75), so a threshold can't separate
  "relevant" from "unrelated".
- **Each document records its embedding model.** Vectors from different models aren't
  comparable, so search only uses documents that match the active model.
- **One transaction per chat turn.** If the LLM fails, neither the question nor the answer is
  saved.
- **Raw SQL with psycopg 3** instead of an ORM: every query is visible and explainable.

## Limitations and future work

- **No authentication:** everyone acts as one demo user, and the public API can upload,
  delete and use the Gemini quota. Next step: login and per-user API keys.
- **Cross-language retrieval** (see Evaluation) is mitigated by searching with an English
  rewrite of non-English questions (one extra LLM call). Hybrid keyword + vector search or a
  larger embedding model could improve it further.
- **Gemini embeddings aren't evaluated yet.** Run
  `EMBEDDING_PROVIDER=gemini python -m eval.run_eval` to compare them with e5.
- **Scanned PDFs** are rejected (no OCR).
- **Ingestion is synchronous:** large PDFs block the request. A background queue would fix it.
- **Multi-part questions** ("credit points *and* coordinator?") can be answered only in part
  when the second fact isn't in the top-k chunks.

## Project structure

```
app/
  main.py         FastAPI app, endpoints, startup
  config.py       settings from environment / .env
  db.py           connection pool, schema bootstrap
  models.py       request/response schemas (Pydantic)
  ingest.py       PDF -> pages -> chunks -> database
  embeddings.py   local e5 / Gemini embedders, tokenizer
  retrieval.py    top-k vector search (SQL)
  prompts.py      system prompt, citation parsing, judge prompt
  llm.py          LLMClient interface: Gemini, Ollama
  chat.py         RAG pipeline, history, feedback
frontend/         Streamlit UI (+ its own Dockerfile and requirements)
eval/             sample PDF, questions.json, run_eval.py, results.csv
samples/          fictional demo PDFs + their generator
qa/run.py         end-to-end QA tester for the running app
sql/schema.sql    idempotent schema (pgvector + HNSW index)
tests/            pytest: chunking, retrieval, prompts, API, eval, schema
Dockerfile        API image (LOCAL_EMBEDDINGS build arg)
docker-compose.yml, render.yaml
```
