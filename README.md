# College Text-to-SQL

A FastAPI, LangGraph, React, and SQLite application that converts natural-language questions into safe, read-only SQL.

## How it works

1. Read the live SQLite schema.
2. Check a persistent question-to-SQL cache.
3. On a cache miss, generate and evaluate SQL with OpenAI.
4. Validate the query with SQL parsing and SQLite's query planner.
5. Cache valid SQL and execute it through a read-only connection.
6. Stream each stage and the results to the React UI.

Cache entries are scoped to the normalized question, schema fingerprint, and model. Only SQL is cached; results always come from the current database.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m text_to_sql.init_db
cd frontend
npm install
npm run build
cd ..
uvicorn text_to_sql.app:app --reload
```

Set `OPENAI_API_KEY` in `.env`, then open `http://localhost:8000`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_PATH` | `data/college.db` | Read-only application database |
| `STATE_DB_PATH` | `data/state.db` | Workflow events and generated-SQL cache |
| `OPENAI_MODEL` | `gpt-6-luna` | SQL generation model |
| `OPENAI_TIMEOUT_SECONDS` | `120` | Model request timeout |
| `MAX_GENERATION_ATTEMPTS` | `3` | Validation retry limit |
| `QUERY_TIMEOUT_SECONDS` | `5` | SQLite query timeout |
| `MAX_RESULT_ROWS` | `200` | Maximum returned rows |
| `QUERY_CACHE_TTL_SECONDS` | `86400` | Cache lifetime; use `0` to disable |
| `CORS_ORIGINS` | local Vite origins | Development origins |

## Safety

The backend accepts one `SELECT`, rejects mutations and dangerous SQLite operations, validates the query plan, applies a SQLite authorizer and deadline, limits rows, and connects with `mode=ro` plus `PRAGMA query_only`.

## Checks

```powershell
python -m pytest -q
cd frontend
npm run build
```
