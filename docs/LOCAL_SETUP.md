# Local Setup and Running Guide

This guide covers installing dependencies, initializing local databases and embedding models, running the backend and frontend, and executing tests, evaluation, and local monitoring.

---

## 1. Prerequisites

- **Python 3.10+** (tested on Python 3.12)
- **Node.js 20+** and **npm** (for the React + Vite frontend)
- **SQLite 3.37+** (bundled with Python)
- **Groq API Key** (for live LLM calls; offline tests and golden evaluation work without a live key)

---

## 2. Backend Installation

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` and set your `GROQ_API_KEY` (and optional `AUTH_*` values if using JWT auth).

To prevent Python from creating `__pycache__` folders locally, set:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
```

*(The FastAPI entry point `src/app.py` also sets `sys.dont_write_bytecode = True` automatically.)*

---

## 3. Initialize Local Data & Models

Initialize the sample college SQLite database (`data/college.db`), state database (`data/state.db`), and download local Sentence Transformers models (`data/semantic_models`):

```powershell
.\.venv\Scripts\python.exe -B -m src.init_db
.\.venv\Scripts\python.exe -B -m src.retrieval.setup
```

Optional: ingest local company documents into `data/document_index.db` for RAG / hybrid questions:

```powershell
.\.venv\Scripts\python.exe -B -m src.retrieval.documents.ingest .\data\shared_docs --source-id shared-handbook --allow audience:chat
```

---

## 4. Run Backend & Frontend Locally

### Terminal 1 — FastAPI Backend
```powershell
.\.venv\Scripts\python.exe -B -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger UI: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/api/health`
- Local Monitoring Dashboard: `http://127.0.0.1:8000/api/observability/dashboard`
- Prometheus Metrics: `http://127.0.0.1:8000/metrics`

### Terminal 2 — React + Vite Frontend
```powershell
npm.cmd --prefix frontend install
npm.cmd --prefix frontend run dev
```
Open `http://127.0.0.1:5173/` in your browser.

*(On Linux/macOS/Git Bash, `./run.sh` starts both services with `PYTHONDONTWRITEBYTECODE=1`.)*

---

## 5. Running Tests & Golden Evaluation

- **Full Backend Test Suite**:
  ```powershell
  .\.venv\Scripts\python.exe -B -m unittest discover -s tests -t .
  ```
- **Golden Dataset Evaluation**:
  ```powershell
  .\.venv\Scripts\python.exe -B -m src.eval.evaluator --dataset eval/golden_dataset.json
  ```
- **Frontend TypeScript + Vite Build**:
  ```powershell
  npm.cmd --prefix frontend run build
  ```
