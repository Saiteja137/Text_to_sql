# College Text-to-SQL

## Get it running

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GROQ_API_KEY` in your local `.env`. Then initialize the sample data and start FastAPI:

```powershell
.\.venv\Scripts\python.exe -m text_to_sql.init_db
.\.venv\Scripts\python.exe -m uvicorn text_to_sql.app:app --app-dir src --host 127.0.0.1 --port 8000 --reload
```

Keep that terminal running. [Swagger UI](http://127.0.0.1:8000/) opens at the backend root. [Health](http://127.0.0.1:8000/api/health) checks whether FastAPI can read the college database.

In a second terminal:

```powershell
npm.cmd --prefix frontend install
npm.cmd --prefix frontend run dev
```

Open [Chat](http://127.0.0.1:5173/). Try **How many students are enrolled in each program?**, then **Which of those programs has the highest average GPA?**. Use **Graph View** to inspect SQL, returned rows, retries, timings, and token counts for either turn. If Vite reports `ECONNREFUSED 127.0.0.1:8000`, check that FastAPI is running on port 8000.

Press **Enter** to send a question and **Shift+Enter** for a new line. In Graph View, hover over or select **Read SQLite schema** to see the compact schema snapshot prepared for that request.

## What the project does

The app turns a question about a sample college database into a validated, read-only SQLite query. Chat returns a plain-language answer based on the query results. Graph View shows how the request traveled through the system. The sample database has 300 students with 10 student columns and related departments, courses, enrollments, and employees.

- `data/college.db` contains the college data. Application queries open it read-only.
- `data/state.db` stores conversations, run events, telemetry, SQL and answer caches, and chat embeddings.
- The browser workspace ID scopes saved chats and retrieval. This is a local demo with an anonymous workspace ID.

## Workflow

```mermaid
flowchart TD
    question(["Question in Chat"])
    api["FastAPI accepts request"]
    recent["Load recent chat turns"]
    saved[("Saved workspace turns")]
    keyword["Keyword matching"]
    semantic["Local vector similarity"]
    context["Rank and fit context"]
    schema["Read SQLite schema"]
    cache{"Matching SQL cache entry?"}
    sqlAgent["Generate and evaluate SQL"]
    validate{"SQL passes checks?"}
    retry{"Retry budget remains?"}
    savedSql["Cache validated SQL"]
    execute["Execute read-only SQL"]
    answerCache{"Matching cached answer?"}
    answerAgent["Write grounded answer"]
    result(["Answer and trace"])
    failure(["Report last error"])

    question --> api --> recent --> context
    saved --> recent
    saved --> keyword --> context
    saved --> semantic --> context
    context --> schema --> cache
    cache -->|"Hit"| validate
    cache -->|"Miss"| sqlAgent --> validate
    sqlAgent -->|"Transient failure"| retry
    validate -->|"Rejected"| retry
    retry -->|"Yes"| sqlAgent
    retry -->|"No"| failure
    validate -->|"Passed"| savedSql --> execute --> answerCache
    answerCache -->|"Same results"| result
    answerCache -->|"Miss or changed rows"| answerAgent --> result
    answerAgent -->|"Retries exhausted"| failure
```

FastAPI creates the tracked run and streams events to React. LangGraph controls schema loading, cache lookup, SQL generation, validation, and retries. The surrounding Python pipeline loads memory, executes validated SQL, and invokes the answer agent for chat requests. The direct query API can return SQL and rows without an answer-generation call.

Chat messages show the sender and local timestamp. Set an optional display name in the sidebar. Groq answers stream into the chat as text arrives. Cached and locally formatted answers appear progressively without another model call.

SQL checks combine parsing, live schema resolution, and read-only policy. SQLite also enforces a read-only connection, an authorizer, a time limit, and a row limit. A cache hit still passes validation and executes against current data. Exact repeats and recognized equivalent count questions can reuse an answer across chats in the same workspace when the relevant context, schema, SQL, and complete results match. For example, “How many employees are in each department?” and “Staff count per department” share a cache entry. The answer agent formats these department counts directly from the returned rows, including the unit. A data change produces a fresh answer.

## Hybrid conversation memory

Each saved turn is a single retrieval record. Its question is the search text, with relevant SQL attached as context. The app preserves the full transcript. Each model request receives distinct, relevant context within the conversation budget.

1. Select relevant recent turns and anchor follow-ups such as “those students” to the preceding topic.
2. Search up to 300 recent successful turns in the same browser workspace. Keyword overlap captures explicit terms and exact repeats. Local embeddings capture similar meaning when the wording differs.
3. Fuse the two rankings and add up to three useful examples. Omit repeated questions, duplicate SQL, and suspicious stored turns.
4. Package the question, schema, and selected context as JSON data under a fixed system prompt. The answer agent uses fresh rows for facts and prior questions for references.

The API rejects obvious prompt-control instructions and API keys in submitted questions. Both model calls redact flagged values from their structured inputs. SQLite validation and read-only execution enforce the query policy separately.

FastEmbed creates one vector per saved question on the local machine. `data/embedding_models/` caches the downloaded model files. Retrieval runs in `workflows/memory_retrieval.py` and reads vectors and turns from `data/state.db`. If the local model is disabled or unavailable, the app uses keyword search.

### How the app reduces LLM cost

| Component | How it reduces cost |
| --- | --- |
| Query cache | A matching SQL entry skips SQL generation. A matching answer entry also skips answer generation after fresh rows are verified. |
| Conversational memory | Retains the facts and references needed to understand follow-up questions without reconstructing the entire chat. |
| Hybrid retrieval | Selects relevant prior turns by keyword and semantic similarity and removes duplicate information before building the prompt. |
| Embeddings | Local vectors help find paraphrases. Saved vectors are reused without an external embedding API call. |

Reading the live schema is a local SQLite operation. **Cache reuse requires equivalent intent.** A keyword or embedding match supplies context to the model. Filters, date ranges, and contextual follow-ups retain their own query meaning even when similar words appear in memory.

## Agents and orchestration

This is an **orchestrated, workflow-based application**. LangGraph follows predefined branches and retry rules. The surrounding pipeline controls when SQL executes and when Chat receives an answer.

There are **two LLM roles**, both using Groq and defaulting to `openai/gpt-oss-120b`:

| LLM role | Responsibility |
| --- | --- |
| SQL generation and relevance | Uses the question, schema, and retrieved context to produce structured SQL and a relevance decision in one call. On SQL retries it receives the rejected SQL and validation error. |
| Grounded answer | Uses the original question, executed SQL, returned rows, and relevant chat context to write the final answer. |

Memory retrieval, token counting, validation, execution, caching, and tracking are application components. They follow code-defined rules. Generation and SQL-validation retries share one bounded attempt budget. Answer generation has its own bounded attempt budget.

## Tools and project structure

| Tool | Where it is used |
| --- | --- |
| FastAPI and Uvicorn | HTTP routes, Swagger, rate limits, and event streaming in `api/` and `app.py` |
| LangGraph | SQL workflow and conditional retries in `workflows/langgraph_workflow.py` |
| Groq SDK | The two LLM roles in `agents/` |
| FastEmbed and ONNX Runtime | Local semantic retrieval in `agents/embeddings.py` |
| tiktoken | Conversation context budgeting in `agents/chat_context.py` |
| SQLGlot and SQLite | SQL parsing, schema checks, and read-only policy in `validation/` and `storage/database.py` |
| SQLite | Chat history, vectors, SQL cache, and workflow telemetry |
| React, TypeScript, and Vite | Chat UI and Graph View in `frontend/` |

```text
src/text_to_sql/
├── app.py          FastAPI entry point
├── init_db.py      Sample database CLI
├── agents/         Groq client, answer generation, embeddings, and token counting
├── api/            System, conversation, and query routes
├── auth/           Workspace-header validation
├── config/         Environment settings and limits
├── observability/  Run events, elapsed time, and model token usage
├── storage/        College data, chat history, vectors, and SQL cache
├── validation/     SQL syntax, schema, and read-only safeguards
└── workflows/      Request pipeline, LangGraph, and hybrid memory ranking
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Required for model calls | Groq credentials |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | SQL generation and answer model |
| `GROQ_TIMEOUT_SECONDS` | `120` | Timeout per Groq call |
| `DATABASE_PATH` | `data/college.db` | College SQLite file |
| `STATE_DB_PATH` | `data/state.db` | Conversations, vectors, cache, and tracking |
| `MEMORY_EMBEDDINGS_ENABLED` | `true` | Enable local semantic search alongside keyword matching |
| `CHAT_CONTEXT_MAX_TOKENS` | `4096` | Shared budget for recent turns and retrieved examples |
| `MAX_GENERATION_ATTEMPTS` | `3` | Total attempts per generation stage |
| `QUERY_REQUESTS_PER_MINUTE` | `12` | Accepted requests per minute per backend process |
| `QUERY_TIMEOUT_SECONDS` | `5` | SQLite query timeout |
| `MAX_RESULT_ROWS` | `200` | Maximum rows returned per query |
| `QUERY_CACHE_TTL_SECONDS` | `86400` | SQL and answer cache lifetime in seconds. Use `0` to disable both. |
| `CORS_ORIGINS` | Local Vite origins | Allowed frontend origins |

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
npm.cmd --prefix frontend run build
```

Backend tests are grouped into unit, workflow, and integration suites. Model test doubles keep the suite independent of API credentials and embedding downloads.
