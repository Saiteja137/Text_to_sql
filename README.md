# College Text-to-SQL

## Project Overview

A production-standard, locally executable **multi-agent chatbot** that answers natural-language questions over structured SQLite business data (`data/college.db`), unstructured company documents (`data/document_index.db`), or both in parallel.

Key capabilities:
- **Multi-Agent Orchestration**: Intent Router dispatches **SQL Agent**, **RAG Agent**, or parallel **Hybrid** execution into a **Grounded Answer Agent** with strict citation verification.
- **Security & Access Control**: JWT/JWKS authentication, RBAC (`data_admin`, `department_analyst`, `chat_reader`), SQLite row-level department views, document-level ACLs, and centralized input/tool/output guardrails.
- **Resilience & Performance**: Centralized Model Gateway (tiered routing, jittered retries, circuit breakers, fallbacks, token budgets), per-user/global quotas with bounded queuing, read-only SQLite connection pooling, WAL mode, async I/O, SSE disconnect detection, and run cancellation.
- **Memory, Caching & Knowledge Freshness**: Multi-turn session memory with summarization and checkpoint recovery, versioned SQL/answer/semantic caching, and hash-based incremental document/schema freshness invalidation.
- **Human-in-the-Loop & Observability**: Escalation pause/approval/rejection workflow, structured JSON logs with PII/secret redaction, OpenTelemetry spans, Prometheus `/metrics`, local HTML dashboard, configurable alerts, user feedback, and a golden evaluation suite.

For detailed guides, see:
- [Local Setup & Running Guide](docs/LOCAL_SETUP.md)
- [Full End-to-End Architecture Diagram](docs/ARCHITECTURE_DIAGRAM.md)
- [Project Details](docs/PROJECT_DETAILS.md)
- [Complete File-by-File Reference](docs/FILE_REFERENCE.md)
- [Configuration Guide](docs/CONFIGURATION_GUIDE.md)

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
.\.venv\Scripts\python.exe -m src.init_db
.\.venv\Scripts\python.exe -m src.retrieval.setup
.\.venv\Scripts\python.exe -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
```

Keep that terminal running. [Swagger UI](http://127.0.0.1:8000/) opens at the backend root. [Health](http://127.0.0.1:8000/api/health) checks whether FastAPI can read the college database.

The retrieval setup command downloads two local models once into `data/semantic_models`. Startup loads them from disk. Question lookup makes no model-download request or Groq request. If the files are missing or loading fails, the backend logs a warning and Graph View explicitly reports keyword-only retrieval. Restart after installing the models.

In a second terminal:

```powershell
npm.cmd --prefix frontend install
npm.cmd --prefix frontend run dev
```

Open [Chat](http://127.0.0.1:5173/). Try **How many students are enrolled in each program?**, then **Which of those programs has the highest average GPA?**. Use **Graph View** to inspect SQL, returned rows, retries, timings, and token counts for either turn. If Vite reports `ECONNREFUSED 127.0.0.1:8000`, check that FastAPI is running on port 8000.

Press **Enter** to send a question and **Shift+Enter** for a new line. In Graph View, hover over or select **Read SQLite schema** to see the compact schema snapshot prepared for that request.

## What the project does

The app answers questions about a sample college database, company documents shared with chat, or both. Chat returns a plain-language answer grounded in the available evidence. Graph View shows how the request traveled through the system. The sample database has 300 students with 10 student columns and related departments, courses, enrollments, and employees.

Run just the SQL Agent with the existing database and Groq settings:

```powershell
.\.venv\Scripts\python.exe -m src.agents.sql_agent "How many employees are in each department?"
```

The command returns JSON evidence with the validated query, rows, truncation indicator, execution status, and source metadata. It does not require a chat session. From Python, call `run_sql_agent` with a `SqlAgentInput`, settings, and an injected SQL generator. SQLite 3.37 or newer is required. The default policy grants specific demo columns and excludes student and employee email addresses and employee salary. Set `SQL_APPROVED_COLUMNS` to a JSON object of table names and explicit column lists to replace those grants for your dataset. Keep the policy server-owned. Query preparation and execution use the same read-only authorizer and bind values separately from the SQL. [SQLite authorization callbacks](https://sqlite.org/c3ref/set_authorizer.html)

- `data/college.db` contains the college data. Application queries open it read-only.
- `data/state.db` stores conversations, run events, telemetry, and the SQL and answer caches.
- The browser workspace ID scopes saved chats and retrieval. This is a local demo with an anonymous workspace ID.

## SQL branch workflow

```mermaid
flowchart TD
    question(["Question in Chat"])
    api["FastAPI accepts request"]
    questionCache["Match cached questions"]
    recent["Load recent chat turns"]
    saved[("Saved workspace turns")]
    keyword["Semantic vectors + BM25 keywords"]
    equivalent["Local bidirectional equivalence check"]
    context["Rank and fit context"]
    schema["Read SQLite schema"]
    cache{"Question has cached SQL?"}
    sqlAgent["Generate and evaluate SQL"]
    validate{"SQL passes checks?"}
    retry{"Retry budget remains?"}
    savedSql["Cache validated SQL"]
    execute["Execute read-only SQL"]
    answerCache{"Matching cached answer?"}
    answerAgent["Write grounded answer"]
    result(["Answer and trace"])
    failure(["Report last error"])

    question --> api --> questionCache --> equivalent --> recent --> context
    saved --> recent
    saved --> keyword --> context
    context --> cache
    cache -->|"Hit"| validate
    cache -->|"Miss"| schema --> sqlAgent --> validate
    sqlAgent -->|"Transient failure"| retry
    validate -->|"Rejected"| retry
    retry -->|"Yes"| sqlAgent
    retry -->|"No"| failure
    validate -->|"Passed"| savedSql --> execute --> answerCache
    answerCache -->|"Same results"| result
    answerCache -->|"Miss or changed rows"| answerAgent --> result
    answerAgent -->|"Retries exhausted"| failure
```

FastAPI creates the tracked run and streams events to React. An outer LangGraph runs the selected evidence agents, joins their results, and then invokes the Grounded Answer Agent. The SQL Agent keeps its own LangGraph for schema loading, cache lookup, SQL generation, validation, and retries. The direct SQL query API can return SQL and rows without an answer-generation call.

Edit the SQL, routing, and evidence selection prompts in `src/prompts/system.yaml`, then restart FastAPI. Changes to the SQL prompt refresh its cache scope.

Chat messages show **User** and **Student Assistant** with local timestamps. Progress streams while the request runs. The full answer is published once the evidence and citations are checked, then appears progressively in chat.

Greetings, thanks, and requests for help receive a local chat reply. If the model identifies a question that the college database cannot answer, chat responds with examples of supported questions. Invalid generated SQL and transient provider failures follow the existing retry rules.

SQL checks combine parsing, live schema resolution, and read-only policy. SQLite also enforces a read-only connection, an authorizer, a time limit, and a row limit. A cache hit still passes validation and executes against current data. Exact repeats and recognized equivalent count questions can reuse an answer across chats in the same workspace when the relevant context, schema, SQL, and complete results match. For example, “How many employees are in each department?” and “Staff count per department” share a cache entry. The answer agent formats these department counts directly from the returned rows, including the unit. A data change produces a fresh answer.

## Conversation memory

Each saved turn is a single retrieval record. Its question is the search text, with relevant SQL attached as context. The app preserves the full transcript. Each model request receives distinct, relevant context within the conversation budget.

1. Select relevant recent turns and anchor follow-ups such as “those students” to the preceding topic.
2. Search up to 300 recent successful turns in the same browser workspace. Combine sentence-embedding cosine similarity with BM25 keyword ranking. This retrieves related meanings even when phrasing changes. Lexical and spelling overlap remain useful for typos.
3. Add up to three distinct examples if they fit the context budget. Omit repeated questions, duplicate SQL, and suspicious stored turns.
4. Package the question, schema, and selected context as JSON data under a fixed system prompt. The answer agent uses fresh rows for facts and prior questions for references.

The API blocks detected prompt-control instructions and recognized credentials in submitted questions. Before each model call, structured context is scrubbed. SQL and relevance feedback pass an output safety check before the workflow uses them. Answer streaming releases checked text at punctuation or line breaks, keeps unfinished text buffered, and checks the completed reply. Cached replies are checked again before reuse. SQLite validation and read-only execution separately enforce the query policy.

Short-term and long-term memory both use the saved SQLite transcript. Graph View shows recent-history and long-term retrieval timings separately.

### How the app reduces LLM cost

| Component | How it reduces cost |
| --- | --- |
| SQL cache | Reuses validated SQL for a matching question and schema, skipping SQL generation. |
| Question cache | Checks successful questions in the same workspace as soon as a question arrives. A partial match passes one earlier question and the shared keywords as context. An exact answer match skips answer generation after the SQL and fresh results are verified. |
| Conversational memory | Retains the facts and references needed to understand follow-up questions without reconstructing the entire chat. |
| Hybrid retrieval | Combines local semantic embeddings and BM25 keywords to find relevant questions in the current chat and across sessions in the same workspace. Embeddings are saved in SQLite and reused. |
| Local equivalence model | Checks whether both questions request equivalent information before reusing SQL. No Groq request is made for this check. |

The question cache searches by meaning as well as keywords. Related questions supply context. Equivalent requests can reuse SQL and answers after the local equivalence check, workspace isolation, catalog checks, and fresh result verification. Changing a year or requesting a different measure requires a new query. Context-dependent follow-ups use the selected conversation history.

## Agents and orchestration

This is an **orchestrated, workflow-based application**. LangGraph follows predefined branches and retry rules. The surrounding pipeline controls when SQL executes and when Chat receives an answer.

There are **two LLM roles**, both using Groq and defaulting to `openai/gpt-oss-120b`:

| LLM role | Responsibility |
| --- | --- |
| SQL generation and relevance | Uses the question, schema, and retrieved context to produce structured SQL and a relevance decision in one call. On SQL retries it receives the rejected SQL and validation error. |
| Grounded answer | Formats exact SQL values and quotes relevant document passages selected for the current question. |

Memory retrieval, token counting, validation, execution, caching, and tracking are application components. They follow code-defined rules. Generation and SQL-validation retries share one bounded attempt budget. Answer generation has its own bounded attempt budget.

### Semantic cache decisions

The first 100 unexpired successful question-cache entries in the workspace are semantic-search candidates. The top three are checked by a local duplicate-question classifier in both directions. Both equivalence scores must reach 0.95. Different numeric or quoted values and overlength question pairs are rejected before verification. A merely related or uncertain match provides context and requires fresh SQL. These are learned model scores, not a guarantee that every paraphrase is equivalent; conservative misses are expected. Test representative questions for your domain before lowering any threshold.

Standalone questions share a workspace cache scope across conversations. Context-dependent follow-ups retain their conversation scope and bypass cache reuse. SQL cache lookup still checks the current database catalog, model, and prompt revision. Every reused query passes validation and executes against current rows. Answer reuse additionally requires the same SQL and complete result evidence. Accepted paraphrases receive their own cache entries, making later exact repeats cheaper. Existing conversations and caches are preserved; older entries with a different history scope may need one fresh generation.

`src/retrieval/semantic.py` implements retrieval and equivalence checks over whole conversation questions. Model weights live in `data/semantic_models` and workspace-scoped conversation vectors live in the `memory_embeddings` table in `data/state.db`. Company document vectors use their own index. [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) · [Quora duplicate-question cross-encoder](https://sbert.net/docs/cross_encoder/pretrained_models.html)

## Ingest company documents

Install `requirements.txt`, then set up the local models once if they are missing. Run the ingestion command against a trusted source directory. Keep the same source ID when rerunning that collection.

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.setup
.\.venv\Scripts\python.exe -m src.retrieval.documents.ingest .\data\company_docs --source-id company-handbook --allow group:employees
```

The command scans the directory recursively for PDF, DOCX, UTF-8 TXT, and Markdown. It extracts text, preserves PDF page numbers and bookmarks, and uses section headings from Word and Markdown. It embeds token windows locally. Page and section fields are empty where the format or parser cannot supply a reliable location. Scanned PDF pages need OCR before ingestion. [pypdf text extraction](https://pypdf.readthedocs.io/en/latest/user/extract-text.html) · [python-docx documents](https://python-docx.readthedocs.io/en/latest/api/document.html)

Use repeated `--allow` flags for collection defaults. Supply `--permissions .\access.json` for per-file overrides. For example, `{"finance/travel.pdf":["group:finance"],"draft.md":[]}` grants finance access to one document and leaves the draft inaccessible. With no grants, indexed documents are inaccessible through the document reader. Permission names are trusted inputs from the operator and must match the principals used by the eventual authenticated retrieval service.

Vectors and metadata live in `data/document_index.db` by default. The document reader checks permissions on the current version. Raw bytes are hashed on each scan. Unchanged files skip parsing and embedding, and duplicate content shares vectors with separate document metadata and grants. Changed content publishes a new version atomically. Per-file errors appear in the report and give the command a nonzero exit code. Reruns update files that are present. Source deletion reconciliation is a separate operation. [sqlite-vec Python integration](https://alexgarcia.xyz/sqlite-vec/python.html)

| Setting | Default |
| --- | --- |
| `DOCUMENT_INDEX_PATH` | `data/document_index.db` |
| `DOCUMENT_CHUNK_TOKENS` | 180 model tokens per chunk |
| `DOCUMENT_CHUNK_OVERLAP` | 30 model tokens |
| `DOCUMENT_EMBED_BATCH_SIZE` | 32 chunks |
| `DOCUMENT_MAX_FILE_MB` | 25 MiB per source file |
| `DOCUMENT_MAX_CHUNKS` | 5,000 chunks per source file |

Use a separate index path when switching to an embedding model with a different vector dimension.

## Retrieve document evidence with the RAG Agent

```powershell
.\.venv\Scripts\python.exe -m src.agents.rag_agent "What expenses can I claim for a work trip?" --principal group:employees --source-id company-handbook
```

The RAG Agent returns ranked passages, retrieval scores, document versions, section or page locators, citations, and an outcome. Use `run_rag_agent(RagAgentInput(...), index=..., embedder=...)` from Python and merge the returned result into `MultiAgentState`. The agent runs independently of SQL and answer generation. The CLI is for trusted local operators. An application caller must supply verified principals, and a request without principals has no document access.

Search combines the existing cosine vector index with SQLite FTS5 keyword ranking. Both searches restrict candidates to the caller's grants, any requested metadata, and the current embedding revision. Existing indexes receive a keyword backfill automatically when opened. Use `--source-id`, `--document-id`, `--path`, `--page`, `--section`, or `--version` to narrow the search. The agent blends candidate ranks, reranks by relevance and query coverage, removes redundant passages, and keeps intact excerpts within the context budget. A weak match or an empty result returns `no_evidence`. Relevance scores describe retrieval confidence. A downstream answer agent still needs to verify that the passages support its claims. [SQLite FTS5](https://sqlite.org/fts5.html) · [sqlite-vec search](https://alexgarcia.xyz/sqlite-vec/features/knn.html)

| Setting | Default |
| --- | --- |
| `RAG_TOP_K` | At most 6 returned passages |
| `RAG_CANDIDATE_K` | Up to 24 candidates from each search |
| `RAG_CONTEXT_TOKENS` | 900 model tokens across passage text |
| `RAG_MIN_COSINE` | 0.45 for semantic-only matches |

## Intent routing

Every accepted query receives one of six routes in the run's `routing` event and in `MultiAgentState.routing`.

| Route | Required action |
| --- | --- |
| `SQL_ONLY` | Read structured database evidence. |
| `RAG_ONLY` | Read company document evidence. |
| `HYBRID` | Run both agents in parallel when independent, or pass evidence from the first lookup to its dependent lookup. |
| `GENERAL` | Reply locally to a supported conversational message. |
| `CLARIFICATION` | Ask for the detail needed to continue. |
| `OUT_OF_SCOPE` | Explain the supported scope. |

Clear requests use local rules. Uncertain requests use one structured Groq classification call with the approved table names and up to two relevant recent questions from the same session. A confidence below `ROUTER_MIN_CONFIDENCE` (default 0.75), an invalid plan, or a classifier failure leads to clarification. Validation checks explicit dates, numbers, and quoted filters in mixed plans. A dependent plan preserves the fact that must come from the other source before it can run.

## Multi-agent execution

To enable document answers in the demo chat, ingest a directory of documents approved for every chat visitor. The server supplies the fixed `audience:chat` permission. Private group grants require a trusted caller with verified principals.

```powershell
.\.venv\Scripts\python.exe -m src.retrieval.documents.ingest .\data\shared_docs --source-id shared-handbook --allow audience:chat
```

Each retrieval branch writes to its own state field. The synchronization step collects both outcomes before answer generation. If a prerequisite fails or lacks usable evidence, the dependent lookup is skipped. An independent branch may still supply enough evidence for a partial answer.

The Grounded Answer Agent formats database rows directly, preserves exact numbers, and distinguishes no matching rows from a returned zero. For documents, Groq selects from existing passage IDs through a structured response. The agent validates the IDs and quotes the selected passages verbatim. The response separates database evidence and document excerpts, includes source version and location when available, and reports missing evidence. It flags possible disagreements only when the cited statements have comparable wording with differing values or opposing stances. It leaves the disagreement unresolved. [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs)

| Setting | Default |
| --- | ---: |
| `WORKFLOW_TIMEOUT_SECONDS` | 30 seconds for routing and agent work |
| `WORKFLOW_RETRIEVAL_SECONDS` | 16 seconds per retrieval branch, within the remaining turn budget |
| `WORKFLOW_ANSWER_SECONDS` | 10 seconds for answer generation, within the remaining turn budget |

Retrieval reserves up to a third of the turn, capped by the answer budget, for synthesis. The process admits up to eight simultaneous agent operations. Timed-out work cannot publish a late result, and provider retries respect the remaining time. The existing API admission and SQL retry limits still apply.

LangGraph stores per-request checkpoints in `STATE_DB_PATH`. A trusted Python caller can resume an interrupted turn within its original deadline by supplying the same request and access scope. Resuming document evidence also requires current access and version verification. The API starts new turns and streams progress. Automatic worker recovery remains part of the durable serving plan. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

In Graph View, select **Match cached questions** to see the retrieval method, candidate question, similarity score, equivalence score, and acceptance or rejection reason. Missing semantic models are reported as lexical retrieval rather than a semantic hit.

## Tools and project structure

| Tool | Where it is used |
| --- | --- |
| FastAPI and Uvicorn | HTTP routes, Swagger, rate limits, and event streaming in `api/` and `app.py` |
| LangGraph | SQL workflow and conditional retries in `workflows/langgraph_workflow.py` |
| Groq SDK | The two LLM roles in `agents/` |
| tiktoken | Conversation context budgeting in `agents/chat_context.py` |
| SQLGlot and SQLite | SQL parsing, schema checks, and read-only policy in `validation/` and `storage/database.py` |
| SQLite | Chat history, caches, and workflow telemetry |
| Sentence Transformers | Local sentence embeddings and duplicate-question classification in `retrieval/` |
| React, TypeScript, and Vite | Chat UI and Graph View in `frontend/` |

```text
src/
├── app.py          FastAPI entry point, middleware, and lifespan
├── init_db.py      Sample database CLI
├── agents/         SQL, RAG, Grounded Answer agents, Model Gateway, and token counting
├── prompts/        YAML system prompts for SQL generation, routing, and answers
├── api/            System, conversation, query, and observability routes
├── auth/           JWT verification, RBAC grants, workspace scope, and quotas
├── config/         Environment settings and policy dataclasses
├── eval/           Golden dataset evaluation runner
├── observability/  Structured JSON logging, OTel spans, Prometheus metrics, cost, and alerts
├── retrieval/      Local semantic models, document ingestion, hybrid ranking, and equivalence
├── storage/        College SQLite DB, connection pool, chat history, memory, and caches
├── validation/     SQLGlot/SQLite safety and centralized input/output guardrails
└── workflows/      Request pipeline, LangGraph orchestration, and memory retrieval
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Required for model calls | Groq credentials |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | SQL generation and answer model |
| `GROQ_TIMEOUT_SECONDS` | `120` | Timeout per Groq call |
| `DATABASE_PATH` | `data/college.db` | College SQLite file |
| `STATE_DB_PATH` | `data/state.db` | Conversations, caches, and tracking |
| `CHAT_CONTEXT_MAX_TOKENS` | `4096` | Shared budget for recent turns and retrieved examples |
| `MAX_GENERATION_ATTEMPTS` | `3` | Total attempts per generation stage |
| `QUERY_REQUESTS_PER_MINUTE` | `12` | Accepted requests per minute per backend process |
| `QUERY_TIMEOUT_SECONDS` | `5` | SQLite query timeout |
| `MAX_RESULT_ROWS` | `200` | Maximum rows returned per query |
| `QUERY_CACHE_TTL_SECONDS` | `86400` | Question context, SQL, and answer cache lifetime in seconds. Use `0` to disable caching. |
| `SEMANTIC_RETRIEVAL_ENABLED` | `true` | Use local meaning-based memory and question-cache retrieval |
| `SEMANTIC_MODEL_PATH` | `data/semantic_models` | Models downloaded by `python -m src.retrieval.setup` |
| `CORS_ORIGINS` | Local Vite origins | Allowed frontend origins |

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
npm.cmd --prefix frontend run build
```

Backend tests are grouped into unit, workflow, and integration suites. Model test doubles keep the suite independent of API credentials.

To also test the actual local semantic models after setup (no Groq key required):

```powershell
$env:RUN_SEMANTIC_MODEL_TESTS = "1"
.\.venv\Scripts\python.exe -m unittest tests.integration.test_semantic_memory
Remove-Item Env:RUN_SEMANTIC_MODEL_TESTS
```


## End-to-End Multi-Agent Architecture

```mermaid
flowchart LR
    UI["React + Vite Frontend"] --> API["FastAPI Entry Layer<br/>Auth / RBAC / Quotas / Correlation IDs"]
    API --> InGuard["Input Guardrails<br/>Injection / PII / Length / Abuse"]
    InGuard --> Router["Intent Router<br/>Rules + Fast LLM"]
    Router -->|SQL_ONLY| SQL["SQL Agent<br/>Pool + Read-Only Authorizer"]
    Router -->|RAG_ONLY| RAG["RAG Agent<br/>sqlite-vec + FTS5 + ACLs"]
    Router -->|HYBRID| Parallel["Parallel SQL & RAG Branches"]
    Parallel --> SQL
    Parallel --> RAG
    SQL --> Answer["Grounded Answer Agent<br/>Citations + Cache + Memory"]
    RAG --> Answer
    Answer --> OutGuard["Output Guardrails & HITL Escalation"]
    SQL -.-> Gateway["Model Gateway<br/>Retries + Circuit Breaker + Fallback"]
    RAG -.-> Obs["Local Observability<br/>OTel + Prometheus /metrics + Alerts"]
    Answer -.-> Obs
    OutGuard --> UI
```

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/query` | Submit a natural-language query (`Idempotency-Key` supported, returns `202` + `run_id` & `correlation_id`) |
| `GET` | `/api/runs/{run_id}` | Fetch run snapshot, SQL/citations, and escalation status |
| `GET` | `/api/runs/{run_id}/events` | Server-Sent Events (SSE) progress stream with client disconnect detection |
| `POST` | `/api/runs/{run_id}/cancel` | Cancel an active queued/running/awaiting_approval run |
| `POST` | `/api/runs/{run_id}/retry` | Retry a failed or interrupted run |
| `POST` | `/api/runs/{run_id}/escalation` | Approve or reject a HITL escalation (`data_admin` / authorized actor) |
| `POST` | `/api/runs/{run_id}/feedback` | Submit `positive` / `negative` user feedback for an owned run |
| `GET` / `POST` | `/api/sessions` | List or create user-scoped chat sessions |
| `GET` | `/api/health` | Check SQLite business DB, state DB, and active runs |
| `GET` | `/api/schema` | Return role-filtered database schema |
| `GET` | `/api/freshness` | Check database and document index freshness timestamps |
| `GET` | `/metrics` | Prometheus text exposition (`0.0.4`) endpoint |
| `GET` | `/api/observability/summary` | JSON telemetry snapshot (`data_admin`) |
| `GET` | `/api/observability/alerts` | Evaluated local alert rules (`data_admin`) |
| `GET` | `/api/observability/traces/{run_id}` | Sanitized stage-by-stage execution trace & spans |
| `GET` | `/api/observability/dashboard` | Local interactive HTML monitoring dashboard |

## Local Monitoring & Evaluation

- **Local Dashboard**: Open `http://127.0.0.1:8000/api/observability/dashboard` or scrape `http://127.0.0.1:8000/metrics` with [observability/prometheus.yml](observability/prometheus.yml) and import [observability/grafana-dashboard.json](observability/grafana-dashboard.json) into local Grafana.
- **Golden Evaluation**: Run the offline golden evaluation suite across SQL, RAG, hybrid, follow-up, ambiguous, adversarial, and failure scenarios:

```powershell
.\.venv\Scripts\python.exe -m src.eval.evaluator --dataset eval/golden_dataset.json
```
