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

The app turns a question about a sample college database into a validated, read-only SQLite query. Chat returns a plain-language answer based on the query results. Graph View shows how the request traveled through the system. The sample database has 300 students with 10 student columns and related departments, courses, enrollments, and employees.

- `data/college.db` contains the college data. Application queries open it read-only.
- `data/state.db` stores conversations, run events, telemetry, and the SQL and answer caches.
- The browser workspace ID scopes saved chats and retrieval. This is a local demo with an anonymous workspace ID.

## Workflow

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

FastAPI creates the tracked run and streams events to React. LangGraph controls schema loading, cache lookup, SQL generation, validation, and retries. The surrounding Python pipeline loads memory, executes validated SQL, and invokes the answer agent for chat requests. The direct query API can return SQL and rows without an answer-generation call.

Edit the SQL and answer system prompts in `src/prompts/system.yaml`, then restart FastAPI. Each prompt has its own cache revision so a text change refreshes the affected model output.

Chat messages show **User** and **Student Assistant** with local timestamps. Groq answers stream into the chat as text arrives. Cached and locally formatted answers appear progressively without another model call.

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
| Grounded answer | Uses the original question, executed SQL, returned rows, and relevant chat context to write the final answer. |

Memory retrieval, token counting, validation, execution, caching, and tracking are application components. They follow code-defined rules. Generation and SQL-validation retries share one bounded attempt budget. Answer generation has its own bounded attempt budget.

### Semantic cache decisions

The first 100 unexpired successful question-cache entries in the workspace are semantic-search candidates. The top three are checked by a local duplicate-question classifier in both directions. Both equivalence scores must reach 0.95. Different numeric or quoted values and overlength question pairs are rejected before verification. A merely related or uncertain match provides context and requires fresh SQL. These are learned model scores, not a guarantee that every paraphrase is equivalent; conservative misses are expected. Test representative questions for your domain before lowering any threshold.

Standalone questions share a workspace cache scope across conversations. Context-dependent follow-ups retain their conversation scope and bypass cache reuse. SQL cache lookup still checks the current database catalog, model, and prompt revision. Every reused query passes validation and executes against current rows. Answer reuse additionally requires the same SQL and complete result evidence. Accepted paraphrases receive their own cache entries, making later exact repeats cheaper. Existing conversations and caches are preserved; older entries with a different history scope may need one fresh generation.

`src/retrieval/semantic.py` implements retrieval and equivalence checks. It uses [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) and the documented [Quora duplicate-question cross-encoder](https://sbert.net/docs/cross_encoder/pretrained_models.html). The models are `all-MiniLM-L6-v2` and `quora-distilroberta-base`. They operate on whole questions. There is no document chunking or external vector database. Model weights live in `data/semantic_models`; workspace-scoped vectors live in the `memory_embeddings` table in `data/state.db`.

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
├── app.py          FastAPI entry point
├── init_db.py      Sample database CLI
├── agents/         Groq client, answer generation, and token counting
├── prompts/        YAML system prompts for SQL generation and answers
├── api/            System, conversation, and query routes
├── auth/           Workspace-header validation
├── config/         Environment settings and limits
├── observability/  Run events, elapsed time, and model token usage
├── retrieval/      Local semantic models, hybrid ranking, and equivalence checks
├── storage/        College data, chat history, and caches
├── validation/     SQL syntax, schema, and read-only safeguards
└── workflows/      Request pipeline, LangGraph, and conversation matching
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
