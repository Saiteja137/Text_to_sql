# Configuration Guide

This guide documents all configuration variables, application constants, storage locations, security classifications, and startup validation rules for the local multi-agent chatbot.

## Summary: Before vs. After Refactoring

| Metric | Before | After | Reduction / Notes |
| --- | ---: | ---: | --- |
| Variables in `.env.example` | **70** | **12** | **82.9% reduction** — `.env.example` retains only secrets and environment-specific paths/origins |
| Non-sensitive tuning defaults | Scattered across `.env.example` | Centralized in `src/config/constants.py` & `src/config/*_policy.py` | Runtime env overrides remain supported where needed |
| Startup cross-field validation | Per-field bounds only | `validate_settings()` in `src/config/settings.py` | Validates overlap, top-k/candidate-k, and workflow timeout invariants |

### Why Non-Sensitive Settings Were Moved to Code-Level Configuration
1. **Least-exposure `.env`**: Keeping `.env` focused on credentials (`GROQ_API_KEY`), IdP keys/grants (`AUTH_JWKS_JSON`, `AUTH_SUBJECT_GRANTS`), and host paths prevents accidental misconfiguration and keeps secrets separate from application tuning.
2. **Versioned, type-safe defaults**: Placing chunking, retrieval top-k, retry delays, circuit-breaker thresholds, cache TTLs, and guardrail limits in typed Python dataclasses (`src/config/*_policy.py`) and `src/config/constants.py` ensures defaults are tested, validated in `__post_init__`, and tracked in Git.
3. **Runtime override compatibility**: All policy dataclasses and `load_settings()` continue to honor explicit environment overrides if an operator needs to tune behavior locally without code edits.

---

## 1. Environment Variables (`.env` / `.env.example`)

| Variable | Default | Type | Security | Purpose & Impact |
| --- | --- | --- | --- | --- |
| `GROQ_API_KEY` | `""` (required for live LLM calls) | `str` | **Sensitive** | API credential for Groq LLM inference. Never commit or log. |
| `GROQ_MODEL` | `"openai/gpt-oss-120b"` | `str` | Non-sensitive | Primary reasoning/SQL model ID. Changing affects SQL accuracy, latency, and token cost. |
| `DATABASE_PATH` | `"data/college.db"` | `Path` | Non-sensitive | Path to local SQLite business database (opened read-only for queries). |
| `STATE_DB_PATH` | `"data/state.db"` | `Path` | Non-sensitive | Path to SQLite state DB storing sessions, checkpoints, caches, traces, and feedback. |
| `DOCUMENT_INDEX_PATH` | `"data/document_index.db"` | `Path` | Non-sensitive | Path to local vector/FTS5 document index (`sqlite-vec`). |
| `SEMANTIC_MODEL_PATH` | `"data/semantic_models"` | `Path` | Non-sensitive | Local directory holding Sentence Transformers weights downloaded via `src.retrieval.setup`. |
| `AUTH_ISSUER` | `""` | `str` | Non-sensitive | Expected JWT `iss` claim for identity verification. |
| `AUTH_AUDIENCE` | `""` | `str` | Non-sensitive | Expected JWT `aud` claim for API access. |
| `AUTH_JWKS_URL` | `""` | `str` | Non-sensitive | HTTPS/local JWKS endpoint for verifying JWT signatures. |
| `AUTH_JWKS_JSON` | `""` | `str` | **Sensitive** | Inline JWKS JSON keyset (primarily for local/offline JWT verification). |
| `AUTH_SUBJECT_GRANTS` | `""` | `str` (JSON) | **Sensitive** | Server-side mapping of user subjects to RBAC roles, department IDs, and document groups. |
| `CORS_ORIGINS` | `"http://localhost:5173,http://127.0.0.1:5173"` | `list[str]` | Non-sensitive | Comma-separated allowed frontend origins. Restrict to local dev/preview origins. |

---

## 2. Core Application Constants & Settings (`src/config/constants.py`, `src/config/settings.py`)

All variables below are **Non-sensitive**, have defaults defined in `src/config/constants.py`, and support optional runtime environment overrides:

| Variable | Default | Type | Recommended Range | Impact of Changing |
| --- | --- | --- | --- | --- |
| `SHARED_DOCUMENT_PRINCIPAL` | `"audience:chat"` | `str` | Fixed constant | Default ACL principal granted to shared chat documents. |
| `AUTH_TOKEN_TYPE` | `"at+jwt"` | `str` | `"at+jwt"` or `"JWT"` | Enforced JWT `typ` header during token verification. |
| `AUTH_MAX_TOKEN_SECONDS` | `3600` | `int` | `60` – `86400` | Maximum accepted JWT lifetime; shorter windows reduce replay risk. |
| `GROQ_TIMEOUT_SECONDS` | `120.0` | `float` | `10` – `120` | Per-request HTTP timeout to Groq API. |
| `MAX_GENERATION_ATTEMPTS` | `3` | `int` | `1` – `3` | SQL/answer correction attempts per turn; higher values improve recovery at higher latency/cost. |
| `ROUTER_MIN_CONFIDENCE` | `0.75` | `float` | `0.5` – `0.9` | Minimum classifier confidence before falling back to clarification. |
| `WORKFLOW_TIMEOUT_SECONDS` | `30.0` | `float` | `10` – `120` | Overall per-turn deadline; must be `>=` retrieval and answer timeouts. |
| `WORKFLOW_RETRIEVAL_SECONDS` | `16.0` | `float` | `5` – `60` | Time budget for SQL/RAG branches. |
| `WORKFLOW_ANSWER_SECONDS` | `10.0` | `float` | `3` – `30` | Time budget for Grounded Answer Agent synthesis. |
| `QUERY_TIMEOUT_SECONDS` | `5.0` | `float` | `1` – `30` | SQLite read-only execution timeout via progress handler. |
| `MAX_RESULT_ROWS` | `200` | `int` | `25` – `1000` | Maximum rows returned per SQL query before truncation flag is set. |
| `CHAT_CONTEXT_MAX_TOKENS` | `4096` | `int` | `1024` – `16384` | Token budget for conversation history and memory retrieval. |
| `MEMORY_RETENTION_DAYS` | `30` | `int` | `1` – `365` | Retention window before expired turns are pruned on startup. |
| `QUERY_CACHE_TTL_SECONDS` | `86400` | `int` | `0` – `604800` | Cache lifetime (`0` disables caching). |
| `QUERY_REQUESTS_PER_MINUTE` | `12` | `int` | `5` – `300` | Per-user admission limit per minute. |
| `SEMANTIC_RETRIEVAL_ENABLED` | `true` | `bool` | `true` / `false` | Enables local embedding models for memory and semantic cache. |
| `DOCUMENT_CHUNK_TOKENS` | `180` | `int` | `100` – `512` | Target token size per document chunk (`> DOCUMENT_CHUNK_OVERLAP`). |
| `DOCUMENT_CHUNK_OVERLAP` | `30` | `int` | `0` – `100` | Token overlap between adjacent chunks (`< DOCUMENT_CHUNK_TOKENS`). |
| `DOCUMENT_EMBED_BATCH_SIZE` | `32` | `int` | `8` – `128` | Batch size for local embedding generation. |
| `DOCUMENT_MAX_FILE_MB` | `25` | `int` | `1` – `100` | Maximum ingested file size in MB. |
| `DOCUMENT_MAX_CHUNKS` | `5000` | `int` | `100` – `50000` | Maximum chunks per document index. |
| `RAG_TOP_K` | `6` | `int` | `2` – `15` | Final passages passed to Answer Agent (`<= RAG_CANDIDATE_K`). |
| `RAG_CANDIDATE_K` | `24` | `int` | `10` – `100` | Initial hybrid candidates fetched prior to reranking. |
| `RAG_CONTEXT_TOKENS` | `900` | `int` | `300` – `3000` | Maximum tokens of document context sent to synthesis. |
| `RAG_MIN_COSINE` | `0.45` | `float` | `0.2` – `0.8` | Minimum semantic cosine similarity threshold for chunk inclusion. |
| `DOCUMENT_SYNC_DIR` | `""` | `str` | Local directory | Optional directory for scheduled background document sync. |
| `DOCUMENT_SYNC_SOURCE_ID` | `"company"` | `str` | Non-empty string | Source namespace for synced documents. |
| `DOCUMENT_SYNC_INTERVAL_SECONDS` | `0` | `int` | `0` or `60` – `86400` | Sync interval (`0` disables background polling). |

---

## 3. Policy Modules (`src/config/*_policy.py`)

All policy fields below are **Non-sensitive** (`SQL_APPROVED_COLUMNS` defines allowed schema projection and is also non-secret):

- **Model Gateway** ([model_policy.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/config/model_policy.py)): `GROQ_FAST_MODEL` (`""`), `GROQ_FALLBACK_MODEL` (`""`), `MODEL_MAX_RETRIES` (`2`), `MODEL_BASE_RETRY_SECONDS` (`1.0`), `MODEL_MAX_RETRY_WAIT_SECONDS` (`10.0`), `CIRCUIT_FAILURE_THRESHOLD` (`3`), `CIRCUIT_RECOVERY_SECONDS` (`30.0`), `TURN_TOKEN_BUDGET` (`16000`).
- **Quotas & Concurrency** ([quota_policy.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/config/quota_policy.py)): `MAX_CONCURRENT_REQUESTS` (`8`), `MAX_CONCURRENT_USER_REQUESTS` (`3`), `USER_TOKEN_QUOTA` (`200000`), `GLOBAL_TOKEN_QUOTA` (`1000000`), `USER_TOKEN_QUOTA_WINDOW_SECONDS` (`3600`), `PROVIDER_COOLDOWN_SECONDS` (`15.0`), `QUEUE_WAIT_SECONDS` (`0.0`).
- **Caching** ([cache_policy.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/config/cache_policy.py)): `CACHE_VERSION` (`"v2"`), `ALLOW_SEMANTIC_ANSWER_CACHE` (`true`), `ALLOW_PERSONALIZED_ANSWER_CACHE` (`false`), `SCHEMA_CACHE_TTL_SECONDS` (`300`), `CACHE_MIN_SEMANTIC_SCORE` (`0.95`), `CACHE_MIN_EQUIVALENCE_SCORE` (`0.95`).
- **Guardrails** ([guardrail_policy.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/config/guardrail_policy.py)): `GUARDRAIL_MAX_INPUT_CHARS` (`1000`), `GUARDRAIL_MAX_OUTPUT_CHARS` (`8000`), `GUARDRAIL_BLOCK_PROMPT_INJECTION` (`true`), `GUARDRAIL_BLOCK_JAILBREAK` (`true`), `GUARDRAIL_BLOCK_SENSITIVE_INPUT` (`true`), `GUARDRAIL_REDACT_SENSITIVE_OUTPUT` (`true`), `GUARDRAIL_ENFORCE_GROUNDING` (`true`), `GUARDRAIL_ENFORCE_CITATIONS` (`true`).
- **Human-in-the-Loop** ([hitl_policy.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/config/hitl_policy.py)): `HITL_ENABLED` (`true`), `HITL_ESCALATE_ON_CONFLICTS` (`true`), `HITL_ESCALATE_ON_REPEATED_FAILURES` (`true`), `HITL_FAILURE_THRESHOLD` (`2`), `HITL_TIMEOUT_SECONDS` (`900`).
- **Observability & Alerts** ([observability_policy.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/config/observability_policy.py)): `LOG_LEVEL` (`"INFO"`), `LOG_FORMAT` (`"json"`), `REDACT_SENSITIVE_LOGS` (`true`), `ALERT_MAX_ERROR_RATE` (`0.25`), `ALERT_MAX_P95_LATENCY_MS` (`10000.0`), `ALERT_MAX_GUARDRAIL_VIOLATIONS` (`10`), `ALERT_MAX_LLM_RETRY_RATE` (`0.35`), `ALERT_MAX_ESTIMATED_COST_USD` (`10.0`), `ALERT_MIN_CACHE_HIT_RATIO` (`0.0`), `ALERT_MIN_REQUESTS` (`5`).
- **Cost Rates** ([cost.py](file:///c:/Users/saite/OneDrive/Desktop/Text_to_sql/src/observability/cost.py)): `LLM_COST_INPUT_PER_1M` (`0.20`), `LLM_COST_OUTPUT_PER_1M` (`0.60`).

---

## 4. Startup Validation & Security Best Practices

- **Startup Validation**: `load_settings()` validates individual numeric bounds via `_integer_setting` / `_float_setting`, dataclass `__post_init__` checks, and cross-field invariants via `validate_settings()` (`DOCUMENT_CHUNK_OVERLAP < DOCUMENT_CHUNK_TOKENS`, `RAG_TOP_K <= RAG_CANDIDATE_K`, workflow branch timeouts `<= WORKFLOW_TIMEOUT_SECONDS`).
- **Security Precautions**:
  - Never commit `.env` or real `GROQ_API_KEY` / `AUTH_JWKS_JSON` / `AUTH_SUBJECT_GRANTS` values to version control.
  - Keep `REDACT_SENSITIVE_LOGS=true` in local and shared environments so structured logs and traces mask API keys, JWTs, Bearer tokens, emails, and SSNs.
  - Keep `ALLOW_PERSONALIZED_ANSWER_CACHE=false` so user-scoped answers are never served across different roles or tenants.
