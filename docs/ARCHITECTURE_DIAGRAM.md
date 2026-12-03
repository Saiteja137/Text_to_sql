# Full End-to-End Architecture Diagram

```mermaid
flowchart TB
    subgraph Client["Frontend Layer (React 18 + TypeScript + Vite)"]
        UI["Chat UI (App.tsx)"]
        GV["Graph View (WorkflowDiagram.tsx)"]
        CM["Metrics Panel (ChatMetrics.tsx)"]
    end

    subgraph Entry["API Entry & Security Layer (FastAPI)"]
        MW["Observability Middleware<br/>X-Request-ID / X-Correlation-ID / OTel"]
        AUTH["Identity & RBAC (identity.py)<br/>JWT/JWKS + Server Role Grants"]
        QUOTA["Quota & Admission (quotas.py)<br/>Rate Limits + Token Quotas + Bounded Queue"]
    end

    subgraph Guardrails["Centralized Guardrails & Orchestration"]
        INGUARD["Input Guardrails (guardrails.py)<br/>Injection / Jailbreak / PII / Length / Abuse"]
        ROUTER["Intent Router (intent_router.py)<br/>Rules + Fast Classifier"]
        FAST["Fast Local Path<br/>GENERAL / CLARIFICATION / OUT_OF_SCOPE"]
        HITL["Human-in-the-Loop (hitl_policy.py)<br/>Escalation / Pause / Approve / Reject"]
    end

    subgraph Agents["Multi-Agent Execution (LangGraph)"]
        SQLAGENT["SQL Agent (sql_agent.py)<br/>Schema -> Gen -> SQLGlot -> SQLite Authorizer"]
        RAGAGENT["RAG Agent (rag_agent.py)<br/>sqlite-vec + FTS5 + Rerank + ACL Filter"]
        ANSWER["Grounded Answer Agent (answer_agent.py)<br/>Formatting + Evidence Selection + Citations"]
        GATEWAY["Model Gateway (model_gateway.py)<br/>Tiered Routing + Jittered Retries + Circuit Breaker + Fallback"]
    end

    subgraph State["Local Storage, Caching & Freshness (SQLite WAL)"]
        DB[("college.db<br/>Read-Only Pool + Row Views")]
        VDB[("document_index.db<br/>sqlite-vec + FTS5 + Doc Versions")]
        STATEDB[("state.db<br/>Sessions, Memory, Checkpoints, Caches, Spans, Feedback")]
    end

    subgraph Obs["Local Observability & Evaluation"]
        PROM["Prometheus /metrics & Grafana JSON"]
        DASH["Local HTML Dashboard (/api/observability/dashboard)"]
        ALERTS["Configurable Alert Evaluator"]
        EVAL["Golden Evaluation Harness (eval/golden_dataset.json)"]
    end

    UI -->|POST /api/query + SSE| MW --> AUTH --> QUOTA --> INGUARD --> ROUTER
    ROUTER -->|Local Reply| FAST --> ANSWER
    ROUTER -->|SQL_ONLY| SQLAGENT
    ROUTER -->|RAG_ONLY| RAGAGENT
    ROUTER -->|HYBRID| SQLAGENT & RAGAGENT
    SQLAGENT <--> GATEWAY
    RAGAGENT <--> VDB
    SQLAGENT <--> DB
    SQLAGENT & RAGAGENT --> ANSWER
    ANSWER --> HITL
    ANSWER <--> STATEDB
    MW & GATEWAY & ANSWER --> PROM & DASH & ALERTS
    HITL -->|Validated Response / SSE| UI
    UI --> GV & CM
    EVAL -.->|Validates 14 Metrics| Agents
```

## Request Lifecycle Walkthrough

1. **Ingress & Auth**: Every request receives `X-Request-ID` / `X-Correlation-ID` in `src/app.py`, authenticates via JWT/JWKS in `src/auth/identity.py`, and checks per-user/global concurrency, rate limits, and token budgets in `src/auth/quotas.py` (with optional bounded queuing).
2. **Input Guardrails & Routing**: `evaluate_input()` screens for prompt injection, jailbreaks, secrets, abuse, and length limits. `route_question()` chooses `SQL_ONLY`, `RAG_ONLY`, `HYBRID`, `GENERAL`, `CLARIFICATION`, or `OUT_OF_SCOPE`.
3. **Parallel Agent Execution**: `execute_agent_workflow()` runs SQL and RAG branches concurrently (or sequentially when dependent) with LangGraph checkpoints in `data/state.db`.
4. **Controlled Data Access**: SQL queries pass SQLGlot AST parsing, schema checks, and a read-only SQLite authorizer via `ReadOnlyConnectionPool` (with department views for `department_analyst`). RAG searches `document_index.db` filtered by verified user principals.
5. **Model Gateway**: All LLM calls go through `ModelGateway` (`fast`, `primary`, `fallback`), enforcing turn deadlines, token budgets, jittered retries, and circuit breakers.
6. **Grounded Synthesis, Output Guardrails & HITL**: `GroundedAnswerAgent` produces cited answers (`[S1]`, `[D1]`), `validate_final_response()` verifies grounding/citations/numbers, and `hitl_policy` escalates conflicts or repeated failures for human approval.
7. **Observability**: Every stage emits structured JSON logs (with PII/secret redaction), OpenTelemetry spans (`trace_spans`), and Prometheus metrics (`/metrics`).
