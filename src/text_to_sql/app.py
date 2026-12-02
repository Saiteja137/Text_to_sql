from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .conversations import create_session, get_conversation, initialize_conversations, list_sessions, retrieve_memory
from .database import execute_read_only, get_schema
from .langgraph_workflow import GenerationError, run_sql_workflow
from .openai_client import OpenAIClient, OpenAIClientError
from .tracking import TrackingAgent, create_tracking_run, get_tracking_run, initialize_tracking_store

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def _integer_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _float_setting(name: str, default: float, minimum: float, maximum: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}.")
    return value


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


WORKSPACE_HEADER = "X-Workspace-Id"
WORKSPACE_PATTERN = r"^[0-9a-f]{32}$"


def create_app(test_config: dict[str, Any] | None = None) -> FastAPI:
    load_dotenv(PROJECT_ROOT / ".env")

    def configured_path(name: str, default: str) -> Path:
        path = Path(os.getenv(name, default)).expanduser()
        return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()

    settings: dict[str, Any] = {
        "DATABASE_PATH": configured_path("DATABASE_PATH", "data/college.db"),
        "STATE_DB_PATH": configured_path("STATE_DB_PATH", "data/state.db"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "OPENAI_MODEL": os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        "OPENAI_TIMEOUT_SECONDS": _float_setting("OPENAI_TIMEOUT_SECONDS", 120, 1, 120),
        "MAX_GENERATION_ATTEMPTS": _integer_setting("MAX_GENERATION_ATTEMPTS", 3, 1, 3),
        "QUERY_TIMEOUT_SECONDS": _float_setting("QUERY_TIMEOUT_SECONDS", 5, 0.1, 60),
        "MAX_RESULT_ROWS": _integer_setting("MAX_RESULT_ROWS", 200, 1, 5000),
        "QUERY_CACHE_TTL_SECONDS": _integer_setting("QUERY_CACHE_TTL_SECONDS", 86400, 0, 2592000),
        "CORS_ORIGINS": [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        ],
    }
    if test_config:
        settings.update(test_config)
    state_path = Path(settings["STATE_DB_PATH"])
    initialize_tracking_store(state_path)
    initialize_conversations(state_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.run_tasks = set()
        application.state.workflow_active = False
        yield
        if application.state.run_tasks:
            await asyncio.gather(*application.state.run_tasks, return_exceptions=True)

    application = FastAPI(
        title="College Text-to-SQL API",
        version="3.0.0",
        description="Cached text-to-SQL with read-only validation and execution.",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings["CORS_ORIGINS"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", WORKSPACE_HEADER],
    )

    def run_pipeline(run_id: str, question: str, session_id: str | None, workspace_id: str | None) -> None:
        tracker = TrackingAgent(state_path, run_id)
        stage = "workflow"
        try:
            recent, examples = "", ""
            cache_model = settings["OPENAI_MODEL"]
            if session_id and workspace_id:
                stage = "memory"
                tracker.record("memory", "running", "Retrieving conversation history and relevant past queries.")
                recent, examples = retrieve_memory(state_path, workspace_id, session_id, run_id, question)
                scope = hashlib.sha256(f"{workspace_id}\0{recent}".encode()).hexdigest()
                cache_model = f"{cache_model}:chat:{scope}"
                tracker.record(
                    "memory", "completed",
                    "Relevant conversation context was found." if recent or examples else "No relevant memory found.",
                )
                stage = "workflow"
            sql, attempts, _ = run_sql_workflow(
                question=question,
                database_path=str(settings["DATABASE_PATH"]),
                max_attempts=settings["MAX_GENERATION_ATTEMPTS"],
                query_timeout_seconds=settings["QUERY_TIMEOUT_SECONDS"],
                client=OpenAIClient(
                    settings["OPENAI_API_KEY"],
                    settings["OPENAI_MODEL"],
                    settings["OPENAI_TIMEOUT_SECONDS"],
                ),
                tracker=tracker,
                cache_store_path=state_path,
                cache_model=cache_model,
                cache_ttl_seconds=settings["QUERY_CACHE_TTL_SECONDS"],
                conversation_history=recent,
                memory_examples=examples,
            )
            stage = "execution"
            tracker.record(
                "execution",
                "running",
                "Executing the validated query through a read-only connection.",
                attempt=attempts,
                metadata={"sql": sql},
            )
            results = execute_read_only(
                Path(settings["DATABASE_PATH"]),
                sql,
                settings["QUERY_TIMEOUT_SECONDS"],
                settings["MAX_RESULT_ROWS"],
            )
            tracker.record(
                "execution",
                "completed",
                "Query executed successfully through a read-only connection.",
                attempt=attempts,
            )
            stage = "response"
            tracker.record("response", "running", "Preparing SQL and result rows for the tracker.")
            tracker.record(
                "response",
                "completed",
                "Query results are ready.",
                metadata={"sql": sql, "results": results},
            )
        except (GenerationError, OpenAIClientError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            logger.error("Query workflow failed run_id=%s error=%s", run_id, exc)
            tracker.record(stage, "failed", f"Workflow stopped: {exc}")

    @application.get("/api/health")
    async def health() -> dict[str, str]:
        try:
            get_schema(Path(settings["DATABASE_PATH"]))
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc
        return {"status": "ok"}

    @application.get("/api/schema")
    async def schema() -> dict[str, str]:
        try:
            return {"schema": get_schema(Path(settings["DATABASE_PATH"]))}
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc

    @application.get("/api/config")
    async def public_config() -> dict[str, Any]:
        return {
            "cache_enabled": settings["QUERY_CACHE_TTL_SECONDS"] > 0,
            "cache_ttl_seconds": settings["QUERY_CACHE_TTL_SECONDS"],
        }

    @application.get("/api/sessions")
    def sessions(workspace_id: str = Header(alias=WORKSPACE_HEADER, pattern=WORKSPACE_PATTERN)) -> list[dict]:
        return list_sessions(state_path, workspace_id)

    @application.post("/api/sessions", status_code=201)
    def new_session(workspace_id: str = Header(alias=WORKSPACE_HEADER, pattern=WORKSPACE_PATTERN)) -> dict:
        return create_session(state_path, workspace_id)

    @application.get("/api/sessions/{session_id}")
    def conversation(
        session_id: str, workspace_id: str = Header(alias=WORKSPACE_HEADER, pattern=WORKSPACE_PATTERN)
    ) -> dict:
        session = get_conversation(state_path, workspace_id, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return session

    @application.post("/api/query", status_code=202)
    async def submit_query(
        body: QueryRequest,
        workspace_id: str | None = Header(default=None, alias=WORKSPACE_HEADER, pattern=WORKSPACE_PATTERN),
    ) -> dict[str, str]:
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question cannot be blank.")
        if application.state.workflow_active:
            raise HTTPException(
                status_code=429,
                detail="A query is already processing. Wait for it to finish before submitting another.",
            )
        run_id = uuid.uuid4().hex
        link = None
        if body.session_id:
            if not workspace_id:
                raise HTTPException(status_code=422, detail="A workspace ID is required for a conversation.")
            link = (body.session_id, workspace_id, question)
        try:
            create_tracking_run(state_path, run_id, conversation=link)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        application.state.workflow_active = True
        task = asyncio.create_task(
            asyncio.to_thread(run_pipeline, run_id, question, body.session_id, workspace_id)
        )
        application.state.run_tasks.add(task)

        def finish_task(completed_task: asyncio.Task[Any]) -> None:
            application.state.run_tasks.discard(completed_task)
            application.state.workflow_active = False

        task.add_done_callback(finish_task)
        return {"run_id": run_id, "status": "queued"}

    @application.get("/api/runs/{run_id}")
    async def run_status(run_id: str) -> dict[str, Any]:
        result = get_tracking_run(state_path, run_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Workflow run not found.")
        return result

    @application.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str) -> StreamingResponse:
        async def event_stream():
            last_version: tuple[float, int] | None = None
            while True:
                result = await asyncio.to_thread(get_tracking_run, state_path, run_id)
                if result is None:
                    yield "event: error\ndata: Workflow run not found.\n\n"
                    return
                latest_event_id = result["events"][-1]["id"] if result["events"] else 0
                version = (result["updated_at"], latest_event_id)
                if version != last_version:
                    snapshot = {**result, "server_time": time.time()}
                    yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
                    last_version = version
                if result["status"] in {"failed", "completed"}:
                    return
                await asyncio.sleep(1)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.get("/", include_in_schema=False)
    async def swagger_index() -> RedirectResponse:
        return RedirectResponse("docs")

    return application


app = create_app()
