"""FastAPI application entry point and dependency wiring."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .agents.chat_context import context_counter
from .api.conversations import conversation_router
from .api.observability import observability_router
from .api.queries import query_router
from .api.system import system_router
from .auth.identity import IdentityVerifier
from .auth.quotas import QuotaManager
from .auth.workspace import WORKSPACE_HEADER
from .config.observability_policy import DEFAULT_OBSERVABILITY_POLICY
from .config.quota_policy import DEFAULT_QUOTA_POLICY
from .config.settings import Settings, load_settings
from .observability.logging import bind_observability_context, configure_logging, reset_observability_context
from .observability.metrics import metrics, trace_span
from .observability.tracking import initialize_tracking_store, recover_interrupted_runs
from .storage.conversations import initialize_conversations
from .storage.memory import prune_expired_memory
from .storage.pool import close_all_pools
from .storage.query_cache import initialize_query_cache
from .retrieval.models import load_models

request_logger = logging.getLogger("src.api.http")


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.run_tasks = set()
    application.state.run_task_map = {}
    settings = application.state.settings
    state_path = Path(settings["STATE_DB_PATH"])
    recover_interrupted_runs(state_path)
    prune_expired_memory(state_path, settings.get("MEMORY_RETENTION_DAYS", 30) * 86400)
    context_counter(settings["GROQ_MODEL"])
    if settings["SEMANTIC_RETRIEVAL_ENABLED"]:
        await asyncio.to_thread(load_models, str(settings["SEMANTIC_MODEL_PATH"]))
    sync_task: asyncio.Task[None] | None = None
    sync_dir = settings.get("DOCUMENT_SYNC_DIR")
    sync_interval = settings.get("DOCUMENT_SYNC_INTERVAL_SECONDS", 0)
    if sync_dir and sync_interval > 0:
        from .retrieval.documents.embeddings import LocalDocumentEmbedder
        from .retrieval.documents.ingest import DocumentIngestor
        from .storage.document_index import DocumentIndex

        async def sync_loop() -> None:
            ingestor = DocumentIngestor(
                DocumentIndex(Path(settings["DOCUMENT_INDEX_PATH"])),
                LocalDocumentEmbedder(Path(settings["SEMANTIC_MODEL_PATH"]) / "embedding"),
            )
            source_id = settings.get("DOCUMENT_SYNC_SOURCE_ID", "company")
            while True:
                try:
                    await asyncio.to_thread(
                        ingestor.sync_directory,
                        Path(sync_dir),
                        source_id=source_id,
                        default_permissions=("audience:chat",),
                        state_path=state_path,
                    )
                except Exception:
                    logging.getLogger(__name__).exception("Scheduled document sync failed")
                await asyncio.sleep(sync_interval)

        sync_task = asyncio.create_task(sync_loop())
    yield
    if sync_task is not None:
        sync_task.cancel()
        await asyncio.gather(sync_task, return_exceptions=True)
    if application.state.run_tasks:
        done, pending = await asyncio.wait(application.state.run_tasks, timeout=5.0)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    close_all_pools()


def create_app(test_config: Settings | None = None) -> FastAPI:
    settings = load_settings(test_config)
    obs_policy = settings.get("OBSERVABILITY_POLICY", DEFAULT_OBSERVABILITY_POLICY)
    configure_logging(
        level=obs_policy.log_level,
        log_format=obs_policy.log_format,
        redact=obs_policy.redact_sensitive_logs,
    )
    state_path = Path(settings["STATE_DB_PATH"])
    initialize_tracking_store(state_path)
    initialize_query_cache(state_path)
    initialize_conversations(state_path)

    application = FastAPI(
        title="College Text-to-SQL API",
        version="0.0.1",
        description="Cached text-to-SQL with read-only validation and execution.",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.run_tasks = set()
    application.state.run_task_map = {}
    application.state.identity_verifier = IdentityVerifier(settings)
    application.state.quota_manager = QuotaManager(state_path, settings.get("QUOTA_POLICY", DEFAULT_QUOTA_POLICY))
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings["CORS_ORIGINS"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", WORKSPACE_HEADER, "X-Correlation-ID", "X-Request-ID"],
        expose_headers=["Retry-After", "X-Correlation-ID", "X-Request-ID"],
    )

    @application.middleware("http")
    async def observability_middleware(request: Request, call_next):
        request_id = (request.headers.get("X-Request-ID") or uuid.uuid4().hex)[:64]
        correlation_id = (request.headers.get("X-Correlation-ID") or request_id)[:64]
        tokens = bind_observability_context(correlation_id=correlation_id, request_id=request_id)
        started = time.perf_counter()
        status_code = 500
        try:
            with trace_span("http.request", stage="http", attributes={"method": request.method, "path": request.url.path}):
                response = await call_next(request)
                status_code = response.status_code
        finally:
            elapsed = time.perf_counter() - started
            status_class = f"{status_code // 100}xx"
            metrics.inc(
                "http_requests_total",
                help_text="Total HTTP requests processed.",
                method=request.method,
                path=request.url.path,
                status_class=status_class,
            )
            metrics.observe(
                "http_request_duration_seconds",
                elapsed,
                help_text="HTTP request latency in seconds.",
                method=request.method,
                path=request.url.path,
            )
            request_logger.info(
                "http_request method=%s path=%s status=%s duration_ms=%.2f",
                request.method,
                request.url.path,
                status_code,
                elapsed * 1000.0,
            )
            reset_observability_context(tokens)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Correlation-ID"] = correlation_id
        return response

    application.include_router(system_router(settings))
    application.include_router(conversation_router(state_path, Path(settings["DOCUMENT_INDEX_PATH"])))
    application.include_router(query_router(settings, state_path))
    application.include_router(observability_router(settings, state_path))
    return application


app = create_app()
