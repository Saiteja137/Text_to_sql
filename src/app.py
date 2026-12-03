"""FastAPI application entry point and dependency wiring."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agents.chat_context import context_counter
from .api.conversations import conversation_router
from .api.queries import query_router
from .api.system import system_router
from .auth.workspace import WORKSPACE_HEADER
from .config.settings import Settings, load_settings
from .storage.conversations import initialize_conversations
from .observability.tracking import initialize_tracking_store
from .storage.query_cache import initialize_query_cache
from .retrieval.models import load_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.run_tasks = set()
    application.state.workflow_active = False
    application.state.query_submissions = deque()
    settings = application.state.settings
    context_counter(settings["GROQ_MODEL"])
    if settings["SEMANTIC_RETRIEVAL_ENABLED"]:
        await asyncio.to_thread(load_models, str(settings["SEMANTIC_MODEL_PATH"]))
    yield
    if application.state.run_tasks:
        await asyncio.gather(*application.state.run_tasks, return_exceptions=True)


def create_app(test_config: Settings | None = None) -> FastAPI:
    settings = load_settings(test_config)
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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings["CORS_ORIGINS"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", WORKSPACE_HEADER],
        expose_headers=["Retry-After"],
    )
    application.include_router(system_router(settings))
    application.include_router(conversation_router(state_path))
    application.include_router(query_router(settings, state_path))
    return application


app = create_app()
