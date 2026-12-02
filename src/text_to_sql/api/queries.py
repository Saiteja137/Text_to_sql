"""Accept queries, enforce admission limits, and stream workflow updates."""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..auth.workspace import OptionalWorkspaceId, require_workspace
from ..config.settings import Settings
from ..observability.tracking import create_tracking_run, get_tracking_run
from ..validation.prompt_safety import QUESTION_ERROR, is_suspicious
from ..workflows.query_pipeline import run_pipeline
from .schemas import QueryRequest


def query_router(settings: Settings, state_path: Path) -> APIRouter:
    router = APIRouter(tags=["Queries"])

    @router.post("/api/query", status_code=202)
    async def submit_query(
        body: QueryRequest,
        request: Request,
        workspace_id: OptionalWorkspaceId = None,
    ) -> dict[str, str]:
        state = request.app.state
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question cannot be blank.")
        if is_suspicious(question):
            raise HTTPException(status_code=422, detail=QUESTION_ERROR)
        if state.workflow_active:
            raise HTTPException(
                status_code=429,
                detail="A query is already processing. Wait for it to finish before submitting another.",
            )
        now = time.monotonic()
        submissions: deque[float] = state.query_submissions
        while submissions and now - submissions[0] >= 60:
            submissions.popleft()
        limit = settings["QUERY_REQUESTS_PER_MINUTE"]
        if len(submissions) >= limit:
            wait = max(1, math.ceil(60 - (now - submissions[0])))
            raise HTTPException(
                status_code=429,
                detail=f"Query limit reached ({limit} per minute). Try again in {wait} seconds.",
                headers={"Retry-After": str(wait)},
            )
        run_id = uuid.uuid4().hex
        link = None
        if body.session_id:
            link = (body.session_id, require_workspace(workspace_id), question)
        try:
            create_tracking_run(state_path, run_id, conversation=link, user_name=(body.user_name or "").strip() or None)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        submissions.append(now)
        state.workflow_active = True
        task = asyncio.create_task(
            asyncio.to_thread(run_pipeline, settings, run_id, question, body.session_id, workspace_id)
        )
        state.run_tasks.add(task)

        def finish_task(completed_task: asyncio.Task[Any]) -> None:
            state.run_tasks.discard(completed_task)
            state.workflow_active = False

        task.add_done_callback(finish_task)
        return {"run_id": run_id, "status": "queued"}

    @router.get("/api/runs/{run_id}")
    async def run_status(run_id: str) -> dict[str, Any]:
        result = get_tracking_run(state_path, run_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Workflow run not found.")
        return result

    @router.get("/api/runs/{run_id}/events")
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
                await asyncio.sleep(0.10 if result["current_stage"] == "answer" else 0.35)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
