"""Accept queries, enforce admission limits, and stream workflow updates."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..auth.identity import Authenticated, session_scope
from ..auth.workspace import OptionalWorkspaceId, require_workspace
from ..config.guardrail_policy import DEFAULT_GUARDRAIL_POLICY
from ..config.settings import Settings
from ..observability.logging import correlation_id_var
from ..observability.tracking import (
    cancel_tracking_run, create_tracking_run, get_audit_log, get_tracking_run,
    get_tracking_run_async, lookup_idempotent_run, record_run_feedback, register_idempotent_run,
    requeue_failed_run, resolve_escalation,
)
from ..storage.document_index import current_documents_allowed
from ..validation.guardrails import evaluate_input, safe_refusal, validate_output_text
from ..workflows.query_pipeline import run_pipeline
from .schemas import EscalationDecisionRequest, FeedbackRequest, QueryRequest


def query_router(settings: Settings, state_path: Path) -> APIRouter:
    router = APIRouter(tags=["Queries"])
    document_index_path = Path(settings["DOCUMENT_INDEX_PATH"])
    guardrail_policy = settings.get("GUARDRAIL_POLICY", DEFAULT_GUARDRAIL_POLICY)

    @router.post("/api/query", status_code=202)
    async def submit_query(
        body: QueryRequest,
        request: Request,
        identity: Authenticated,
        workspace_id: OptionalWorkspaceId = None,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=128),
    ) -> dict[str, str]:
        state = request.app.state
        question = body.question.strip()
        decision = evaluate_input(question, identity=identity, policy=guardrail_policy)
        if not decision.allowed:
            raise HTTPException(status_code=422, detail=decision.reason or "Question rejected by input guardrail.")
        request_hash = ""
        if idempotency_key:
            request_hash = hashlib.sha256(
                json.dumps([question, body.session_id, workspace_id], separators=(",", ":")).encode()
            ).hexdigest()
            try:
                existing = lookup_idempotent_run(state_path, identity.scope, idempotency_key, request_hash)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            if existing is not None:
                return {"run_id": existing[0], "status": existing[1]}
        quota_manager = state.quota_manager
        quota_decision = quota_manager.admit_request(identity.subject)
        wait_budget = quota_manager.policy.queue_wait_seconds
        if not quota_decision.allowed and quota_decision.category == "global_concurrency" and wait_budget > 0:
            deadline = time.monotonic() + wait_budget
            while not quota_decision.allowed and quota_decision.category == "global_concurrency" and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
                quota_decision = quota_manager.admit_request(identity.subject)
        if not quota_decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=quota_decision.detail or "Rate limit or quota exceeded.",
                headers={"Retry-After": str(max(1, quota_decision.retry_after))},
            )
        run_id = uuid.uuid4().hex
        correlation_id = correlation_id_var.get()
        link = None
        if body.session_id:
            link = (body.session_id, session_scope(identity, require_workspace(workspace_id)), question)
        try:
            create_tracking_run(
                state_path, run_id, conversation=link, owner_scope=identity.scope,
                question=question, correlation_id=correlation_id,
            )
        except LookupError as exc:
            quota_manager.release_slot(identity.subject)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if idempotency_key:
            register_idempotent_run(state_path, identity.scope, idempotency_key, request_hash, run_id)
        task = asyncio.create_task(
            asyncio.to_thread(
                run_pipeline,
                settings,
                run_id,
                question,
                body.session_id,
                workspace_id,
                identity=identity,
                quota_manager=quota_manager,
                resume_if_exists=True,
            )
        )
        state.run_tasks.add(task)

        def finish_task(completed_task: asyncio.Task[Any]) -> None:
            state.run_tasks.discard(completed_task)
            if hasattr(state, "run_task_map"):
                state.run_task_map.pop(run_id, None)
            quota_manager.release_slot(identity.subject)

        if hasattr(state, "run_task_map"):
            state.run_task_map[run_id] = task
        task.add_done_callback(finish_task)
        payload = {"run_id": run_id, "status": "queued"}
        if correlation_id:
            payload["correlation_id"] = correlation_id
        return payload

    @router.post("/api/runs/{run_id}/retry", status_code=202)
    async def retry_run(run_id: str, request: Request, identity: Authenticated) -> dict[str, str]:
        state = request.app.state
        quota_manager = state.quota_manager
        quota_decision = quota_manager.admit_request(identity.subject)
        wait_budget = quota_manager.policy.queue_wait_seconds
        if not quota_decision.allowed and quota_decision.category == "global_concurrency" and wait_budget > 0:
            deadline = time.monotonic() + wait_budget
            while not quota_decision.allowed and quota_decision.category == "global_concurrency" and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
                quota_decision = quota_manager.admit_request(identity.subject)
        if not quota_decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=quota_decision.detail or "Rate limit or quota exceeded.",
                headers={"Retry-After": str(max(1, quota_decision.retry_after))},
            )
        recovered = requeue_failed_run(state_path, run_id, owner_scope=identity.scope)
        if recovered is None:
            quota_manager.release_slot(identity.subject)
            raise HTTPException(status_code=404, detail="Retryable failed workflow run not found.")
        question, session_id, workspace_id = recovered
        correlation_id = correlation_id_var.get()
        task = asyncio.create_task(
            asyncio.to_thread(
                run_pipeline,
                settings,
                run_id,
                question,
                session_id,
                workspace_id,
                identity=identity,
                quota_manager=quota_manager,
                resume_if_exists=True,
            )
        )
        state.run_tasks.add(task)

        def finish_task(completed_task: asyncio.Task[Any]) -> None:
            state.run_tasks.discard(completed_task)
            if hasattr(state, "run_task_map"):
                state.run_task_map.pop(run_id, None)
            quota_manager.release_slot(identity.subject)

        if hasattr(state, "run_task_map"):
            state.run_task_map[run_id] = task
        task.add_done_callback(finish_task)
        payload = {"run_id": run_id, "status": "queued"}
        if correlation_id:
            payload["correlation_id"] = correlation_id
        return payload

    def guard_run_output(result: dict[str, Any]) -> dict[str, Any]:
        for field in ("answer", "answer_draft"):
            text = result.get(field)
            if isinstance(text, str) and text:
                check = validate_output_text(text, policy=guardrail_policy)
                if not check.allowed:
                    result = {**result, field: safe_refusal(check.category or "unsafe_output").text}
        return result

    @router.get("/api/runs/{run_id}")
    async def run_status(run_id: str, identity: Authenticated) -> dict[str, Any]:
        principals = ("audience:chat", *identity.document_principals)
        result = await get_tracking_run_async(
            state_path,
            run_id,
            owner_scope=identity.scope,
            documents_allowed=lambda refs: current_documents_allowed(document_index_path, refs, principals),
        )
        if result is None:
            raise HTTPException(status_code=404, detail="Workflow run not found.")
        return guard_run_output(result)

    @router.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, request: Request, identity: Authenticated) -> dict[str, str]:
        cancelled = await asyncio.to_thread(cancel_tracking_run, state_path, run_id, owner_scope=identity.scope)
        if not cancelled:
            raise HTTPException(status_code=404, detail="Active workflow run not found.")
        task = getattr(request.app.state, "run_task_map", {}).get(run_id)
        if task is not None and not task.done():
            task.cancel()
        return {"run_id": run_id, "status": "cancelled"}

    @router.post("/api/runs/{run_id}/feedback")
    async def submit_feedback(run_id: str, body: FeedbackRequest, identity: Authenticated) -> dict[str, Any]:
        recorded = await asyncio.to_thread(
            record_run_feedback,
            state_path,
            run_id,
            owner_scope=identity.scope,
            actor=identity.subject,
            rating=body.rating,
            comment=body.comment,
        )
        if recorded is None:
            raise HTTPException(status_code=404, detail="Workflow run not found.")
        return recorded

    @router.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request, identity: Authenticated) -> StreamingResponse:
        principals = ("audience:chat", *identity.document_principals)

        def documents_allowed(refs: str) -> bool:
            return current_documents_allowed(document_index_path, refs, principals)

        async def event_stream():
            last_version: tuple[float, int] | None = None
            while True:
                if await request.is_disconnected():
                    return
                if not identity.is_active():
                    yield "event: error\ndata: Access token expired.\n\n"
                    return
                result = await get_tracking_run_async(
                    state_path, run_id, owner_scope=identity.scope, documents_allowed=documents_allowed,
                )
                if result is None:
                    yield "event: error\ndata: Workflow run not found.\n\n"
                    return
                latest_event_id = result["events"][-1]["id"] if result["events"] else 0
                version = (result["updated_at"], latest_event_id)
                if version != last_version:
                    snapshot = {**guard_run_output(result), "server_time": time.time()}
                    yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
                    last_version = version
                if result["status"] in {"failed", "completed", "awaiting_approval"}:
                    return
                await asyncio.sleep(0.10 if result["current_stage"] == "answer" else 0.35)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/api/runs/{run_id}/decision", status_code=202)
    async def escalation_decision(
        run_id: str,
        body: EscalationDecisionRequest,
        request: Request,
        identity: Authenticated,
    ) -> dict[str, str]:
        state = request.app.state
        quota_manager = state.quota_manager
        if body.decision == "approve":
            quota_decision = quota_manager.admit_request(identity.subject)
            if not quota_decision.allowed:
                raise HTTPException(
                    status_code=429,
                    detail=quota_decision.detail or "Rate limit or quota exceeded.",
                    headers={"Retry-After": str(max(1, quota_decision.retry_after))},
                )
        outcome = resolve_escalation(
            state_path,
            run_id,
            owner_scope=identity.scope,
            decision=body.decision,
            actor=identity.subject,
            note=body.note,
        )
        if outcome is None:
            if body.decision == "approve":
                quota_manager.release_slot(identity.subject)
            raise HTTPException(status_code=404, detail="Pending escalation not found.")
        if outcome["status"] == "expired":
            if body.decision == "approve":
                quota_manager.release_slot(identity.subject)
            raise HTTPException(status_code=410, detail="Human review timed out before a decision was recorded.")
        if outcome["status"] == "rejected":
            return {"run_id": run_id, "status": "rejected"}
        task = asyncio.create_task(
            asyncio.to_thread(
                run_pipeline,
                settings,
                run_id,
                outcome["question"],
                outcome["session_id"],
                outcome["workspace_id"],
                identity=identity,
                quota_manager=quota_manager,
                resume_if_exists=True,
                approved_escalation=True,
            )
        )
        state.run_tasks.add(task)

        def finish_task(completed_task: asyncio.Task[Any]) -> None:
            state.run_tasks.discard(completed_task)
            if hasattr(state, "run_task_map"):
                state.run_task_map.pop(run_id, None)
            quota_manager.release_slot(identity.subject)

        if hasattr(state, "run_task_map"):
            state.run_task_map[run_id] = task
        task.add_done_callback(finish_task)
        return {"run_id": run_id, "status": "queued"}

    @router.get("/api/runs/{run_id}/audit")
    async def run_audit(run_id: str, identity: Authenticated) -> list[dict[str, Any]]:
        if get_tracking_run(state_path, run_id, owner_scope=identity.scope) is None:
            raise HTTPException(status_code=404, detail="Workflow run not found.")
        return get_audit_log(state_path, run_id, owner_scope=identity.scope)

    return router
