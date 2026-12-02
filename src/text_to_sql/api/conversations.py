"""Workspace-scoped conversation endpoints."""

from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..auth.workspace import WorkspaceId
from ..storage.conversations import create_session, get_conversation, list_sessions


def conversation_router(state_path: Path) -> APIRouter:
    router = APIRouter(tags=["Conversations"])

    @router.get("/api/sessions")
    def sessions(workspace_id: WorkspaceId) -> list[dict]:
        return list_sessions(state_path, workspace_id)

    @router.post("/api/sessions", status_code=201)
    def new_session(workspace_id: WorkspaceId) -> dict:
        return create_session(state_path, workspace_id)

    @router.get("/api/sessions/{session_id}")
    def conversation(
        session_id: str, workspace_id: WorkspaceId
    ) -> dict:
        session = get_conversation(state_path, workspace_id, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return session

    return router
