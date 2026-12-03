"""Authenticated, workspace-scoped conversation endpoints."""

from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..auth.identity import Authenticated, session_scope
from ..auth.workspace import WorkspaceId
from ..storage.conversations import create_session, get_conversation, list_sessions
from ..storage.document_index import current_documents_allowed


def conversation_router(state_path: Path, document_index_path: Path | None = None) -> APIRouter:
    router = APIRouter(tags=["Conversations"])

    @router.get("/api/sessions")
    def sessions(identity: Authenticated, workspace_id: WorkspaceId) -> list[dict]:
        return list_sessions(state_path, session_scope(identity, workspace_id))

    @router.post("/api/sessions", status_code=201)
    def new_session(identity: Authenticated, workspace_id: WorkspaceId) -> dict:
        return create_session(state_path, session_scope(identity, workspace_id))

    @router.get("/api/sessions/{session_id}")
    def conversation(
        session_id: str, identity: Authenticated, workspace_id: WorkspaceId
    ) -> dict:
        principals = ("audience:chat", *identity.document_principals)
        documents_allowed = (
            (lambda refs: current_documents_allowed(document_index_path, refs, principals))
            if document_index_path is not None
            else None
        )
        session = get_conversation(
            state_path,
            session_scope(identity, workspace_id),
            session_id,
            owner_scope=identity.scope,
            documents_allowed=documents_allowed,
        )
        if session is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return session

    return router
