from typing import Annotated

from fastapi import Header, HTTPException

WORKSPACE_HEADER = "X-Workspace-Id"
WORKSPACE_PATTERN = r"^[0-9a-f]{32}$"

WorkspaceId = Annotated[str, Header(alias=WORKSPACE_HEADER, pattern=WORKSPACE_PATTERN)]
OptionalWorkspaceId = Annotated[str | None, Header(alias=WORKSPACE_HEADER, pattern=WORKSPACE_PATTERN)]


def require_workspace(workspace_id: str | None) -> str:
    if workspace_id is None:
        raise HTTPException(status_code=422, detail="A workspace ID is required for a conversation.")
    return workspace_id
