"""Request payloads shared by API routes."""

from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    user_name: str | None = Field(default=None, max_length=60)
