"""Strict model response for selecting evidence. The model supplies no answer prose."""

from pydantic import BaseModel, ConfigDict


class ConflictCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    first: str
    second: str


class EvidenceSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    document_ids: list[str]
    possible_conflicts: list[ConflictCandidate]
