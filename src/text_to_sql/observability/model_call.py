"""Provider metrics for a single model call."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCall:
    operation: str
    elapsed_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
