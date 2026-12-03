"""Provider metrics for a single model call."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCall:
    operation: str
    elapsed_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    model: str | None = None
    estimated_cost_usd: float = 0.0
