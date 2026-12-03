"""Configurable policy for model selection, retries, circuit breaking, and turn token budgets."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPolicy:
    primary_model: str = "openai/gpt-oss-120b"
    fast_model: str = ""
    fallback_model: str = ""
    max_retries: int = 2
    base_retry_seconds: float = 1.0
    max_retry_wait_seconds: float = 10.0
    circuit_failure_threshold: int = 3
    circuit_recovery_seconds: float = 30.0
    turn_token_budget: int = 16_000

    def __post_init__(self) -> None:
        if not self.primary_model.strip():
            raise ValueError("primary_model cannot be blank.")
        if self.max_retries < 0 or self.base_retry_seconds < 0 or self.max_retry_wait_seconds < 0:
            raise ValueError("Retry settings must be non-negative.")
        if self.circuit_failure_threshold < 1 or self.circuit_recovery_seconds <= 0:
            raise ValueError("Circuit breaker settings must be positive.")
        if self.turn_token_budget < 0:
            raise ValueError("turn_token_budget must be non-negative.")


DEFAULT_MODEL_POLICY = ModelPolicy()


def configured_model_policy(*, primary_model: str = DEFAULT_MODEL_POLICY.primary_model) -> ModelPolicy:
    return ModelPolicy(
        primary_model=primary_model,
        fast_model=os.getenv("GROQ_FAST_MODEL", "").strip(),
        fallback_model=os.getenv("GROQ_FALLBACK_MODEL", "").strip(),
        max_retries=int(os.getenv("MODEL_MAX_RETRIES", str(DEFAULT_MODEL_POLICY.max_retries))),
        base_retry_seconds=float(os.getenv("MODEL_BASE_RETRY_SECONDS", str(DEFAULT_MODEL_POLICY.base_retry_seconds))),
        max_retry_wait_seconds=float(os.getenv("MODEL_MAX_RETRY_WAIT_SECONDS", str(DEFAULT_MODEL_POLICY.max_retry_wait_seconds))),
        circuit_failure_threshold=int(os.getenv("CIRCUIT_FAILURE_THRESHOLD", str(DEFAULT_MODEL_POLICY.circuit_failure_threshold))),
        circuit_recovery_seconds=float(os.getenv("CIRCUIT_RECOVERY_SECONDS", str(DEFAULT_MODEL_POLICY.circuit_recovery_seconds))),
        turn_token_budget=int(os.getenv("TURN_TOKEN_BUDGET", str(DEFAULT_MODEL_POLICY.turn_token_budget))),
    )
