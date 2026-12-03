"""Configurable observability, alerting, redaction, and cost estimation policy."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ObservabilityPolicy:
    log_level: str = "INFO"
    log_format: str = "json"
    redact_sensitive_logs: bool = True
    max_error_rate: float = 0.25
    max_p95_latency_ms: float = 10_000.0
    max_guardrail_violations: int = 10
    max_llm_retry_rate: float = 0.35
    max_estimated_cost_usd: float = 10.0
    min_cache_hit_ratio: float = 0.0
    min_requests_for_rate_alerts: int = 5

    def __post_init__(self) -> None:
        if self.log_format not in ("json", "text"):
            raise ValueError("log_format must be 'json' or 'text'.")
        if not 0.0 <= self.max_error_rate <= 1.0:
            raise ValueError("max_error_rate must be between 0.0 and 1.0.")
        if self.max_p95_latency_ms <= 0:
            raise ValueError("max_p95_latency_ms must be positive.")
        if self.max_guardrail_violations < 0:
            raise ValueError("max_guardrail_violations must be non-negative.")
        if not 0.0 <= self.max_llm_retry_rate <= 1.0:
            raise ValueError("max_llm_retry_rate must be between 0.0 and 1.0.")
        if self.max_estimated_cost_usd < 0:
            raise ValueError("max_estimated_cost_usd must be non-negative.")
        if not 0.0 <= self.min_cache_hit_ratio <= 1.0:
            raise ValueError("min_cache_hit_ratio must be between 0.0 and 1.0.")
        if self.min_requests_for_rate_alerts < 1:
            raise ValueError("min_requests_for_rate_alerts must be at least 1.")


DEFAULT_OBSERVABILITY_POLICY = ObservabilityPolicy()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def configured_observability_policy() -> ObservabilityPolicy:
    return ObservabilityPolicy(
        log_level=os.getenv("LOG_LEVEL", DEFAULT_OBSERVABILITY_POLICY.log_level).strip().upper() or "INFO",
        log_format=os.getenv("LOG_FORMAT", DEFAULT_OBSERVABILITY_POLICY.log_format).strip().lower() or "json",
        redact_sensitive_logs=_env_bool("REDACT_SENSITIVE_LOGS", DEFAULT_OBSERVABILITY_POLICY.redact_sensitive_logs),
        max_error_rate=float(os.getenv("ALERT_MAX_ERROR_RATE", str(DEFAULT_OBSERVABILITY_POLICY.max_error_rate))),
        max_p95_latency_ms=float(os.getenv("ALERT_MAX_P95_LATENCY_MS", str(DEFAULT_OBSERVABILITY_POLICY.max_p95_latency_ms))),
        max_guardrail_violations=int(
            os.getenv("ALERT_MAX_GUARDRAIL_VIOLATIONS", str(DEFAULT_OBSERVABILITY_POLICY.max_guardrail_violations))
        ),
        max_llm_retry_rate=float(
            os.getenv("ALERT_MAX_LLM_RETRY_RATE", str(DEFAULT_OBSERVABILITY_POLICY.max_llm_retry_rate))
        ),
        max_estimated_cost_usd=float(
            os.getenv("ALERT_MAX_ESTIMATED_COST_USD", str(DEFAULT_OBSERVABILITY_POLICY.max_estimated_cost_usd))
        ),
        min_cache_hit_ratio=float(
            os.getenv("ALERT_MIN_CACHE_HIT_RATIO", str(DEFAULT_OBSERVABILITY_POLICY.min_cache_hit_ratio))
        ),
        min_requests_for_rate_alerts=int(
            os.getenv("ALERT_MIN_REQUESTS", str(DEFAULT_OBSERVABILITY_POLICY.min_requests_for_rate_alerts))
        ),
    )
