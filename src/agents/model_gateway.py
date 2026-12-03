"""Centralized model gateway with task-based routing, retries with jitter, circuit breakers, and fallbacks."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from ..config.model_policy import DEFAULT_MODEL_POLICY, ModelPolicy
from ..observability.metrics import metrics, trace_span
from .execution_budget import check_budget, retry_fits
from .groq_client import (
    GeneratedQuery, GroqClientError, PermanentModelError, RetryableGroqError,
    retry_delay_with_jitter,
)

logger = logging.getLogger(__name__)


class CircuitOpenError(GroqClientError):
    """The circuit breaker is open because the upstream model failed repeatedly."""


class TokenBudgetExceededError(PermanentModelError):
    """The turn exhausted its configured LLM token budget."""


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.recovery_seconds:
                return "half_open"
            return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()


_BREAKERS_LOCK = threading.Lock()
_BREAKERS: dict[str, CircuitBreaker] = {}


def get_circuit_breaker(name: str, policy: ModelPolicy = DEFAULT_MODEL_POLICY) -> CircuitBreaker:
    with _BREAKERS_LOCK:
        breaker = _BREAKERS.get(name)
        if breaker is None or (
            breaker.failure_threshold != policy.circuit_failure_threshold
            or breaker.recovery_seconds != policy.circuit_recovery_seconds
        ):
            breaker = CircuitBreaker(policy.circuit_failure_threshold, policy.circuit_recovery_seconds)
            _BREAKERS[name] = breaker
        return breaker


def reset_circuit_breakers() -> None:
    with _BREAKERS_LOCK:
        _BREAKERS.clear()


class ModelGateway:
    """Shared gateway wrapping primary, fast, and fallback model clients."""

    def __init__(
        self,
        *,
        primary: Any,
        fast: Any | None = None,
        fallback: Any | None = None,
        policy: ModelPolicy = DEFAULT_MODEL_POLICY,
        on_provider_rate_limit: Callable[[float | None], None] | None = None,
    ) -> None:
        self.primary = primary
        self.fast = fast
        self.fallback = fallback
        self.policy = policy
        self.on_provider_rate_limit = on_provider_rate_limit
        self._tokens_used = 0
        self._token_lock = threading.Lock()

    def record_tokens(self, tokens: int | None) -> None:
        if not tokens or tokens <= 0:
            return
        with self._token_lock:
            self._tokens_used += int(tokens)

    def _check_token_budget(self) -> None:
        if self.policy.turn_token_budget > 0:
            with self._token_lock:
                if self._tokens_used >= self.policy.turn_token_budget:
                    raise TokenBudgetExceededError(
                        f"Turn token budget ({self.policy.turn_token_budget}) exceeded."
                    )

    def _execute_on(self, target_name: str, client: Any, fn: Callable[[Any], Any]):
        breaker = get_circuit_breaker(target_name, self.policy)
        if not breaker.allow_request():
            metrics.inc("llm_circuit_breaker_open_total", help_text="Requests rejected by open LLM circuit breaker.", target=target_name)
            raise CircuitOpenError(f"Model circuit '{target_name}' is temporarily open.")

        attempts = self.policy.max_retries + 1
        last_error: RetryableGroqError | None = None
        for attempt in range(1, attempts + 1):
            check_budget()
            self._check_token_budget()
            try:
                with trace_span("model_gateway.call", stage="model_gateway", attributes={"target": target_name, "attempt": attempt}):
                    result = fn(client)
                breaker.record_success()
                metrics.inc("llm_requests_total", help_text="Model gateway LLM requests.", target=target_name, outcome="success")
                return result
            except PermanentModelError:
                metrics.inc("llm_requests_total", help_text="Model gateway LLM requests.", target=target_name, outcome="permanent_error")
                raise
            except RetryableGroqError as exc:
                last_error = exc
                breaker.record_failure()
                metrics.inc("llm_requests_total", help_text="Model gateway LLM requests.", target=target_name, outcome="retryable_error")
                if exc.retry_after is not None and self.on_provider_rate_limit is not None:
                    self.on_provider_rate_limit(exc.retry_after)
                if attempt >= attempts or not breaker.allow_request():
                    break
                delay = retry_delay_with_jitter(
                    exc, attempt, base=self.policy.base_retry_seconds, max_wait=self.policy.max_retry_wait_seconds,
                )
                if delay > self.policy.max_retry_wait_seconds or not retry_fits(delay):
                    break
                metrics.inc("llm_retries_total", help_text="Model gateway retries executed.", target=target_name, reason=type(exc).__name__)
                if delay > 0:
                    time.sleep(delay)
        assert last_error is not None
        raise last_error

    def _dispatch(self, *, tier: str, fn: Callable[[Any], Any]):
        candidates: list[tuple[str, Any]] = []
        if tier == "fast" and self.fast is not None:
            candidates.append((f"fast:{getattr(self.fast, 'model', 'fast')}", self.fast))
        candidates.append((f"primary:{getattr(self.primary, 'model', 'primary')}", self.primary))
        if self.fallback is not None:
            candidates.append((f"fallback:{getattr(self.fallback, 'model', 'fallback')}", self.fallback))

        last_exc: Exception | None = None
        for idx, (name, client) in enumerate(candidates):
            try:
                return self._execute_on(name, client, fn)
            except PermanentModelError:
                raise
            except (RetryableGroqError, CircuitOpenError) as exc:
                logger.warning("Model target %s failed (%s); trying fallback if available.", name, type(exc).__name__)
                if idx + 1 < len(candidates):
                    next_name = candidates[idx + 1][0]
                    metrics.inc(
                        "llm_fallbacks_total",
                        help_text="Model gateway fallback transitions.",
                        from_target=name,
                        to_target=next_name,
                        reason=type(exc).__name__,
                    )
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    def classify_intent(
        self, question: str, recent_questions: tuple[str, ...], database_tables: tuple[str, ...],
    ) -> str:
        return self._dispatch(
            tier="fast",
            fn=lambda c: c.classify_intent(question, recent_questions, database_tables),
        )

    def generate_and_evaluate(
        self,
        question: str,
        schema: str,
        previous_sql: str = "",
        validation_feedback: str = "",
        conversation_history: str = "",
        memory_examples: str = "",
        question_cache_context: str = "",
        document_context: str = "",
    ) -> GeneratedQuery:
        return self._dispatch(
            tier="reasoning",
            fn=lambda c: c.generate_and_evaluate(
                question, schema, previous_sql, validation_feedback,
                conversation_history, memory_examples, question_cache_context, document_context,
            ),
        )

    def select_answer_evidence(self, system_prompt: str, evidence: dict[str, Any]) -> str:
        return self._dispatch(
            tier="fast",
            fn=lambda c: c.select_answer_evidence(system_prompt, evidence),
        )
