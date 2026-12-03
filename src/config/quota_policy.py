"""Configurable rate-limiting, concurrency, and token quota policy."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaPolicy:
    requests_per_minute: int = 12
    max_concurrent_global: int = 8
    max_concurrent_per_user: int = 2
    user_tokens_per_window: int = 100_000
    global_tokens_per_window: int = 1_000_000
    token_window_seconds: int = 86_400
    provider_cooldown_seconds: float = 5.0
    queue_wait_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.requests_per_minute < 1:
            raise ValueError("requests_per_minute must be at least 1.")
        if self.max_concurrent_global < 1 or self.max_concurrent_per_user < 1:
            raise ValueError("Concurrency limits must be at least 1.")
        if self.user_tokens_per_window < 0 or self.global_tokens_per_window < 0 or self.token_window_seconds < 1:
            raise ValueError("Token quota settings are invalid.")
        if self.provider_cooldown_seconds < 0:
            raise ValueError("provider_cooldown_seconds must be non-negative.")


DEFAULT_QUOTA_POLICY = QuotaPolicy()


def configured_quota_policy(
    *,
    requests_per_minute: int = DEFAULT_QUOTA_POLICY.requests_per_minute,
) -> QuotaPolicy:
    return QuotaPolicy(
        requests_per_minute=requests_per_minute,
        max_concurrent_global=int(os.getenv("MAX_CONCURRENT_REQUESTS", str(DEFAULT_QUOTA_POLICY.max_concurrent_global))),
        max_concurrent_per_user=int(os.getenv("MAX_CONCURRENT_USER_REQUESTS", str(DEFAULT_QUOTA_POLICY.max_concurrent_per_user))),
        user_tokens_per_window=int(os.getenv("USER_TOKEN_QUOTA", str(DEFAULT_QUOTA_POLICY.user_tokens_per_window))),
        global_tokens_per_window=int(os.getenv("GLOBAL_TOKEN_QUOTA", str(DEFAULT_QUOTA_POLICY.global_tokens_per_window))),
        token_window_seconds=int(os.getenv("USER_TOKEN_QUOTA_WINDOW_SECONDS", str(DEFAULT_QUOTA_POLICY.token_window_seconds))),
        provider_cooldown_seconds=float(os.getenv("PROVIDER_COOLDOWN_SECONDS", str(DEFAULT_QUOTA_POLICY.provider_cooldown_seconds))),
        queue_wait_seconds=float(os.getenv("QUEUE_WAIT_SECONDS", str(DEFAULT_QUOTA_POLICY.queue_wait_seconds))),
    )
