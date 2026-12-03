"""Centralized rate-limiting, concurrency control, token quotas, and provider backpressure."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..config.quota_policy import DEFAULT_QUOTA_POLICY, QuotaPolicy


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    category: str | None = None
    retry_after: int = 0
    detail: str | None = None


def initialize_quota_store(store_path: Path) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS token_usage_ledger (
                usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                tokens INTEGER NOT NULL,
                recorded_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS token_usage_subject_time
                ON token_usage_ledger(subject, recorded_at);
            CREATE INDEX IF NOT EXISTS token_usage_time
                ON token_usage_ledger(recorded_at);
        """)


class QuotaManager:
    def __init__(self, store_path: Path, policy: QuotaPolicy = DEFAULT_QUOTA_POLICY) -> None:
        self.store_path = store_path
        self.policy = policy
        self._lock = threading.Lock()
        self._submissions: dict[str, deque[float]] = defaultdict(deque)
        self._active_per_user: dict[str, int] = defaultdict(int)
        self._active_global = 0
        self._provider_blocked_until = 0.0
        initialize_quota_store(store_path)

    def _window_usage(self, subject: str, now_wall: float) -> tuple[int, int, int]:
        cutoff = now_wall - self.policy.token_window_seconds
        with closing(sqlite3.connect(self.store_path)) as connection:
            user_row = connection.execute(
                "SELECT COALESCE(SUM(tokens), 0), MIN(recorded_at) FROM token_usage_ledger WHERE subject = ? AND recorded_at > ?",
                (subject, cutoff),
            ).fetchone()
            global_row = connection.execute(
                "SELECT COALESCE(SUM(tokens), 0), MIN(recorded_at) FROM token_usage_ledger WHERE recorded_at > ?",
                (cutoff,),
            ).fetchone()
        user_tokens = int(user_row[0] or 0)
        global_tokens = int(global_row[0] or 0)
        oldest = user_row[1] or global_row[1] or now_wall
        reset_after = max(1, math.ceil((oldest + self.policy.token_window_seconds) - now_wall))
        return user_tokens, global_tokens, reset_after

    def check_token_quota(self, subject: str) -> QuotaDecision:
        if self.policy.user_tokens_per_window == 0 and self.policy.global_tokens_per_window == 0:
            return QuotaDecision(True)
        now_wall = time.time()
        user_tokens, global_tokens, reset_after = self._window_usage(subject, now_wall)
        if self.policy.user_tokens_per_window > 0 and user_tokens >= self.policy.user_tokens_per_window:
            return QuotaDecision(
                False,
                "user_token_quota",
                retry_after=reset_after,
                detail="Your token quota has been reached. Try again later.",
            )
        if self.policy.global_tokens_per_window > 0 and global_tokens >= self.policy.global_tokens_per_window:
            return QuotaDecision(
                False,
                "global_token_quota",
                retry_after=reset_after,
                detail="Service token quota has been reached. Try again later.",
            )
        return QuotaDecision(True)

    def admit_request(self, subject: str) -> QuotaDecision:
        now = time.monotonic()
        with self._lock:
            if now < self._provider_blocked_until:
                wait = max(1, math.ceil(self._provider_blocked_until - now))
                return QuotaDecision(
                    False,
                    "provider_rate_limit",
                    retry_after=wait,
                    detail=f"Upstream model provider rate limit is active. Try again in {wait} seconds.",
                )

            submissions = self._submissions[subject]
            while submissions and now - submissions[0] >= 60:
                submissions.popleft()
            rpm = self.policy.requests_per_minute
            if len(submissions) >= rpm:
                wait = max(1, math.ceil(60 - (now - submissions[0])))
                return QuotaDecision(
                    False,
                    "rate_limit",
                    retry_after=wait,
                    detail=f"Query limit reached ({rpm} per minute). Try again in {wait} seconds.",
                )

            if self._active_per_user[subject] >= self.policy.max_concurrent_per_user:
                return QuotaDecision(
                    False,
                    "user_concurrency",
                    retry_after=1,
                    detail="Too many concurrent requests for this account. Wait for an active request to finish.",
                )

            if self._active_global >= self.policy.max_concurrent_global:
                return QuotaDecision(
                    False,
                    "global_concurrency",
                    retry_after=1,
                    detail="The service is busy handling concurrent requests. Try again shortly.",
                )

            token_decision = self.check_token_quota(subject)
            if not token_decision.allowed:
                return token_decision

            submissions.append(now)
            self._active_per_user[subject] += 1
            self._active_global += 1
            return QuotaDecision(True)

    def release_slot(self, subject: str) -> None:
        with self._lock:
            if self._active_per_user[subject] > 0:
                self._active_per_user[subject] -= 1
            if self._active_global > 0:
                self._active_global -= 1

    def record_tokens(self, subject: str, tokens: int | None) -> None:
        if not tokens or tokens <= 0:
            return
        now_wall = time.time()
        cutoff = now_wall - self.policy.token_window_seconds
        with closing(sqlite3.connect(self.store_path)) as connection, connection:
            connection.execute("DELETE FROM token_usage_ledger WHERE recorded_at <= ?", (cutoff,))
            connection.execute(
                "INSERT INTO token_usage_ledger (subject, tokens, recorded_at) VALUES (?, ?, ?)",
                (subject, int(tokens), now_wall),
            )

    def record_provider_rate_limit(self, retry_after: float | None = None) -> None:
        cooldown = self.policy.provider_cooldown_seconds if retry_after is None else max(0.0, float(retry_after))
        if cooldown <= 0:
            return
        with self._lock:
            self._provider_blocked_until = max(self._provider_blocked_until, time.monotonic() + cooldown)
