"""Configurable caching policy: TTLs, similarity thresholds, versioning, and scope rules."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class CachePolicy:
    ttl_seconds: int = 86_400
    schema_cache_ttl_seconds: int = 300
    min_semantic_score: float = 0.45
    min_equivalence_score: float = 0.95
    cache_version: str = "v2"
    allow_semantic_answer_cache: bool = True
    allow_personalized_answer_cache: bool = False

    def __post_init__(self) -> None:
        if self.ttl_seconds < 0 or self.schema_cache_ttl_seconds < 0:
            raise ValueError("Cache TTLs must be non-negative.")
        if not 0 <= self.min_semantic_score <= 1 or not 0 <= self.min_equivalence_score <= 1:
            raise ValueError("Cache similarity thresholds must be between 0 and 1.")
        if not self.cache_version.strip():
            raise ValueError("cache_version must be non-empty.")


DEFAULT_CACHE_POLICY = CachePolicy()


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def configured_cache_policy(*, ttl_seconds: int = DEFAULT_CACHE_POLICY.ttl_seconds) -> CachePolicy:
    return CachePolicy(
        ttl_seconds=ttl_seconds,
        schema_cache_ttl_seconds=int(os.getenv("SCHEMA_CACHE_TTL_SECONDS", str(DEFAULT_CACHE_POLICY.schema_cache_ttl_seconds))),
        min_semantic_score=float(os.getenv("CACHE_MIN_SEMANTIC_SCORE", str(DEFAULT_CACHE_POLICY.min_semantic_score))),
        min_equivalence_score=float(os.getenv("CACHE_MIN_EQUIVALENCE_SCORE", str(DEFAULT_CACHE_POLICY.min_equivalence_score))),
        cache_version=os.getenv("CACHE_VERSION", DEFAULT_CACHE_POLICY.cache_version),
        allow_semantic_answer_cache=_bool_env("CACHE_SEMANTIC_ANSWERS", True),
        allow_personalized_answer_cache=_bool_env("CACHE_PERSONALIZED_ANSWERS", False),
    )
