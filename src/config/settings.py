"""Load and validate the server's environment and path settings."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .cache_policy import configured_cache_policy
from .constants import (
    DEFAULT_AUTH_TOKEN_TYPE, DEFAULT_CHAT_CONTEXT_MAX_TOKENS, DEFAULT_CORS_ORIGINS,
    DEFAULT_DATABASE_PATH, DEFAULT_DOCUMENT_CHUNK_OVERLAP, DEFAULT_DOCUMENT_CHUNK_TOKENS,
    DEFAULT_DOCUMENT_EMBED_BATCH_SIZE, DEFAULT_DOCUMENT_INDEX_PATH, DEFAULT_DOCUMENT_MAX_CHUNKS,
    DEFAULT_DOCUMENT_MAX_FILE_MB, DEFAULT_DOCUMENT_SYNC_SOURCE_ID, DEFAULT_GROQ_MODEL,
    DEFAULT_GROQ_TIMEOUT_SECONDS, DEFAULT_MAX_GENERATION_ATTEMPTS, DEFAULT_MAX_RESULT_ROWS,
    DEFAULT_MAX_TOKEN_SECONDS, DEFAULT_MEMORY_RETENTION_DAYS, DEFAULT_QUERY_CACHE_TTL_SECONDS,
    DEFAULT_QUERY_REQUESTS_PER_MINUTE, DEFAULT_QUERY_TIMEOUT_SECONDS, DEFAULT_RAG_CANDIDATE_K,
    DEFAULT_RAG_CONTEXT_TOKENS, DEFAULT_RAG_MIN_COSINE, DEFAULT_RAG_TOP_K,
    DEFAULT_ROUTER_MIN_CONFIDENCE, DEFAULT_SEMANTIC_MODEL_PATH, DEFAULT_STATE_DB_PATH,
    DEFAULT_WORKFLOW_ANSWER_SECONDS, DEFAULT_WORKFLOW_RETRIEVAL_SECONDS,
    DEFAULT_WORKFLOW_TIMEOUT_SECONDS,
)
from .guardrail_policy import configured_guardrail_policy
from .hitl_policy import configured_hitl_policy
from .model_policy import configured_model_policy
from .observability_policy import configured_observability_policy
from .quota_policy import configured_quota_policy
from .sql_policy import configured_sql_policy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Settings = dict[str, Any]


def _integer_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _float_setting(name: str, default: float, minimum: float, maximum: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}.")
    return value


def validate_settings(settings: Settings) -> Settings:
    """Validate cross-field configuration invariants at startup."""
    if settings["DOCUMENT_CHUNK_OVERLAP"] >= settings["DOCUMENT_CHUNK_TOKENS"]:
        raise ValueError("DOCUMENT_CHUNK_OVERLAP must be less than DOCUMENT_CHUNK_TOKENS.")
    if settings["RAG_TOP_K"] > settings["RAG_CANDIDATE_K"]:
        raise ValueError("RAG_TOP_K cannot exceed RAG_CANDIDATE_K.")
    if settings["WORKFLOW_RETRIEVAL_SECONDS"] > settings["WORKFLOW_TIMEOUT_SECONDS"]:
        raise ValueError("WORKFLOW_RETRIEVAL_SECONDS cannot exceed WORKFLOW_TIMEOUT_SECONDS.")
    if settings["WORKFLOW_ANSWER_SECONDS"] > settings["WORKFLOW_TIMEOUT_SECONDS"]:
        raise ValueError("WORKFLOW_ANSWER_SECONDS cannot exceed WORKFLOW_TIMEOUT_SECONDS.")
    return settings


def load_settings(overrides: Settings | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    def configured_path(name: str, default: str) -> Path:
        path = Path(os.getenv(name, default)).expanduser()
        return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()

    settings: Settings = {
        "DATABASE_PATH": configured_path("DATABASE_PATH", DEFAULT_DATABASE_PATH),
        "SQL_ACCESS_POLICY": configured_sql_policy(os.getenv("SQL_APPROVED_COLUMNS")),
        "GUARDRAIL_POLICY": configured_guardrail_policy(),
        "HITL_POLICY": configured_hitl_policy(),
        "AUTH_ISSUER": os.getenv("AUTH_ISSUER", ""),
        "AUTH_AUDIENCE": os.getenv("AUTH_AUDIENCE", ""),
        "AUTH_JWKS_URL": os.getenv("AUTH_JWKS_URL", ""),
        "AUTH_JWKS_JSON": os.getenv("AUTH_JWKS_JSON", ""),
        "AUTH_SUBJECT_GRANTS": os.getenv("AUTH_SUBJECT_GRANTS", ""),
        "AUTH_TOKEN_TYPE": os.getenv("AUTH_TOKEN_TYPE", DEFAULT_AUTH_TOKEN_TYPE),
        "AUTH_MAX_TOKEN_SECONDS": _integer_setting("AUTH_MAX_TOKEN_SECONDS", DEFAULT_MAX_TOKEN_SECONDS, 60, 86400),
        "STATE_DB_PATH": configured_path("STATE_DB_PATH", DEFAULT_STATE_DB_PATH),
        "SEMANTIC_MODEL_PATH": configured_path("SEMANTIC_MODEL_PATH", DEFAULT_SEMANTIC_MODEL_PATH),
        "DOCUMENT_INDEX_PATH": configured_path("DOCUMENT_INDEX_PATH", DEFAULT_DOCUMENT_INDEX_PATH),
        "DOCUMENT_SYNC_DIR": os.getenv("DOCUMENT_SYNC_DIR", ""),
        "DOCUMENT_SYNC_SOURCE_ID": os.getenv("DOCUMENT_SYNC_SOURCE_ID", DEFAULT_DOCUMENT_SYNC_SOURCE_ID),
        "DOCUMENT_SYNC_INTERVAL_SECONDS": _integer_setting("DOCUMENT_SYNC_INTERVAL_SECONDS", 0, 0, 86400),
        "DOCUMENT_CHUNK_TOKENS": _integer_setting("DOCUMENT_CHUNK_TOKENS", DEFAULT_DOCUMENT_CHUNK_TOKENS, 1, 4096),
        "DOCUMENT_CHUNK_OVERLAP": _integer_setting("DOCUMENT_CHUNK_OVERLAP", DEFAULT_DOCUMENT_CHUNK_OVERLAP, 0, 4095),
        "DOCUMENT_EMBED_BATCH_SIZE": _integer_setting("DOCUMENT_EMBED_BATCH_SIZE", DEFAULT_DOCUMENT_EMBED_BATCH_SIZE, 1, 256),
        "DOCUMENT_MAX_FILE_MB": _integer_setting("DOCUMENT_MAX_FILE_MB", DEFAULT_DOCUMENT_MAX_FILE_MB, 1, 100),
        "DOCUMENT_MAX_CHUNKS": _integer_setting("DOCUMENT_MAX_CHUNKS", DEFAULT_DOCUMENT_MAX_CHUNKS, 1, 100000),
        "RAG_TOP_K": _integer_setting("RAG_TOP_K", DEFAULT_RAG_TOP_K, 1, 50),
        "RAG_CANDIDATE_K": _integer_setting("RAG_CANDIDATE_K", DEFAULT_RAG_CANDIDATE_K, 1, 200),
        "RAG_CONTEXT_TOKENS": _integer_setting("RAG_CONTEXT_TOKENS", DEFAULT_RAG_CONTEXT_TOKENS, 1, 16000),
        "RAG_MIN_COSINE": _float_setting("RAG_MIN_COSINE", DEFAULT_RAG_MIN_COSINE, 0, 1),
        "ROUTER_MIN_CONFIDENCE": _float_setting("ROUTER_MIN_CONFIDENCE", DEFAULT_ROUTER_MIN_CONFIDENCE, 0, 1),
        "WORKFLOW_TIMEOUT_SECONDS": _float_setting("WORKFLOW_TIMEOUT_SECONDS", DEFAULT_WORKFLOW_TIMEOUT_SECONDS, 1, 120),
        "WORKFLOW_RETRIEVAL_SECONDS": _float_setting("WORKFLOW_RETRIEVAL_SECONDS", DEFAULT_WORKFLOW_RETRIEVAL_SECONDS, 0.1, 90),
        "WORKFLOW_ANSWER_SECONDS": _float_setting("WORKFLOW_ANSWER_SECONDS", DEFAULT_WORKFLOW_ANSWER_SECONDS, 0.1, 90),
        "SEMANTIC_RETRIEVAL_ENABLED": os.getenv("SEMANTIC_RETRIEVAL_ENABLED", "true").lower() == "true",
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY", ""),
        "GROQ_MODEL": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        "MODEL_POLICY": configured_model_policy(primary_model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)),
        "OBSERVABILITY_POLICY": configured_observability_policy(),
        "GROQ_TIMEOUT_SECONDS": _float_setting("GROQ_TIMEOUT_SECONDS", DEFAULT_GROQ_TIMEOUT_SECONDS, 1, 120),
        "MAX_GENERATION_ATTEMPTS": _integer_setting("MAX_GENERATION_ATTEMPTS", DEFAULT_MAX_GENERATION_ATTEMPTS, 1, 3),
        "QUERY_REQUESTS_PER_MINUTE": _integer_setting("QUERY_REQUESTS_PER_MINUTE", DEFAULT_QUERY_REQUESTS_PER_MINUTE, 1, 600),
        "QUOTA_POLICY": configured_quota_policy(
            requests_per_minute=_integer_setting("QUERY_REQUESTS_PER_MINUTE", DEFAULT_QUERY_REQUESTS_PER_MINUTE, 1, 600),
        ),
        "CHAT_CONTEXT_MAX_TOKENS": _integer_setting("CHAT_CONTEXT_MAX_TOKENS", DEFAULT_CHAT_CONTEXT_MAX_TOKENS, 256, 32768),
        "MEMORY_RETENTION_DAYS": _integer_setting("MEMORY_RETENTION_DAYS", DEFAULT_MEMORY_RETENTION_DAYS, 0, 3650),
        "QUERY_TIMEOUT_SECONDS": _float_setting("QUERY_TIMEOUT_SECONDS", DEFAULT_QUERY_TIMEOUT_SECONDS, 0.1, 60),
        "MAX_RESULT_ROWS": _integer_setting("MAX_RESULT_ROWS", DEFAULT_MAX_RESULT_ROWS, 1, 5000),
        "QUERY_CACHE_TTL_SECONDS": _integer_setting("QUERY_CACHE_TTL_SECONDS", DEFAULT_QUERY_CACHE_TTL_SECONDS, 0, 2592000),
        "CACHE_POLICY": configured_cache_policy(
            ttl_seconds=_integer_setting("QUERY_CACHE_TTL_SECONDS", DEFAULT_QUERY_CACHE_TTL_SECONDS, 0, 2592000),
        ),
        "CORS_ORIGINS": [
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS)).split(",")
            if origin.strip()
        ],
    }
    if overrides:
        settings.update(overrides)
        if "QUERY_REQUESTS_PER_MINUTE" in overrides and "QUOTA_POLICY" not in overrides:
            settings["QUOTA_POLICY"] = replace(
                settings["QUOTA_POLICY"], requests_per_minute=settings["QUERY_REQUESTS_PER_MINUTE"],
            )
        if "QUERY_CACHE_TTL_SECONDS" in overrides and "CACHE_POLICY" not in overrides:
            settings["CACHE_POLICY"] = replace(
                settings["CACHE_POLICY"], ttl_seconds=settings["QUERY_CACHE_TTL_SECONDS"],
            )
        if "GROQ_MODEL" in overrides and "MODEL_POLICY" not in overrides:
            settings["MODEL_POLICY"] = replace(
                settings["MODEL_POLICY"], primary_model=settings["GROQ_MODEL"],
            )
    return validate_settings(settings)
