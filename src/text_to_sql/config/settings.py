"""Load and validate the server's environment and path settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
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


def _boolean_setting(name: str, default: str) -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false.")
    return value == "true"


def load_settings(overrides: Settings | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    def configured_path(name: str, default: str) -> Path:
        path = Path(os.getenv(name, default)).expanduser()
        return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()

    settings: Settings = {
        "DATABASE_PATH": configured_path("DATABASE_PATH", "data/college.db"),
        "STATE_DB_PATH": configured_path("STATE_DB_PATH", "data/state.db"),
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY", ""),
        "GROQ_MODEL": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "GROQ_TIMEOUT_SECONDS": _float_setting("GROQ_TIMEOUT_SECONDS", 120, 1, 120),
        "MAX_GENERATION_ATTEMPTS": _integer_setting("MAX_GENERATION_ATTEMPTS", 3, 1, 3),
        "QUERY_REQUESTS_PER_MINUTE": _integer_setting("QUERY_REQUESTS_PER_MINUTE", 12, 1, 600),
        "CHAT_CONTEXT_MAX_TOKENS": _integer_setting("CHAT_CONTEXT_MAX_TOKENS", 4096, 256, 32768),
        "MEMORY_EMBEDDINGS_ENABLED": _boolean_setting("MEMORY_EMBEDDINGS_ENABLED", "true"),
        "QUERY_TIMEOUT_SECONDS": _float_setting("QUERY_TIMEOUT_SECONDS", 5, 0.1, 60),
        "MAX_RESULT_ROWS": _integer_setting("MAX_RESULT_ROWS", 200, 1, 5000),
        "QUERY_CACHE_TTL_SECONDS": _integer_setting("QUERY_CACHE_TTL_SECONDS", 86400, 0, 2592000),
        "CORS_ORIGINS": [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        ],
    }
    if overrides:
        settings.update(overrides)
    return settings
