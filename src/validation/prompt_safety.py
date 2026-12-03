"""Backwards-compatible entry points backed by the centralized guardrail layer."""

from .guardrails import (
    CONTROL_TEXT,
    OMITTED_TEXT,
    QUESTION_ERROR,
    SECRET_TEXT,
    is_safe_answer,
    is_suspicious,
    scrub_prompt_data,
)

__all__ = [
    "CONTROL_TEXT",
    "OMITTED_TEXT",
    "QUESTION_ERROR",
    "SECRET_TEXT",
    "is_safe_answer",
    "is_suspicious",
    "scrub_prompt_data",
]
