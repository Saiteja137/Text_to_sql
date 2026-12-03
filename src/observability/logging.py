"""Structured JSON logging, correlation contextvars, and sensitive-data redaction."""

from __future__ import annotations

import json
import logging
import re
import time
from contextvars import ContextVar, Token
from typing import Any

correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
run_id_var: ContextVar[str | None] = ContextVar("run_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:gsk_[A-Za-z0-9_-]{12,}|sk-(?:proj-)?[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\b(authorization\s*:\s*bearer|bearer)\s+[A-Za-z0-9._~+/=-]{12,}"), r"\1 [REDACTED_TOKEN]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)\b(password|passwd|secret_key|api_key|token)\s*([:=])\s*['\"]?[^\s,;'\"]{4,}['\"]?"), r"\1\2[REDACTED]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
)

_SENSITIVE_FIELD_NAMES = frozenset({
    "password", "passwd", "secret", "secret_key", "api_key", "token", "authorization",
    "private_key", "jwt", "ssn", "email", "raw_question", "prompt",
})


def redact_sensitive_text(text: str) -> str:
    """Mask credentials, tokens, emails, and SSNs before writing logs or traces."""
    masked = text
    for pattern, replacement in _REDACTION_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


def redact_sensitive_data(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redact sensitive keys and string patterns in structured payloads."""
    if _depth > 6:
        return "[TRUNCATED]"
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.casefold() in _SENSITIVE_FIELD_NAMES:
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = redact_sensitive_data(item, _depth=_depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item, _depth=_depth + 1) for item in value]
    return value


def bind_observability_context(
    *,
    correlation_id: str | None = None,
    request_id: str | None = None,
    run_id: str | None = None,
    user_id: str | None = None,
) -> list[tuple[ContextVar[str | None], Token[str | None]]]:
    tokens: list[tuple[ContextVar[str | None], Token[str | None]]] = []
    if correlation_id is not None:
        tokens.append((correlation_id_var, correlation_id_var.set(correlation_id)))
    if request_id is not None:
        tokens.append((request_id_var, request_id_var.set(request_id)))
    if run_id is not None:
        tokens.append((run_id_var, run_id_var.set(run_id)))
    if user_id is not None:
        tokens.append((user_id_var, user_id_var.set(user_id)))
    return tokens


def reset_observability_context(tokens: list[tuple[ContextVar[str | None], Token[str | None]]]) -> None:
    for var, token in reversed(tokens):
        var.reset(token)


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with correlation IDs and PII redaction."""

    def __init__(self, *, redact: bool = True) -> None:
        super().__init__()
        self.redact = redact

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if self.redact:
            message = redact_sensitive_text(message)
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        correlation_id = getattr(record, "correlation_id", None) or correlation_id_var.get()
        request_id = getattr(record, "request_id", None) or request_id_var.get()
        run_id = getattr(record, "run_id", None) or run_id_var.get()
        user_id = getattr(record, "user_id", None) or user_id_var.get()
        if correlation_id:
            payload["correlation_id"] = correlation_id
        if request_id:
            payload["request_id"] = request_id
        if run_id:
            payload["run_id"] = run_id
        if user_id:
            payload["user_id"] = user_id
        extra_fields = getattr(record, "observability_fields", None)
        if isinstance(extra_fields, dict) and extra_fields:
            payload["fields"] = redact_sensitive_data(extra_fields) if self.redact else extra_fields
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            payload["exception"] = redact_sensitive_text(exc_text) if self.redact else exc_text
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(*, level: str = "INFO", log_format: str = "json", redact: bool = True) -> None:
    root = logging.getLogger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)
    if not root.handlers:
        handler = logging.StreamHandler()
        root.addHandler(handler)
    formatter: logging.Formatter = (
        StructuredJsonFormatter(redact=redact)
        if log_format == "json"
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    for handler in root.handlers:
        handler.setFormatter(formatter)
