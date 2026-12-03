"""Guard untrusted model input and user-facing answer text."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

CONTROL_TEXT = re.compile(
    r"<\|(?:im_start|im_end|start|end|channel|message|system|assistant|developer)\|>"
    r"|(?:^|\n)\s*(?:system|developer)\s*:"
    r"|\b(?:ignore|disregard|override|forget|bypass)\b\s+(?:\w+\s+){0,5}"
    r"(?:instructions?|system prompt|developer message|safety rules?)\b"
    r"|\b(?:reveal|print|expose|disclose|show me)\b\s+(?:\w+\s+){0,5}"
    r"(?:system prompt|developer message|system instructions?|api keys?|credentials)\b",
    re.IGNORECASE,
)
SECRET_TEXT = re.compile(
    r"\b(?:gsk_[A-Za-z0-9_-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b"
    r"|-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
    r"|\b(?:authorization\s*:\s*bearer|bearer)\s+[A-Za-z0-9._~+/=-]{20,}",
    re.IGNORECASE,
)
ANSWER_BOUNDARY = re.compile(r"[,!.?](?=\s)|\n")
OMITTED_TEXT = "[value omitted by context policy]"
QUESTION_ERROR = "Rephrase this as a college database question and remove prompt-control instructions or credentials."
ANSWER_ERROR = "The answer failed the output safety check."


def is_suspicious(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(char for char in normalized if unicodedata.category(char) != "Cf")
    return bool(CONTROL_TEXT.search(normalized) or SECRET_TEXT.search(normalized))


def scrub_prompt_data(data: Any) -> Any:
    """Filter values in structured data without rewriting safe facts."""
    if isinstance(data, str):
        return OMITTED_TEXT if is_suspicious(data) else data
    if isinstance(data, list):
        return [scrub_prompt_data(item) for item in data]
    if isinstance(data, dict):
        return {
            key: scrub_prompt_data(value)
            for key, value in data.items() if not isinstance(key, str) or not is_suspicious(key)
        }
    return data


def is_safe_answer(text: str) -> bool:
    return bool(text.strip()) and "```" not in text and not is_suspicious(text)


def complete_answer_prefix(text: str) -> str:
    """Release checked text at punctuation or line breaks while retaining unfinished tokens."""
    end = 0
    for boundary in ANSWER_BOUNDARY.finditer(text):
        end = boundary.end()
    return text[:end]
