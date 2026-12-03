"""Configurable policy settings for the centralized guardrail layer."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailPolicy:
    max_input_chars: int = 1000
    max_output_chars: int = 12_000
    block_prompt_injection: bool = True
    block_jailbreak: bool = True
    block_sensitive_input: bool = True
    block_abusive_input: bool = True
    redact_sensitive_output: bool = True
    enforce_grounding: bool = True
    enforce_numerical_correctness: bool = True
    enforce_citations: bool = True
    validate_cached_responses: bool = True
    allow_code_blocks: bool = False
    blocked_topics: tuple[str, ...] = ()
    custom_abusive_terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.max_input_chars < 1 or self.max_output_chars < 1:
            raise ValueError("Guardrail character limits must be positive.")


DEFAULT_GUARDRAIL_POLICY = GuardrailPolicy()


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _csv_env(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


def configured_guardrail_policy() -> GuardrailPolicy:
    max_input = int(os.getenv("GUARDRAIL_MAX_INPUT_CHARS", str(DEFAULT_GUARDRAIL_POLICY.max_input_chars)))
    max_output = int(os.getenv("GUARDRAIL_MAX_OUTPUT_CHARS", str(DEFAULT_GUARDRAIL_POLICY.max_output_chars)))
    return GuardrailPolicy(
        max_input_chars=max_input,
        max_output_chars=max_output,
        block_prompt_injection=_bool_env("GUARDRAIL_BLOCK_PROMPT_INJECTION", True),
        block_jailbreak=_bool_env("GUARDRAIL_BLOCK_JAILBREAK", True),
        block_sensitive_input=_bool_env("GUARDRAIL_BLOCK_SENSITIVE_INPUT", True),
        block_abusive_input=_bool_env("GUARDRAIL_BLOCK_ABUSIVE_INPUT", True),
        redact_sensitive_output=_bool_env("GUARDRAIL_REDACT_SENSITIVE_OUTPUT", True),
        enforce_grounding=_bool_env("GUARDRAIL_ENFORCE_GROUNDING", True),
        enforce_numerical_correctness=_bool_env("GUARDRAIL_ENFORCE_NUMERICAL_CORRECTNESS", True),
        enforce_citations=_bool_env("GUARDRAIL_ENFORCE_CITATIONS", True),
        validate_cached_responses=_bool_env("GUARDRAIL_VALIDATE_CACHED_RESPONSES", True),
        allow_code_blocks=_bool_env("GUARDRAIL_ALLOW_CODE_BLOCKS", False),
        blocked_topics=_csv_env("GUARDRAIL_BLOCKED_TOPICS"),
        custom_abusive_terms=_csv_env("GUARDRAIL_ABUSIVE_TERMS"),
    )
