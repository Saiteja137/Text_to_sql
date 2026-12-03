"""Load packaged purpose-specific prompts once per backend process."""

from __future__ import annotations

from hashlib import sha256
from importlib.resources import files
from typing import Any

import yaml


def _load_yaml(filename: str) -> dict[str, Any]:
    try:
        data = yaml.safe_load(files(__name__).joinpath(filename).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Could not load prompts/{filename}.") from exc
    if not isinstance(data, dict):
        raise ValueError(f"prompts/{filename} must define a YAML mapping.")
    return data


def _require_text(data: dict[str, Any], key: str, filename: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"prompts/{filename} must define non-empty '{key}'.")
    return value


_sql = _load_yaml("sql_agent.yaml")
SQL_SYSTEM_PROMPT = _require_text(_sql, "system_prompt", "sql_agent.yaml")
SQL_PROMPT_REVISION = sha256(SQL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()

_router = _load_yaml("intent_router.yaml")
ROUTER_SYSTEM_PROMPT = _require_text(_router, "system_prompt", "intent_router.yaml")
DEFAULT_CLARIFICATION_PROMPT = _require_text(_router, "default_clarification", "intent_router.yaml")

_answer = _load_yaml("grounded_answer.yaml")
EVIDENCE_ANSWER_PROMPT = _require_text(_answer, "evidence_selection_prompt", "grounded_answer.yaml")
INSUFFICIENT_EVIDENCE_MESSAGE = _require_text(_answer, "insufficient_evidence_message", "grounded_answer.yaml")

_guardrails = _load_yaml("guardrails.yaml")
GUARDRAIL_QUESTION_ERROR = _require_text(_guardrails, "question_error", "guardrails.yaml")
GUARDRAIL_OMITTED_TEXT = _require_text(_guardrails, "omitted_text", "guardrails.yaml")
_refusals = _guardrails.get("refusal_messages")
if not isinstance(_refusals, dict):
    raise ValueError("prompts/guardrails.yaml must define 'refusal_messages'.")
GUARDRAIL_REFUSAL_MESSAGES: dict[str, str] = {
    str(k): str(v) for k, v in _refusals.items()
}

_evaluation = _load_yaml("evaluation.yaml")
EVALUATION_JUDGE_PROMPT = _require_text(_evaluation, "judge_prompt", "evaluation.yaml")


def format_judge_prompt(*, question: str, answer: str, expected: str) -> str:
    """Render the centralized LLM-as-a-judge evaluation prompt with dynamic placeholders."""
    return EVALUATION_JUDGE_PROMPT.format(question=question, answer=answer, expected=expected)
