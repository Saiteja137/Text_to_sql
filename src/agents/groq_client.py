"""Groq transport for SQL generation and grounded answers."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from groq import APIConnectionError, APIError, APIStatusError, APITimeoutError, Groq
from httpx import TransportError

from ..observability.model_call import ModelCall
from ..prompts import ROUTER_SYSTEM_PROMPT, SQL_SYSTEM_PROMPT
from ..validation.prompt_safety import QUESTION_ERROR, is_suspicious, scrub_prompt_data
from .contracts import Route, RouteDependency
from .execution_budget import check_budget, remaining_seconds
from .grounding_contracts import EvidenceSelection


logger = logging.getLogger(__name__)
GPT_OSS_MODELS = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
MAX_RETRY_WAIT_SECONDS = 10

QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {"type": "string"},
        "relevant": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["sql", "relevant", "reason"],
    "additionalProperties": False,
}

ROUTING_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": [route.value for route in Route]},
        "confidence": {"type": "number"},
        "sql_question": {"type": ["string", "null"]},
        "rag_question": {"type": ["string", "null"]},
        "dependency": {"anyOf": [
            {"type": "string", "enum": [mode.value for mode in RouteDependency]}, {"type": "null"},
        ]},
        "clarification": {"type": ["string", "null"]},
    },
    "required": ["route", "confidence", "sql_question", "rag_question", "dependency", "clarification"],
    "additionalProperties": False,
}

class GroqClientError(RuntimeError):
    pass


class PermanentModelError(GroqClientError):
    """Non-retryable application, authentication, billing, or content-policy error."""


class PromptSecurityError(PermanentModelError):
    """Input or schema failed security screening and must never be retried."""


class RetryableGroqError(GroqClientError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def retry_delay_seconds(error: RetryableGroqError, attempt: int) -> float:
    return max(2 ** (attempt - 1), error.retry_after or 0)


def retry_delay_with_jitter(
    error: RetryableGroqError,
    attempt: int,
    *,
    base: float = 1.0,
    max_wait: float = MAX_RETRY_WAIT_SECONDS,
) -> float:
    exponential = min(max_wait, base * (2 ** max(0, attempt - 1)))
    jittered = exponential * random.uniform(0.5, 1.0)
    return max(jittered, min(max_wait, error.retry_after or 0.0))


def _retry_after_seconds(error: APIStatusError) -> float | None:
    headers = error.response.headers
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
        value = headers.get(name)
        if not value:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:
            if name != "retry-after":
                continue
            try:
                date = parsedate_to_datetime(value)
                seconds = (date - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(seconds):
            return max(0, seconds)
    return None


@dataclass(frozen=True)
class GeneratedQuery:
    sql: str
    relevant: bool
    reason: str


class SqlGenerator(Protocol):
    def generate_and_evaluate(
        self, question: str, schema: str, previous_sql: str = "", validation_feedback: str = "",
        conversation_history: str = "", memory_examples: str = "", question_cache_context: str = "",
        document_context: str = "",
    ) -> GeneratedQuery: ...


class GroqClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float = 120.0,
        *,
        on_usage: Callable[[ModelCall], None] | None = None,
    ) -> None:
        if not api_key.strip():
            raise GroqClientError(
                "GROQ_API_KEY is missing. Add a Groq API key to .env."
            )
        if not model.strip():
            raise GroqClientError("GROQ_MODEL cannot be blank.")
        if not 1 <= timeout_seconds <= 120:
            raise ValueError("GROQ_TIMEOUT_SECONDS must be between 1 and 120.")

        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.on_usage = on_usage
        self.client = Groq(
            api_key=api_key.strip(),
            timeout=timeout_seconds,
            # LangGraph owns the retry budget, so one attempt means one API request.
            max_retries=0,
        )

    def _invoke(
        self, system_prompt: str, payload: dict[str, Any], *, operation: str, sql_output: bool = False,
        response_schema: tuple[str, dict[str, Any]] | None = None,
        max_completion_tokens: int = 2048,
        timeout_seconds: float | None = None,
    ) -> str:
        check_budget()
        started = time.monotonic()
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        remaining = remaining_seconds()
        if remaining is not None:
            timeout = min(timeout, remaining)
        logger.info(
            "Sending request to Groq operation=%s model=%s timeout_seconds=%s",
            operation,
            self.model,
            timeout,
        )
        usage = None
        try:
            options: dict[str, Any] = {}
            if self.model in GPT_OSS_MODELS:
                options["reasoning_effort"] = "medium" if sql_output else "low"
            if sql_output:
                response_schema = ("generated_sql_query", QUERY_SCHEMA)
            if response_schema is not None:
                name, schema = response_schema
                options["response_format"] = (
                    {"type": "json_schema", "json_schema": {
                        "name": name, "strict": True, "schema": schema,
                    }}
                    if self.model in GPT_OSS_MODELS else {"type": "json_object"}
                )
            if timeout_seconds is not None or remaining is not None:
                options["timeout"] = timeout
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(
                        scrub_prompt_data(payload), ensure_ascii=False, separators=(",", ":"),
                    )},
                ],
                temperature=1 if sql_output else 0.2,
                top_p=1,
                max_completion_tokens=max_completion_tokens,
                stream=False,
                **options,
            )
            usage = getattr(response, "usage", None)
        except APITimeoutError as exc:
            raise RetryableGroqError(
                f"Groq {operation} exceeded its {timeout:g}-second limit."
            ) from exc
        except APIConnectionError as exc:
            raise RetryableGroqError(
                "Could not reach the Groq API. Check the network connection and try again."
            ) from exc
        except APIStatusError as exc:
            request_id = exc.response.headers.get("x-request-id")
            request_suffix = f" Request ID: {request_id}." if request_id else ""
            body = exc.body
            details = body.get("error", body) if isinstance(body, dict) else None
            code = details.get("code") if isinstance(details, dict) else None
            if exc.status_code == 401:
                message = "Groq rejected GROQ_API_KEY. Check that the key is valid and active."
            elif exc.status_code == 429 and code in ("insufficient_quota", "billing_hard_limit_reached"):
                message = "Groq project quota was exceeded. Check project billing and usage limits."
            elif exc.status_code == 429:
                raise RetryableGroqError(
                    "Groq rate limit reached." + request_suffix,
                    _retry_after_seconds(exc),
                ) from exc
            elif exc.status_code in {408, 409} or exc.status_code >= 500:
                raise RetryableGroqError(
                    f"Groq is temporarily unavailable (HTTP {exc.status_code})." + request_suffix,
                    _retry_after_seconds(exc),
                ) from exc
            elif code == "context_length_exceeded":
                message = "The model's context limit was exceeded. Start a new chat or reduce the chat context limit."
            elif code == "json_validate_failed":
                raise RetryableGroqError("Groq could not generate the required structured JSON.") from exc
            elif exc.status_code == 404:
                message = (
                    f"Groq could not find model '{self.model}' or this project cannot access it. "
                    "Check GROQ_MODEL."
                )
            else:
                message = f"Groq rejected the request (HTTP {exc.status_code})."
            raise PermanentModelError(message + request_suffix) from exc
        except (APIError, TransportError) as exc:
            raise RetryableGroqError("The Groq response was interrupted. Please try again.") from exc
        finally:
            if self.on_usage:
                details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
                cached_tokens = getattr(details, "cached_tokens", None) if details is not None else None
                self.on_usage(ModelCall(
                    operation=operation,
                    elapsed_seconds=time.monotonic() - started,
                    prompt_tokens=usage.prompt_tokens if usage is not None else None,
                    completion_tokens=usage.completion_tokens if usage is not None else None,
                    total_tokens=usage.total_tokens if usage is not None else None,
                    cached_tokens=cached_tokens,
                    model=self.model,
                ))

        if not response.choices:
            raise RetryableGroqError("Groq returned no completion choices.")
        choice = response.choices[0]
        if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
            raise PermanentModelError("The model declined the request. Try asking a read-only database question.")
        if choice.finish_reason == "length":
            raise RetryableGroqError("The Groq completion ended before the response was complete.")
        content = (choice.message.content or "").strip()
        if not content:
            raise RetryableGroqError("Groq returned an empty response.")
        logger.info(
            "Groq response received operation=%s model=%s elapsed_seconds=%.1f "
            "response_characters=%s completion_id=%s",
            operation,
            self.model,
            time.monotonic() - started,
            len(content),
            response.id,
        )
        return content

    def classify_intent(
        self, question: str, recent_questions: tuple[str, ...], database_tables: tuple[str, ...],
    ) -> str:
        return self._invoke(
            ROUTER_SYSTEM_PROMPT,
            {"question": question, "recent_questions": list(recent_questions), "approved_database_tables": list(database_tables)},
            operation="classify_intent", response_schema=("intent_route", ROUTING_SCHEMA),
            max_completion_tokens=640, timeout_seconds=min(self.timeout_seconds, 8),
        )

    def generate_and_evaluate(
        self,
        question: str,
        schema: str,
        previous_sql: str = "",
        validation_feedback: str = "",
        conversation_history: str = "",
        memory_examples: str = "",
        question_cache_context: str = "",
        document_context: str = "",
    ) -> GeneratedQuery:
        if is_suspicious(question):
            raise PromptSecurityError(QUESTION_ERROR)
        if is_suspicious(schema):
            raise PromptSecurityError("The database schema contains instruction-like content and cannot be sent to Groq.")
        content = self._invoke(
            SQL_SYSTEM_PROMPT,
            {
                "question": question,
                "question_cache_context": json.loads(question_cache_context) if question_cache_context else None,
                "schema": schema,
                "recent_turns": json.loads(conversation_history or "[]"),
                "examples": json.loads(memory_examples or "[]"),
                "previous_sql": previous_sql,
                "validation_error": validation_feedback,
                **({"document_evidence": json.loads(document_context)} if document_context else {}),
            },
            operation="generate_and_evaluate",
            sql_output=True,
        )
        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RetryableGroqError("Groq returned an invalid structured query response.") from exc
        if (
            not isinstance(result, dict)
            or result.keys() != {"sql", "relevant", "reason"}
            or not isinstance(result["relevant"], bool)
            or not isinstance(result["reason"], str)
            or not isinstance(result["sql"], str)
        ):
            raise RetryableGroqError("Groq returned an invalid structured query response.")
        sql = result["sql"].strip()
        reason = result["reason"].strip()
        if is_suspicious(sql) or is_suspicious(reason):
            raise RetryableGroqError("Groq's SQL response failed the output safety check.")
        return GeneratedQuery(sql=sql, relevant=result["relevant"], reason=reason)

    def select_answer_evidence(self, system_prompt: str, evidence: dict[str, Any]) -> str:
        return self._invoke(
            system_prompt, evidence, operation="select_answer_evidence",
            response_schema=("answer_evidence_selection", EvidenceSelection.model_json_schema()),
            max_completion_tokens=800,
        )
