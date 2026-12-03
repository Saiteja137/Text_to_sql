"""Configurable Human-in-the-Loop (HITL) escalation policy."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

DEFAULT_SENSITIVE_KEYWORDS = (
    "terminate", "fire", "dismiss", "expel", "disciplinary",
    "compensation decision", "salary adjustment", "layoff", "demote",
)
DEFAULT_COMPLIANCE_KEYWORDS = (
    "gdpr", "hipaa", "ferpa", "soc2", "compliance",
    "audit finding", "regulatory", "legal liability", "subpoena", "whistleblower",
)


@dataclass(frozen=True)
class HitlPolicy:
    enabled: bool = True
    escalate_on_conflicts: bool = True
    escalate_on_sensitive_decisions: bool = True
    escalate_on_compliance: bool = True
    escalate_on_repeated_failures: bool = True
    failure_threshold: int = 2
    escalation_timeout_seconds: int = 3600
    sensitive_keywords: tuple[str, ...] = DEFAULT_SENSITIVE_KEYWORDS
    compliance_keywords: tuple[str, ...] = DEFAULT_COMPLIANCE_KEYWORDS

    def __post_init__(self) -> None:
        if self.failure_threshold < 1 or self.escalation_timeout_seconds < 1:
            raise ValueError("HITL failure_threshold and escalation_timeout_seconds must be positive.")

    def classify_question(self, question: str) -> tuple[str, str] | None:
        """Return (category, reason) if the question requires human judgment, else None."""
        if not self.enabled:
            return None
        lowered = question.casefold()
        if self.escalate_on_compliance:
            for kw in self.compliance_keywords:
                if re.search(rf"\b{re.escape(kw)}\b", lowered):
                    return "compliance", f"Compliance-related question requires human review ('{kw}')."
        if self.escalate_on_sensitive_decisions:
            for kw in self.sensitive_keywords:
                if re.search(rf"\b{re.escape(kw)}\b", lowered):
                    return "sensitive_decision", f"Sensitive business decision requires human review ('{kw}')."
        return None


DEFAULT_HITL_POLICY = HitlPolicy()


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def configured_hitl_policy() -> HitlPolicy:
    return HitlPolicy(
        enabled=_bool_env("HITL_ENABLED", True),
        escalate_on_conflicts=_bool_env("HITL_ESCALATE_ON_CONFLICTS", True),
        escalate_on_sensitive_decisions=_bool_env("HITL_ESCALATE_SENSITIVE_DECISIONS", True),
        escalate_on_compliance=_bool_env("HITL_ESCALATE_COMPLIANCE", True),
        escalate_on_repeated_failures=_bool_env("HITL_ESCALATE_REPEATED_FAILURES", True),
        failure_threshold=int(os.getenv("HITL_FAILURE_THRESHOLD", str(DEFAULT_HITL_POLICY.failure_threshold))),
        escalation_timeout_seconds=int(os.getenv("HITL_TIMEOUT_SECONDS", str(DEFAULT_HITL_POLICY.escalation_timeout_seconds))),
    )
