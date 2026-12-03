"""Cooperative deadline for agent calls and progress reporting."""

from contextvars import ContextVar
from time import monotonic


agent_deadline: ContextVar[float | None] = ContextVar("agent_deadline", default=None)


def remaining_seconds() -> float | None:
    deadline = agent_deadline.get()
    return None if deadline is None else max(0.0, deadline - monotonic())


def check_budget() -> None:
    if remaining_seconds() == 0:
        raise TimeoutError("The agent's time budget expired.")


def retry_fits(delay: float) -> bool:
    remaining = remaining_seconds()
    return remaining is None or delay < remaining
