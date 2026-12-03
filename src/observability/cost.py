"""LLM token cost estimation helpers."""

from __future__ import annotations

import os

# Approximate USD per 1M tokens (input, output) for local cost visibility.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "qwen/qwen3-32b": (0.29, 0.59),
}
DEFAULT_INPUT_PER_1M = float(os.getenv("LLM_COST_INPUT_PER_1M", "0.20"))
DEFAULT_OUTPUT_PER_1M = float(os.getenv("LLM_COST_OUTPUT_PER_1M", "0.60"))


def estimate_model_cost_usd(
    model: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None = None,
) -> float:
    in_tokens = max(0, int(prompt_tokens or 0))
    out_tokens = max(0, int(completion_tokens or 0))
    cached = min(in_tokens, max(0, int(cached_tokens or 0)))
    uncached_in = in_tokens - cached

    normalized = (model or "").strip().casefold()
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(normalized, (DEFAULT_INPUT_PER_1M, DEFAULT_OUTPUT_PER_1M))
    # Cached prompt tokens are typically discounted (~50%).
    cost = (uncached_in * in_rate + cached * (in_rate * 0.5) + out_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)
