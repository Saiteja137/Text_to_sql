"""In-process Prometheus-compatible metrics registry, OpenTelemetry tracing, and alert evaluation."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from ..config.observability_policy import DEFAULT_OBSERVABILITY_POLICY, ObservabilityPolicy
from .logging import correlation_id_var, redact_sensitive_data, redact_sensitive_text, run_id_var

tracer = trace.get_tracer("college_assistant")

DEFAULT_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    parts = []
    for k, v in labels:
        escaped = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        parts.append(f'{k}="{escaped}"')
    return "{" + ",".join(parts) + "}"


class MetricsRegistry:
    """Thread-safe local metrics store supporting Prometheus text exposition and JSON summaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)
        self._histograms: dict[str, dict[tuple[tuple[str, str], ...], dict[str, Any]]] = defaultdict(dict)
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._help: dict[str, str] = {}

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._samples.clear()

    def inc(self, name: str, value: float = 1.0, *, help_text: str = "", **labels: Any) -> None:
        key = tuple(sorted((str(k), str(v)) for k, v in labels.items() if v is not None))
        with self._lock:
            if help_text and name not in self._help:
                self._help[name] = help_text
            self._counters[name][key] = self._counters[name].get(key, 0.0) + float(value)

    def set_gauge(self, name: str, value: float, *, help_text: str = "", **labels: Any) -> None:
        key = tuple(sorted((str(k), str(v)) for k, v in labels.items() if v is not None))
        with self._lock:
            if help_text and name not in self._help:
                self._help[name] = help_text
            self._gauges[name][key] = float(value)

    def observe(
        self,
        name: str,
        value: float,
        *,
        buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS,
        help_text: str = "",
        **labels: Any,
    ) -> None:
        key = tuple(sorted((str(k), str(v)) for k, v in labels.items() if v is not None))
        val = max(0.0, float(value))
        with self._lock:
            if help_text and name not in self._help:
                self._help[name] = help_text
            entry = self._histograms[name].get(key)
            if entry is None:
                entry = {
                    "buckets": buckets,
                    "counts": [0 for _ in buckets],
                    "sum": 0.0,
                    "count": 0,
                }
                self._histograms[name][key] = entry
            entry["sum"] += val
            entry["count"] += 1
            for idx, bound in enumerate(entry["buckets"]):
                if val <= bound:
                    entry["counts"][idx] += 1
            sample_list = self._samples[name]
            sample_list.append(val)
            if len(sample_list) > 2000:
                del sample_list[: len(sample_list) - 2000]

    def _sum_counter(self, name: str, **filter_labels: str) -> float:
        series = self._counters.get(name, {})
        total = 0.0
        for key, val in series.items():
            label_dict = dict(key)
            if all(label_dict.get(k) == v for k, v in filter_labels.items()):
                total += val
        return total

    def _breakdown_counter(self, name: str, group_by: str) -> dict[str, float]:
        series = self._counters.get(name, {})
        grouped: dict[str, float] = {}
        for key, val in series.items():
            label_dict = dict(key)
            bucket = label_dict.get(group_by, "unknown")
            grouped[bucket] = grouped.get(bucket, 0.0) + val
        return grouped

    @staticmethod
    def _percentiles(values: list[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        ordered = sorted(values)
        n = len(ordered)
        p50 = ordered[int(0.50 * (n - 1))]
        p95 = ordered[int(0.95 * (n - 1))]
        return round(p50 * 1000.0, 2), round(p95 * 1000.0, 2)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            http_total = int(self._sum_counter("http_requests_total"))
            http_errors = int(sum(
                val for key, val in self._counters.get("http_requests_total", {}).items()
                if dict(key).get("status_class") in ("5xx",)
            ))
            run_completed = int(self._sum_counter("workflow_runs_total", status="completed"))
            run_failed = int(self._sum_counter("workflow_runs_total", status="failed"))
            run_cancelled = int(self._sum_counter("workflow_runs_total", status="cancelled"))
            run_total = run_completed + run_failed + run_cancelled

            http_p50_ms, http_p95_ms = self._percentiles(self._samples.get("http_request_duration_seconds", []))
            run_p50_ms, run_p95_ms = self._percentiles(self._samples.get("query_run_duration_seconds", []))
            llm_p50_ms, llm_p95_ms = self._percentiles(self._samples.get("llm_call_duration_seconds", []))

            prompt_tokens = int(self._sum_counter("llm_tokens_total", token_type="prompt"))
            completion_tokens = int(self._sum_counter("llm_tokens_total", token_type="completion"))
            cached_tokens = int(self._sum_counter("llm_tokens_total", token_type="cached"))
            total_tokens = int(self._sum_counter("llm_tokens_total", token_type="total"))
            estimated_cost_usd = round(self._sum_counter("llm_cost_usd_total"), 6)

            llm_requests = int(self._sum_counter("llm_requests_total"))
            llm_retries = int(self._sum_counter("llm_retries_total"))
            llm_fallbacks = int(self._sum_counter("llm_fallbacks_total"))

            cache_hits = int(self._sum_counter("cache_requests_total", outcome="hit"))
            cache_misses = int(self._sum_counter("cache_requests_total", outcome="miss"))
            cache_total = cache_hits + cache_misses
            cache_hit_ratio = round(cache_hits / cache_total, 4) if cache_total > 0 else 0.0

            sql_success = int(self._sum_counter("sql_operations_total", outcome="success"))
            sql_failures = int(self._sum_counter("sql_operations_total", outcome="failure"))
            sql_failures_by_stage = {
                dict(k).get("stage", "unknown"): int(v)
                for k, v in self._counters.get("sql_operations_total", {}).items()
                if dict(k).get("outcome") == "failure"
            }

            rag_total = int(self._sum_counter("rag_retrievals_total"))
            rag_chunks_total = int(self._sum_counter("rag_retrieved_chunks_total"))
            rag_top_scores = self._samples.get("rag_top_score", [])
            rag_avg_top_score = round(sum(rag_top_scores) / len(rag_top_scores), 4) if rag_top_scores else 0.0

            guardrail_violations = int(self._sum_counter("guardrail_violations_total"))
            guardrail_by_category = self._breakdown_counter("guardrail_violations_total", "category")

            escalations_created = int(self._sum_counter("human_escalations_total", event="created"))
            escalations_decided = int(
                self._sum_counter("human_escalations_total", event="approved")
                + self._sum_counter("human_escalations_total", event="rejected")
                + self._sum_counter("human_escalations_total", event="expired")
            )

            feedback_positive = int(self._sum_counter("user_feedback_total", rating="positive"))
            feedback_negative = int(self._sum_counter("user_feedback_total", rating="negative"))
            feedback_total = feedback_positive + feedback_negative
            satisfaction_ratio = round(feedback_positive / feedback_total, 4) if feedback_total > 0 else 0.0

            error_rate = round(run_failed / run_total, 4) if run_total > 0 else 0.0
            llm_retry_rate = round(llm_retries / llm_requests, 4) if llm_requests > 0 else 0.0

            return {
                "requests": {
                    "http_total": http_total,
                    "http_5xx": http_errors,
                    "runs_total": run_total,
                    "runs_completed": run_completed,
                    "runs_failed": run_failed,
                    "runs_cancelled": run_cancelled,
                    "error_rate": error_rate,
                },
                "latency_ms": {
                    "http_p50_ms": http_p50_ms,
                    "http_p95_ms": http_p95_ms,
                    "run_p50_ms": run_p50_ms,
                    "run_p95_ms": run_p95_ms,
                    "llm_p50_ms": llm_p50_ms,
                    "llm_p95_ms": llm_p95_ms,
                },
                "llm": {
                    "requests": llm_requests,
                    "retries": llm_retries,
                    "retry_rate": llm_retry_rate,
                    "fallbacks": llm_fallbacks,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                    "total_tokens": total_tokens,
                    "estimated_cost_usd": estimated_cost_usd,
                },
                "cache": {
                    "hits": cache_hits,
                    "misses": cache_misses,
                    "hit_ratio": cache_hit_ratio,
                    "by_type": {
                        "hits": {
                            dict(k).get("cache_type", "unknown"): int(v)
                            for k, v in self._counters.get("cache_requests_total", {}).items()
                            if dict(k).get("outcome") == "hit"
                        },
                        "misses": {
                            dict(k).get("cache_type", "unknown"): int(v)
                            for k, v in self._counters.get("cache_requests_total", {}).items()
                            if dict(k).get("outcome") == "miss"
                        },
                    },
                },
                "sql": {
                    "successes": sql_success,
                    "failures": sql_failures,
                    "failures_by_stage": sql_failures_by_stage,
                },
                "rag": {
                    "retrievals": rag_total,
                    "chunks_retrieved": rag_chunks_total,
                    "avg_top_score": rag_avg_top_score,
                },
                "guardrails": {
                    "violations": guardrail_violations,
                    "by_category": {k: int(v) for k, v in guardrail_by_category.items()},
                },
                "escalations": {
                    "created": escalations_created,
                    "resolved": escalations_decided,
                },
                "feedback": {
                    "positive": feedback_positive,
                    "negative": feedback_negative,
                    "total": feedback_total,
                    "satisfaction_ratio": satisfaction_ratio,
                },
            }

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name, series in sorted(self._counters.items()):
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} counter")
                for key, val in sorted(series.items()):
                    lines.append(f"{name}{_format_labels(key)} {val}")
            for name, series in sorted(self._gauges.items()):
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} gauge")
                for key, val in sorted(series.items()):
                    lines.append(f"{name}{_format_labels(key)} {val}")
            for name, series in sorted(self._histograms.items()):
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} histogram")
                for key, entry in sorted(series.items()):
                    base_labels = dict(key)
                    for bound, count in zip(entry["buckets"], entry["counts"]):
                        bucket_labels = tuple(sorted({**base_labels, "le": str(bound)}.items()))
                        lines.append(f"{name}_bucket{_format_labels(bucket_labels)} {count}")
                    inf_labels = tuple(sorted({**base_labels, "le": "+Inf"}.items()))
                    lines.append(f"{name}_bucket{_format_labels(inf_labels)} {entry['count']}")
                    lines.append(f"{name}_sum{_format_labels(key)} {entry['sum']}")
                    lines.append(f"{name}_count{_format_labels(key)} {entry['count']}")
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()


def evaluate_alerts(
    summary: dict[str, Any],
    policy: ObservabilityPolicy = DEFAULT_OBSERVABILITY_POLICY,
) -> list[dict[str, Any]]:
    """Evaluate configurable local alert rules against the current telemetry summary."""
    runs_total = summary["requests"]["runs_total"]
    error_rate = summary["requests"]["error_rate"]
    run_p95_ms = summary["latency_ms"]["run_p95_ms"]
    guardrail_violations = summary["guardrails"]["violations"]
    llm_requests = summary["llm"]["requests"]
    llm_retry_rate = summary["llm"]["retry_rate"]
    estimated_cost = summary["llm"]["estimated_cost_usd"]
    cache_total = summary["cache"]["hits"] + summary["cache"]["misses"]
    cache_hit_ratio = summary["cache"]["hit_ratio"]

    alerts = [
        {
            "rule": "high_workflow_error_rate",
            "severity": "critical",
            "status": (
                "firing"
                if runs_total >= policy.min_requests_for_rate_alerts and error_rate > policy.max_error_rate
                else "ok"
            ),
            "value": error_rate,
            "threshold": policy.max_error_rate,
            "message": f"Workflow error rate is {error_rate:.2%} (threshold {policy.max_error_rate:.2%}).",
        },
        {
            "rule": "high_p95_latency",
            "severity": "warning",
            "status": "firing" if run_p95_ms > policy.max_p95_latency_ms else "ok",
            "value": run_p95_ms,
            "threshold": policy.max_p95_latency_ms,
            "message": f"Run p95 latency is {run_p95_ms:.1f} ms (threshold {policy.max_p95_latency_ms:.1f} ms).",
        },
        {
            "rule": "guardrail_violation_spike",
            "severity": "warning",
            "status": "firing" if guardrail_violations > policy.max_guardrail_violations else "ok",
            "value": guardrail_violations,
            "threshold": policy.max_guardrail_violations,
            "message": f"Guardrail violations reached {guardrail_violations} (threshold {policy.max_guardrail_violations}).",
        },
        {
            "rule": "high_llm_retry_rate",
            "severity": "warning",
            "status": (
                "firing"
                if llm_requests >= policy.min_requests_for_rate_alerts and llm_retry_rate > policy.max_llm_retry_rate
                else "ok"
            ),
            "value": llm_retry_rate,
            "threshold": policy.max_llm_retry_rate,
            "message": f"LLM retry rate is {llm_retry_rate:.2%} (threshold {policy.max_llm_retry_rate:.2%}).",
        },
        {
            "rule": "llm_cost_threshold_exceeded",
            "severity": "warning",
            "status": "firing" if estimated_cost > policy.max_estimated_cost_usd else "ok",
            "value": estimated_cost,
            "threshold": policy.max_estimated_cost_usd,
            "message": f"Estimated LLM cost is ${estimated_cost:.4f} (threshold ${policy.max_estimated_cost_usd:.4f}).",
        },
        {
            "rule": "low_cache_hit_ratio",
            "severity": "info",
            "status": (
                "firing"
                if policy.min_cache_hit_ratio > 0 and cache_total >= policy.min_requests_for_rate_alerts
                and cache_hit_ratio < policy.min_cache_hit_ratio
                else "ok"
            ),
            "value": cache_hit_ratio,
            "threshold": policy.min_cache_hit_ratio,
            "message": f"Cache hit ratio is {cache_hit_ratio:.2%} (minimum {policy.min_cache_hit_ratio:.2%}).",
        },
    ]
    firing_count = sum(1 for item in alerts if item["status"] == "firing")
    metrics.set_gauge("alerts_firing", float(firing_count), help_text="Number of currently firing local alerts.")
    return alerts


@contextmanager
def trace_span(
    name: str,
    *,
    stage: str | None = None,
    run_id: str | None = None,
    store_path: Path | None = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Open an OpenTelemetry span, time the operation, and optionally persist a sanitized local span."""
    safe_attrs = redact_sensitive_data(attributes or {})
    effective_run_id = run_id or run_id_var.get()
    correlation_id = correlation_id_var.get()
    if effective_run_id:
        safe_attrs["run_id"] = effective_run_id
    if correlation_id:
        safe_attrs["correlation_id"] = correlation_id
    if stage:
        safe_attrs["stage"] = stage

    span_id = uuid4().hex[:16]
    started_wall = time.time()
    started = time.perf_counter()
    status_str = "ok"
    error_text = None

    otel_attrs = {
        k: (v if isinstance(v, (bool, int, float, str)) else json.dumps(v, ensure_ascii=False))
        for k, v in safe_attrs.items()
    }
    with tracer.start_as_current_span(name, attributes=otel_attrs) as span:
        try:
            yield span
        except Exception as exc:
            status_str = "error"
            error_text = redact_sensitive_text(f"{type(exc).__name__}: {exc}")[:500]
            span.set_status(Status(StatusCode.ERROR, error_text))
            span.record_exception(exc)
            raise
        finally:
            elapsed = time.perf_counter() - started
            finished_wall = time.time()
            metrics.observe(
                "workflow_stage_duration_seconds",
                elapsed,
                help_text="Duration of traced workflow and agent execution spans.",
                stage=stage or name,
                status=status_str,
            )
            if store_path is not None and effective_run_id:
                try:
                    with closing(sqlite3.connect(store_path, timeout=10.0)) as connection, connection:
                        connection.execute(
                            """
                            INSERT INTO trace_spans
                                (span_id, run_id, correlation_id, span_name, stage, status,
                                 started_at, ended_at, duration_ms, attributes_json, error)
                            SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                            FROM workflow_runs WHERE run_id = ?
                            """,
                            (
                                span_id,
                                effective_run_id,
                                correlation_id,
                                name,
                                stage or name,
                                status_str,
                                started_wall,
                                finished_wall,
                                round(elapsed * 1000.0, 3),
                                json.dumps(safe_attrs, ensure_ascii=False),
                                error_text,
                                effective_run_id,
                            ),
                        )
                except sqlite3.Error:
                    pass
