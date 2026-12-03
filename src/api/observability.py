"""Local observability endpoints: Prometheus /metrics, summaries, alerts, traces, and HTML dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse

from ..auth.identity import Authenticated
from ..config.observability_policy import DEFAULT_OBSERVABILITY_POLICY
from ..config.settings import Settings
from ..observability.metrics import evaluate_alerts, metrics
from ..observability.tracking import get_run_trace


def _require_observability_access(identity: Authenticated) -> None:
    if identity.grant.role != "data_admin":
        raise HTTPException(status_code=403, detail="Observability access requires the data_admin role.")


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Multi-Agent Chatbot Local Observability Dashboard</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f1f5f9; --muted: #94a3b8; --ok: #22c55e; --warn: #f59e0b; --crit: #ef4444; --accent: #38bdf8; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 1.4rem; }
    .controls { display: flex; gap: 8px; align-items: center; }
    input { background: var(--card); color: var(--text); border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; width: 260px; }
    button { background: var(--accent); color: #0f172a; font-weight: 600; border: 0; border-radius: 6px; padding: 7px 14px; cursor: pointer; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .card { background: var(--card); border-radius: 10px; padding: 14px 16px; border: 1px solid #334155; }
    .label { color: var(--muted); font-size: 0.82rem; margin-bottom: 6px; }
    .value { font-size: 1.5rem; font-weight: 700; }
    .sub { color: var(--muted); font-size: 0.8rem; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; background: var(--card); border-radius: 10px; overflow: hidden; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid #334155; font-size: 0.9rem; }
    .badge { padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; }
    .ok { background: rgba(34,197,94,0.18); color: var(--ok); }
    .firing { background: rgba(239,68,68,0.2); color: var(--crit); }
    a { color: var(--accent); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Local Multi-Agent Observability</h1>
      <div class="sub">Prometheus endpoint: <a href="/metrics">/metrics</a> | Auto-refreshes every 5s</div>
    </div>
    <div class="controls">
      <input id="token" type="password" placeholder="Bearer JWT token (data_admin)" />
      <button onclick="refresh()">Refresh</button>
    </div>
  </header>
  <div id="status" class="sub" style="margin-bottom:12px;">Enter a data_admin Bearer token to stream live metrics.</div>
  <div class="grid" id="cards"></div>
  <h2 style="font-size:1.1rem;margin:16px 0 10px;">Configurable Alerts</h2>
  <table>
    <thead><tr><th>Rule</th><th>Severity</th><th>Status</th><th>Value</th><th>Threshold</th><th>Detail</th></tr></thead>
    <tbody id="alerts"></tbody>
  </table>
<script>
const cardsEl = document.getElementById('cards');
const alertsEl = document.getElementById('alerts');
const statusEl = document.getElementById('status');
function card(label, value, sub) {
  return `<div class="card"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub || ''}</div></div>`;
}
async function refresh() {
  const token = document.getElementById('token').value.trim();
  if (!token) return;
  try {
    const res = await fetch('/api/observability/summary', { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok) { statusEl.textContent = `Auth/fetch error: HTTP ${res.status}`; return; }
    const data = await res.json();
    const s = data.metrics;
    statusEl.textContent = `Last updated: ${new Date().toLocaleTimeString()} | Active runs: ${data.active_runs}`;
    cardsEl.innerHTML = [
      card('Workflow Runs', s.requests.runs_total, `Completed: ${s.requests.runs_completed} | Failed: ${s.requests.runs_failed}`),
      card('Run Latency (p50 / p95)', `${s.latency_ms.run_p50_ms} / ${s.latency_ms.run_p95_ms} ms`, `HTTP p95: ${s.latency_ms.http_p95_ms} ms`),
      card('Tokens & Cost', s.llm.total_tokens, `Est. cost: $${s.llm.estimated_cost_usd.toFixed(4)}`),
      card('LLM Retries / Fallbacks', `${s.llm.retries} / ${s.llm.fallbacks}`, `Retry rate: ${(s.llm.retry_rate * 100).toFixed(1)}%`),
      card('Cache Hit Ratio', `${(s.cache.hit_ratio * 100).toFixed(1)}%`, `Hits: ${s.cache.hits} | Misses: ${s.cache.misses}`),
      card('SQL Success / Failures', `${s.sql.successes} / ${s.sql.failures}`, 'Generation, validation & execution'),
      card('RAG Retrievals', s.rag.retrievals, `Chunks: ${s.rag.chunks_retrieved} | Avg top score: ${s.rag.avg_top_score}`),
      card('Guardrail Violations', s.guardrails.violations, `Escalations: ${s.escalations.created} | Feedback +: ${s.feedback.positive}/-${s.feedback.negative}`),
    ].join('');
    alertsEl.innerHTML = data.alerts.map(a =>
      `<tr><td>${a.rule}</td><td>${a.severity}</td><td><span class="badge ${a.status}">${a.status}</span></td><td>${a.value}</td><td>${a.threshold}</td><td>${a.message}</td></tr>`
    ).join('');
  } catch (err) { statusEl.textContent = `Error: ${err}`; }
}
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


def observability_router(settings: Settings, state_path: Path) -> APIRouter:
    router = APIRouter(tags=["Observability"])
    policy = settings.get("OBSERVABILITY_POLICY", DEFAULT_OBSERVABILITY_POLICY)

    @router.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics(request: Request) -> Response:
        active_runs = len(getattr(request.app.state, "run_tasks", ()))
        metrics.set_gauge("active_runs", float(active_runs), help_text="Currently active workflow runs.")
        evaluate_alerts(metrics.summary(), policy)
        return Response(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @router.get("/api/observability/summary")
    async def observability_summary(request: Request, identity: Authenticated) -> dict[str, Any]:
        _require_observability_access(identity)
        summary = metrics.summary()
        alerts = evaluate_alerts(summary, policy)
        return {
            "active_runs": len(getattr(request.app.state, "run_tasks", ())),
            "metrics": summary,
            "alerts": alerts,
        }

    @router.get("/api/observability/alerts")
    async def observability_alerts(identity: Authenticated) -> dict[str, Any]:
        _require_observability_access(identity)
        alerts = evaluate_alerts(metrics.summary(), policy)
        return {
            "firing_count": sum(1 for item in alerts if item["status"] == "firing"),
            "alerts": alerts,
        }

    @router.get("/api/observability/traces/{run_id}")
    async def run_trace(run_id: str, identity: Authenticated) -> dict[str, Any]:
        owner_scope = None if identity.grant.role == "data_admin" else identity.scope
        trace = get_run_trace(state_path, run_id, owner_scope=owner_scope)
        if trace is None:
            raise HTTPException(status_code=404, detail="Workflow run trace not found.")
        return trace

    @router.get("/api/observability/dashboard", response_class=HTMLResponse)
    async def local_dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    return router
