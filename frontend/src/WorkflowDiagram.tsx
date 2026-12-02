import { useEffect, useLayoutEffect, useRef, useState } from "react";

const labels = {
  queued: "Request received",
  memory: "Retrieve conversation memory",
  schema: "Read SQLite schema",
  cache: "Look up cached SQL",
  generation: "Generate SQL",
  evaluation: "Evaluate relevance",
  syntax: "Validate syntax",
  identifiers: "Validate tables and columns",
  security: "Check read-only security",
  retry: "Retry with feedback",
  workflow: "Prepare validated SQL",
  execution: "Execute read-only query",
  response: "Deliver query results",
} as const;

type Stage = keyof typeof labels;
type StageStatus = "running" | "completed" | "failed" | "retrying" | "waiting" | "skipped";

export type WorkflowEvent = {
  id: number;
  stage: string;
  status: string;
  detail: string;
  attempt: number | null;
  created_at: number;
  metadata?: { check?: string; cache_hit?: boolean };
};

type Snapshot = {
  status: string;
  created_at: number;
  updated_at: number;
  server_time: number;
  receivedAt: number;
  events: WorkflowEvent[];
};

type Activity = {
  event: WorkflowEvent;
  seconds: number | null;
  rejected: number;
  lastRejection?: string;
};

function eventStage(event: WorkflowEvent): Stage | undefined {
  const stage = event.stage === "validation"
    ? event.metadata?.check === "schema" ? "identifiers" : event.metadata?.check ?? "syntax"
    : event.stage;
  return Object.prototype.hasOwnProperty.call(labels, stage) ? stage as Stage : undefined;
}

function formatTime(seconds: number) {
  if (seconds < 0.001) return "<1 ms";
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
}

function readActivity(run: Snapshot | null, now: number) {
  const stages = new Map<Stage, Activity>();
  let current: Stage | undefined;
  let open: { stage: Stage; started: number } | undefined;

  function closeSpan(at: number) {
    if (!open) return;
    const entry = stages.get(open.stage);
    if (entry) entry.seconds = (entry.seconds ?? 0) + Math.max(0, at - open.started);
    open = undefined;
  }

  for (const event of run?.events ?? []) {
    const stage = eventStage(event);
    if (!stage) continue;
    const prior = stages.get(stage);
    if (open) {
      const abandoned = open.stage !== stage ? stages.get(open.stage) : undefined;
      if (abandoned) {
        abandoned.event = {
          ...abandoned.event,
          status: open.stage === "queued" || open.stage === "retry" ? "completed" : "skipped",
        };
      }
      closeSpan(event.created_at);
    }
    stages.set(stage, {
      event,
      seconds: prior?.seconds ?? null,
      rejected: (prior?.rejected ?? 0) + (event.status === "retrying" ? 1 : 0),
      lastRejection: event.status === "retrying" ? event.detail : prior?.lastRejection,
    });
    if (event.status === "running") open = { stage, started: event.created_at };

    // A workflow-level error can wrap a more specific rejection.
    if (stage === "workflow" && event.status === "failed" && !prior && current) {
      const last = stages.get(current);
      if (last && ["failed", "retrying"].includes(last.event.status)) {
        last.event = { ...last.event, status: "failed" };
        stages.delete(stage);
        continue;
      }
    }
    current = stage;
  }
  closeSpan(now);
  return { stages, current };
}

const statusLabels: Record<StageStatus, string> = {
  running: "Running",
  completed: "Done",
  failed: "Failed",
  retrying: "Rejected",
  waiting: "Waiting",
  skipped: "Skipped",
};

export function WorkflowDiagram({ run, starting, cacheEnabled }: {
  run: Snapshot | null;
  starting: boolean;
  cacheEnabled: boolean | null;
}) {
  const [tick, setTick] = useState(0);
  const graph = useRef<HTMLDivElement>(null);
  const cursor = useRef<HTMLSpanElement>(null);
  const lastEventId = useRef(0);
  const finished = run?.status === "completed" || run?.status === "failed";
  const now = run
    ? finished ? run.updated_at : run.server_time + Math.max(0, tick - run.receivedAt) / 1000
    : 0;
  const { stages, current } = readActivity(run, now);
  const active = current ?? (starting ? "queued" : undefined);
  const cacheHit = Boolean(stages.get("cache")?.event.metadata?.cache_hit);
  const activeEvent = active ? stages.get(active)?.event : undefined;
  const stillWaiting = !finished && activeEvent?.status === "running"
    && now - activeEvent.created_at >= 5;

  useEffect(() => {
    if (!run || finished) return;
    const timer = window.setInterval(() => setTick(performance.now()), 100);
    return () => window.clearInterval(timer);
  }, [run, finished]);

  useLayoutEffect(() => {
    const container = graph.current;
    const marker = cursor.current;
    if (!run) lastEventId.current = 0;
    if (!container || !marker || !active) return;

    const transformAt = (stage: Stage) => {
      const target = container.querySelector(`[data-stage="${stage}"] .flow-port`);
      if (!target) return "none";
      const origin = container.getBoundingClientRect();
      const port = target.getBoundingClientRect();
      return `translate(${port.left - origin.left + port.width / 2}px, ${port.top - origin.top + port.height / 2}px)`;
    };
    const stops: Stage[] = [];
    for (const event of run?.events ?? []) {
      if (event.id <= lastEventId.current) continue;
      lastEventId.current = event.id;
      const stage = eventStage(event);
      if (!stage || (stage === "workflow" && event.status === "failed" && active !== stage)) continue;
      if (stops.at(-1) !== stage) stops.push(stage);
    }
    if (stops.at(-1) !== active) stops.push(active);

    const previousTransform = getComputedStyle(marker).transform;
    marker.getAnimations().forEach((animation) => animation.cancel());
    marker.style.transform = transformAt(active);
    if (previousTransform !== "none" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      marker.animate(
        [{ transform: previousTransform }, ...stops.map((stage) => ({ transform: transformAt(stage) }))],
        { duration: Math.min(840, stops.length * 120), easing: "ease-in-out" },
      );
    }
    const observer = new ResizeObserver(() => {
      marker.style.transform = transformAt(active);
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [active, run, stillWaiting]);

  function node(stage: Stage) {
    const entry = stages.get(stage);
    const skipped = (stage === "cache" && cacheEnabled === false)
      || ((stage === "generation" || stage === "evaluation") && cacheHit);
    const status = (entry?.event.status ?? (active === stage ? "running" : skipped ? "skipped" : "waiting")) as StageStatus;
    const duration = stage === "evaluation" && entry
      ? "Shared model call"
      : entry?.seconds != null ? formatTime(entry.seconds) : "—";
    return (
      <div className="flow-node" data-stage={stage} data-status={status} aria-current={active === stage ? "step" : undefined}>
        <span className="flow-port" aria-hidden="true" />
        <div className="flow-node-label">
          <strong>{labels[stage]}</strong>
          <span>{statusLabels[status]}{entry?.event.attempt ? ` · Attempt ${entry.event.attempt}` : ""}{entry?.rejected ? ` · ${entry.rejected} rejected` : ""}</span>
          {entry?.lastRejection && (
            <details className="flow-rejection">
              <summary>Last rejection</summary>
              <p>{entry.lastRejection}</p>
            </details>
          )}
        </div>
        <span className="flow-time">{duration}</span>
      </div>
    );
  }

  return (
    <>
      <div className="flow-summary">
        <strong role="status">{active ? `${labels[active]} · ${finished ? run?.status === "failed" ? "Failed" : "Complete" : activeEvent?.status === "running" || !activeEvent ? "Running" : "In progress"}` : "Ready for a question"}</strong>
        <span>Total <b className="flow-time">{run ? formatTime(Math.max(0, now - run.created_at)) : "—"}</b></span>
      </div>
      <div className="flow-graph" ref={graph} aria-label="Query workflow architecture">
        <div className="flow-main">
          {node("queued")}
          {node("memory")}
          {node("schema")}
          {node("cache")}
          <div className="flow-loop">
            <div className="flow-checks">
              <div className={`flow-branch${cacheHit ? " is-hit" : ""}`}>
                <div className="flow-model">
                  <span className="flow-caption">Cache miss or retry</span>
                  {node("generation")}
                  {node("evaluation")}
                </div>
                <span className="flow-bypass">Cache hit ↓</span>
              </div>
              <div className="flow-validation">
                {node("syntax")}
                {node("identifiers")}
                {node("security")}
              </div>
            </div>
            <aside className={`flow-feedback${stages.has("retry") ? " was-used" : ""}`}>
              <span className="flow-caption">↶ Back to model</span>
              {node("retry")}
            </aside>
          </div>
          {node("workflow")}
          {node("execution")}
          {node("response")}
        </div>
        <span className="flow-cursor" ref={cursor} data-visible={Boolean(active)} data-failed={run?.status === "failed"} aria-hidden="true" />
      </div>
      {activeEvent && <p className="flow-detail">{activeEvent.detail}</p>}
      {stillWaiting && (
        <p className="flow-detail">Still waiting at this stage.</p>
      )}
    </>
  );
}
