import { useEffect, useId, useState } from "react";
import { formatTokens } from "./ChatMetrics";
import type { RunMetrics } from "./ChatMetrics";

const labels = {
  queued: "Request received",
  question_cache: "Match cached questions",
  memory: "Retrieve conversation memory",
  schema: "Read SQLite schema",
  cache: "Check SQL cache",
  generation: "Generate SQL",
  evaluation: "Evaluate relevance",
  syntax: "Validate syntax",
  identifiers: "Validate tables and columns",
  security: "Check read-only security",
  retry: "Retry with feedback",
  workflow: "Prepare validated SQL",
  execution: "Execute read-only query",
  answer: "Write grounded answer",
  response: "Deliver response",
} as const;

type Stage = keyof typeof labels;
type StageStatus = "running" | "completed" | "failed" | "retrying" | "waiting" | "skipped";

const positions: Record<Stage, [number, number]> = {
  queued: [24, 34], question_cache: [228, 34], memory: [432, 34], cache: [636, 34], schema: [840, 34],
  retry: [24, 166], generation: [228, 166], evaluation: [432, 166],
  workflow: [24, 298], security: [228, 298], identifiers: [432, 298], syntax: [636, 298],
  execution: [24, 430], answer: [228, 430], response: [432, 430],
};

type Wire = { from: Stage; to: Stage; path: string; branch?: "cache" | "retry" };
const wires: Wire[] = [
  { from: "queued", to: "question_cache", path: "M184 70 H228" },
  { from: "question_cache", to: "memory", path: "M388 70 H432" },
  { from: "memory", to: "cache", path: "M592 70 H636" },
  { from: "cache", to: "schema", path: "M796 70 H840" },
  { from: "schema", to: "generation", path: "M920 106 V133 H308 V166" },
  { from: "cache", to: "syntax", path: "M716 106 V298", branch: "cache" },
  { from: "generation", to: "evaluation", path: "M388 202 H432" },
  { from: "evaluation", to: "syntax", path: "M592 202 H620 V266 H678 V298" },
  { from: "syntax", to: "identifiers", path: "M636 334 H592" },
  { from: "identifiers", to: "security", path: "M432 334 H388" },
  { from: "security", to: "workflow", path: "M228 334 H184" },
  { from: "workflow", to: "execution", path: "M104 370 V430" },
  { from: "execution", to: "answer", path: "M184 466 H228" },
  { from: "answer", to: "response", path: "M388 466 H432" },
  { from: "execution", to: "response", path: "M104 502 V514 H512 V502" },
  { from: "evaluation", to: "retry", path: "M512 238 V252 H104 V238", branch: "retry" },
  { from: "syntax", to: "retry", path: "M716 370 V396 H205 V252 H104 V238", branch: "retry" },
  { from: "identifiers", to: "retry", path: "M512 370 V396 H205 V252 H104 V238", branch: "retry" },
  { from: "security", to: "retry", path: "M308 370 V396 H205 V252 H104 V238", branch: "retry" },
  { from: "retry", to: "generation", path: "M184 202 H228", branch: "retry" },
  { from: "generation", to: "retry", path: "M228 220 H184", branch: "retry" },
];

export type WorkflowEvent = {
  id: number;
  stage: string;
  status: string;
  detail: string;
  attempt: number | null;
  created_at: number;
  metadata?: {
    check?: string; cache_hit?: boolean; sql?: string; schema?: string;
    operation?: string; prompt_tokens?: number; completion_tokens?: number; total_tokens?: number;
    elapsed_seconds?: number;
    recent_history_seconds?: number; long_term_retrieval_seconds?: number;
    retrieval_method?: string;
    candidates?: { question: string; semantic_score: number; keyword_score: number;
      equivalence_score: number; accepted: boolean; reason: string }[];
  };
};

type QueryResults = {
  columns: string[];
  rows: (string | number | null)[][];
  truncated: boolean;
};

export type WorkflowSnapshot = RunMetrics & {
  server_time: number;
  receivedAt: number;
  events: WorkflowEvent[];
  sql: string | null;
  results: QueryResults | null;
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

function ResponseMetrics({ input, output, seconds }: {
  input?: number | null; output?: number | null; seconds?: number;
}) {
  return (
    <dl className="response-metrics">
      <div><dt>Input tokens</dt><dd>{formatTokens(input)}</dd></div>
      <div><dt>Output tokens</dt><dd>{formatTokens(output)}</dd></div>
      <div><dt>Elapsed</dt><dd>{seconds == null ? "—" : formatTime(seconds)}</dd></div>
    </dl>
  );
}

function readActivity(run: WorkflowSnapshot | null, now: number) {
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

function ResultsTable({ results, preview }: { results: QueryResults; preview: boolean }) {
  const rows = preview ? results.rows.slice(0, 8) : results.rows;
  return (
    <div className="flow-artifact">
      <p>{results.rows.length === 0 ? "No matching rows." : `${rows.length} of ${results.rows.length} returned rows`}{results.truncated ? " · Result limit reached" : ""}</p>
      {results.columns.length > 0 && (
        <div className="table-scroll">
          <table aria-label="SQL query results">
            <thead><tr>{results.columns.map((column, index) => <th key={index}>{column}</th>)}</tr></thead>
            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex}>{row.map((value, index) => <td key={index}>{value ?? "NULL"}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export function WorkflowDiagram({ run, starting, cacheEnabled }: {
  run: WorkflowSnapshot | null;
  starting: boolean;
  cacheEnabled: boolean | null;
}) {
  const [tick, setTick] = useState(0);
  const markerId = useId();
  const [selected, setSelected] = useState<Stage>();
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
  const inspected = selected ?? active;
  const inspectedActivity = inspected ? stages.get(inspected) : undefined;
  const recentSeconds = inspectedActivity?.event.metadata?.recent_history_seconds;
  const retrievalSeconds = inspectedActivity?.event.metadata?.long_term_retrieval_seconds;
  const inspectedOperation = inspected === "generation" ? "generate_and_evaluate"
    : inspected === "answer" ? "select_answer_evidence" : undefined;
  const modelCalls = inspectedOperation ? run?.events.filter(
    (event) => event.stage === "usage" && event.metadata?.operation === inspectedOperation,
  ) ?? [] : [];
  const route = (run?.events ?? []).reduce<Stage[]>((path, event) => {
    const stage = eventStage(event);
    if (stage && path.at(-1) !== stage) path.push(stage);
    return path;
  }, []);

  useEffect(() => {
    if (!run || finished) return;
    const timer = window.setInterval(() => setTick(performance.now()), 100);
    return () => window.clearInterval(timer);
  }, [run, finished]);

  const generated = run?.events.reduce<string | undefined>(
    (sql, event) => event.stage === "generation" ? event.metadata?.sql ?? sql : sql, undefined,
  );
  const cached = stages.get("cache")?.event.metadata?.sql;
  const schema = stages.get("schema")?.event.metadata?.schema;

  function artifact(stage: Stage, preview: boolean) {
    const text = stage === "schema" ? schema : stage === "generation" ? generated : stage === "cache" ? cached : undefined;
    if (text) return <pre className="flow-sql">{text}</pre>;
    if (stage === "execution" && run?.results) return <ResultsTable results={run.results} preview={preview} />;
    return null;
  }

  function node(stage: Stage) {
    const entry = stages.get(stage);
    const skipped = ((stage === "cache" || stage === "question_cache") && cacheEnabled === false)
      || ((stage === "schema" || stage === "generation" || stage === "evaluation") && cacheHit);
    const status = (entry?.event.status ?? (active === stage ? "running" : skipped ? "skipped" : "waiting")) as StageStatus;
    const duration = stage === "evaluation" && entry
      ? "Shared call"
      : entry?.seconds != null ? formatTime(entry.seconds) : "—";
    const [left, top] = positions[stage];
    const preview = artifact(stage, true);
    return (
      <div key={stage} className="flow-node-anchor" style={{ left, top }} data-stage={stage}>
        <button type="button" className="flow-node" data-status={status}
          aria-current={active === stage ? "step" : undefined}
          aria-pressed={inspected === stage} onClick={() => setSelected(selected === stage ? undefined : stage)}>
          <span className="flow-node-meta"><span><i />{statusLabels[status]}</span><span className="flow-time">{duration}</span></span>
          <strong>{labels[stage]}</strong>
        </button>
        {preview && (
          <div className="flow-popover">
            <strong>{stage === "schema" ? "SQLite schema snapshot" : stage === "execution" ? "Query results" : stage === "cache" ? "Cached SQL" : "Generated SQL"}</strong>
            {preview}
          </div>
        )}
      </div>
    );
  }

  return (
    <>
      <div className="flow-summary">
        <strong role="status">{active ? `${labels[active]} · ${finished ? run?.status === "failed" ? "Failed" : "Complete" : activeEvent?.status === "running" || !activeEvent ? "Running" : "In progress"}` : "Ready for a question"}</strong>
        {run && <ResponseMetrics input={run.prompt_tokens} output={run.completion_tokens} seconds={Math.max(0, now - run.created_at)} />}
      </div>
      <div className="flow-viewport" role="region" aria-label="Scrollable workflow graph" tabIndex={0}>
        <div className="flow-canvas">
          <svg className="flow-wires" viewBox="0 0 1024 526" aria-hidden="true">
            <defs>
              <marker id={markerId} markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0 0 6 3 0 6Z" fill="context-stroke" />
              </marker>
            </defs>
            {wires.map(({ from, to, path, branch }) => {
              const traversed = route.some((stage, index) => stage === from && route[index + 1] === to);
              const live = traversed && !finished && active === to && route.at(-2) === from;
              return <path key={`${from}-${to}`} d={path} data-branch={branch}
                data-traversed={traversed} data-live={live} markerEnd={`url(#${markerId})`} />;
            })}
            <text x="517" y="125">CACHE MISS</text>
            <text x="728" y="151" data-selected={cacheHit}>CACHE HIT</text>
            <text x="298" y="389">VALIDATION REJECTED</text>
          </svg>
          {(Object.keys(positions) as Stage[]).map(node)}
        </div>
      </div>
      <div className="flow-inspector">
        <strong>{inspected ? labels[inspected] : "Stage details"}</strong>
        <p>{inspectedActivity?.event.detail ?? (inspected ? "This stage has no activity for the selected question." : "Select a node to inspect its activity.")}</p>
        {inspectedActivity?.event.attempt && <p>Attempt {inspectedActivity.event.attempt}</p>}
        {inspected === "memory" && recentSeconds != null && retrievalSeconds != null && (
          <p>Recent history {formatTime(recentSeconds)} · Long-term retrieval {formatTime(retrievalSeconds)}</p>
        )}
        {(inspected === "question_cache" || inspected === "memory") && inspectedActivity?.event.metadata?.retrieval_method && (
          <p>Retrieval: {inspectedActivity.event.metadata.retrieval_method === "semantic_hybrid"
            ? "Meaning similarity + keywords (local models)"
            : "Keywords only — semantic models are unavailable or disabled"}</p>
        )}
        {inspected === "question_cache" && inspectedActivity?.event.metadata?.candidates?.map((candidate) => (
          <div key={candidate.question}>
            <p>{candidate.question}</p>
            <p>Semantic score {candidate.semantic_score.toFixed(3)} · Equivalence score {candidate.equivalence_score.toFixed(3)}</p>
            <p>{candidate.accepted ? "Accepted for cache lookup. " : "Context only. "}{candidate.reason}</p>
          </div>
        ))}
        {modelCalls.map((call, index) => (
          <div className="model-call" key={call.id}>
            <p>Model call {index + 1}</p>
            <ResponseMetrics input={call.metadata?.prompt_tokens} output={call.metadata?.completion_tokens}
              seconds={call.metadata?.elapsed_seconds} />
          </div>
        ))}
        {inspectedActivity?.lastRejection && inspectedActivity.lastRejection !== inspectedActivity.event.detail && (
          <p className="flow-rejection">Last rejection · {inspectedActivity.lastRejection}</p>
        )}
        {stillWaiting && inspected === active && <p>Still waiting at this stage.</p>}
        {inspected === "schema" && inspectedActivity?.event.status === "completed" && !schema && (
          <p>This earlier request has no recorded schema snapshot.</p>
        )}
        {inspected && artifact(inspected, false)}
      </div>
    </>
  );
}
