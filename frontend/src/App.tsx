import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { WorkflowDiagram } from "./WorkflowDiagram";
import type { WorkflowEvent } from "./WorkflowDiagram";

type QueryResults = {
  columns: string[];
  rows: (string | number | null)[][];
  truncated: boolean;
};

type WorkflowRun = {
  run_id: string;
  status: string;
  created_at: number;
  updated_at: number;
  server_time: number;
  receivedAt: number;
  sql: string | null;
  results: QueryResults | null;
  error: string | null;
  events: WorkflowEvent[];
};

const terminalStatuses = new Set(["completed", "failed"]);

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { detail?: string };
    throw new Error(body.detail ?? `Request failed (${response.status})`);
  }
  return (await response.json()) as T;
}

function Results({ results }: { results: QueryResults }) {
  return (
    <section className="results">
      <h2>Query results</h2>
      {results.truncated && <div className="notice">Showing the first {results.rows.length} rows.</div>}
      <div className="table-scroll">
        <table>
          <thead><tr>{results.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
          <tbody>
            {results.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>{row.map((value, columnIndex) => <td key={columnIndex}>{value ?? "NULL"}</td>)}</tr>
            ))}
            {results.rows.length === 0 && (
              <tr><td colSpan={Math.max(results.columns.length, 1)}>No rows returned.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [runId, setRunId] = useState("");
  const [run, setRun] = useState<WorkflowRun | null>(null);
  const [schema, setSchema] = useState("");
  const [cacheEnabled, setCacheEnabled] = useState<boolean | null>(null);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const workflowRunning = Boolean(runId) && (!run || !terminalStatuses.has(run.status));

  useEffect(() => {
    void api<{ schema: string }>("/api/schema")
      .then((response) => setSchema(response.schema))
      .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "Schema unavailable."));
    void api<{ cache_enabled: boolean }>("/api/config")
      .then((response) => setCacheEnabled(response.cache_enabled))
      .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "Configuration unavailable."));
  }, []);

  useEffect(() => {
    if (!runId) return;
    const stream = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
    stream.onmessage = (event) => {
      try {
        const nextRun = JSON.parse(event.data) as WorkflowRun;
        setError("");
        setRun({ ...nextRun, receivedAt: performance.now() });
        if (terminalStatuses.has(nextRun.status)) stream.close();
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "Could not read workflow status.");
        stream.close();
      }
    };
    stream.onerror = () => setError("Tracker connection interrupted; reconnecting.");
    return () => stream.close();
  }, [runId]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitting(true);
    setError("");
    setRunId("");
    setRun(null);
    try {
      const response = await api<{ run_id: string }>("/api/query", {
        method: "POST",
        body: JSON.stringify({ question }),
      });
      setRunId(response.run_id);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not start workflow.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="/">COLLEGE DATA <span>ASSISTANT</span></a>
        <span className="local-badge"><i /> {cacheEnabled === null ? "Loading…" : cacheEnabled ? "Query cache on" : "Query cache off"}</span>
      </header>
      <section className="hero">
        <p className="eyebrow">ASK YOUR COLLEGE DATABASE</p>
        <h1>From a question<br />to a <em>carefully validated</em> answer.</h1>
        <p className="intro">LangGraph coordinates caching, SQL generation, safety checks, and relevance evaluation. Every query executes through a read-only database connection.</p>
      </section>
      <div className="layout">
        <section className="panel ask-panel">
          <div className="panel-heading"><div><h2>Ask a question</h2><p>Be specific about filters and calculations.</p></div></div>
          <form onSubmit={(event) => void submit(event)}>
            <label htmlFor="question">Your question</label>
            <textarea id="question" maxLength={1000} value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="What is the average salary in the Artificial Intelligence department?" required />
            <button disabled={submitting || workflowRunning || !question.trim()}>{submitting ? "Starting…" : workflowRunning ? "Query in progress…" : "Start query workflow"} <span aria-hidden="true">→</span></button>
          </form>
          {error && <div className="notice error">{error}</div>}
        </section>
        <section className="panel tracker-panel">
          <div className="panel-heading"><h2>Live workflow architecture</h2></div>
          <WorkflowDiagram run={run} starting={submitting || (Boolean(runId) && !run)} cacheEnabled={cacheEnabled} />
          {run && (
            <>
              {run.sql && <><h3>{run.results ? "Executed SQL (read-only)" : "Generated SQL"}</h3><pre>{run.sql}</pre></>}
              {run.error && <div className="notice error">{run.error}</div>}
              {run.status === "completed" && run.results && (
                <Results results={run.results} />
              )}
            </>
          )}
        </section>
      </div>
      <details className="panel schema-panel"><summary>Explore database schema</summary><pre>{schema || "Loading schema…"}</pre></details>
      <footer>FastAPI · React + TypeScript · LangGraph · OpenAI · SQLite</footer>
    </main>
  );
}
