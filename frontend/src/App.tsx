import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { WorkflowDiagram } from "./WorkflowDiagram";
import type { WorkflowEvent } from "./WorkflowDiagram";

type QueryResults = {
  columns: string[];
  rows: (string | number | null)[][];
  truncated: boolean;
};

type Answer = {
  run_id: string;
  status: string;
  sql: string | null;
  results: QueryResults | null;
  error: string | null;
};

type Turn = Answer & { question: string };
type Session = { session_id: string; title: string; updated_at: number };
type Conversation = Session & { turns: Turn[] };
type WorkflowRun = Answer & {
  created_at: number;
  updated_at: number;
  server_time: number;
  receivedAt: number;
  events: WorkflowEvent[];
};

const terminalStatuses = new Set(["completed", "failed"]);

function getWorkspaceId() {
  const key = "college-data.workspace";
  const saved = localStorage.getItem(key);
  if (saved && /^[0-9a-f]{32}$/.test(saved)) return saved;
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
  localStorage.setItem(key, id);
  return id;
}

async function api<T>(workspaceId: string, url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", "X-Workspace-Id": workspaceId, ...init?.headers },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return (await response.json()) as T;
}

function Results({ results }: { results: QueryResults }) {
  if (results.rows.length === 0) return <p>No rows matched your question.</p>;
  if (results.rows.length === 1 && results.columns.length === 1 && !results.truncated) {
    return <p>{results.columns[0].replaceAll("_", " ")}: <strong>{results.rows[0][0] ?? "NULL"}</strong></p>;
  }
  return (
    <section className="results" aria-label="Query results">
      <p>{results.truncated ? "Showing the first " : "Returned "}{results.rows.length} rows.</p>
      <div className="table-scroll">
        <table>
          <thead><tr>{results.columns.map((column, index) => <th key={index}>{column}</th>)}</tr></thead>
          <tbody>
            {results.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>{row.map((value, index) => <td key={index}>{value ?? "NULL"}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function ViewIcon({ graph }: { graph: boolean }) {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      {graph
        ? <path d="M9 12h3m0 0V5h4m-4 7v7h4M3 9h6v6H3zM16 2h5v6h-5zM16 16h5v6h-5z" />
        : <path d="M4 4h16v12H9l-5 4V4Zm4 5h8m-8 3h5" />}
    </svg>
  );
}

export default function App() {
  const [workspaceId] = useState(getWorkspaceId);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [question, setQuestion] = useState("");
  const [view, setView] = useState<"chat" | "graph">("chat");
  const [runId, setRunId] = useState("");
  const [run, setRun] = useState<WorkflowRun | null>(null);
  const [cacheEnabled, setCacheEnabled] = useState<boolean | null>(null);
  const [error, setError] = useState("");
  const [streamError, setStreamError] = useState("");
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const threadEnd = useRef<HTMLDivElement>(null);
  const turns = conversation?.turns ?? [];
  const latestTurn = turns.at(-1);
  const pendingId = turns.find((turn) => !terminalStatuses.has(turn.status))?.run_id;
  const workflowRunning = Boolean(pendingId);

  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    async function load() {
      try {
        const saved = await api<Session[]>(workspaceId, "/api/sessions", options);
        setSessions(saved);
        if (saved[0]) {
          const chat = await api<Conversation>(workspaceId, `/api/sessions/${saved[0].session_id}`, options);
          setConversation(chat);
          setRunId(chat.turns.at(-1)?.run_id ?? "");
        }
      } catch (reason) {
        if (!controller.signal.aborted) setError(String(reason));
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    void load();
    void api<{ cache_enabled: boolean }>(workspaceId, "/api/config", options)
      .then((config) => setCacheEnabled(config.cache_enabled))
      .catch(() => {});
    return () => controller.abort();
  }, [workspaceId]);

  useEffect(() => {
    setStreamError("");
    const ids = new Set([runId, pendingId].filter(Boolean));
    const streams = [...ids].map((id) => {
      const stream = new EventSource(`/api/runs/${id}/events`);
      stream.onerror = () => setStreamError("Workflow connection interrupted. Reconnecting…");
      stream.onmessage = (event) => {
        const snapshot = JSON.parse(event.data) as WorkflowRun;
        setStreamError("");
        if (snapshot.run_id === runId) setRun({ ...snapshot, receivedAt: performance.now() });
        if (!terminalStatuses.has(snapshot.status)) return;
        stream.close();
        const { status, sql, results, error: runError } = snapshot;
        setConversation((chat) => chat && ({
          ...chat,
          turns: chat.turns.map((turn) => turn.run_id === snapshot.run_id
            ? { ...turn, status, sql, results, error: runError }
            : turn),
        }));
      };
      return stream;
    });
    return () => streams.forEach((stream) => stream.close());
  }, [runId, pendingId]);

  useEffect(() => {
    if (view === "chat" && latestTurn) threadEnd.current?.scrollIntoView({ block: "nearest" });
  }, [view, latestTurn?.run_id, latestTurn?.status]);

  function clearView() {
    setQuestion("");
    setError("");
    setRun(null);
    setRunId("");
    setView("chat");
  }

  async function openConversation(id: string) {
    setLoading(true);
    clearView();
    try {
      const chat = await api<Conversation>(workspaceId, `/api/sessions/${id}`);
      setConversation(chat);
      setRunId(chat.turns.at(-1)?.run_id ?? "");
    } catch (reason) {
      setError(String(reason));
    } finally {
      setLoading(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = question.trim();
    if (!text || submitting || loading || workflowRunning) return;
    setSubmitting(true);
    setError("");
    try {
      let chat = conversation;
      if (!chat) {
        const session = await api<Session>(workspaceId, "/api/sessions", { method: "POST" });
        chat = { ...session, turns: [] };
        setConversation(chat);
        setSessions((current) => [session, ...current]);
      }
      const response = await api<{ run_id: string }>(workspaceId, "/api/query", {
        method: "POST",
        body: JSON.stringify({ question: text, session_id: chat.session_id }),
      });
      const turn = { question: text, run_id: response.run_id, status: "queued", sql: null, results: null, error: null };
      setConversation({ ...chat, turns: [...chat.turns, turn] });
      setQuestion("");
      setRun(null);
      setRunId(turn.run_id);
      void api<Session[]>(workspaceId, "/api/sessions").then(setSessions).catch(() => {});
    } catch (reason) {
      setError(String(reason));
    } finally {
      setSubmitting(false);
    }
  }

  const visibleRun = run?.run_id === runId ? run : null;
  const title = sessions.find((session) => session.session_id === conversation?.session_id)?.title;

  return (
    <main className="chat-shell">
      <aside className="chat-sidebar" aria-label="Conversations">
        <span className="brand">COLLEGE DATA <span>ASSISTANT</span></span>
        <button className="new-chat" disabled={loading || submitting} onClick={() => {
          clearView();
          setConversation(null);
        }}>＋ New chat</button>
        <h2>Conversations</h2>
        <ul className="chat-sessions">
          {sessions.map((session) => (
            <li key={session.session_id}>
              <button aria-current={session.session_id === conversation?.session_id ? "true" : undefined}
                disabled={loading || submitting} onClick={() => void openConversation(session.session_id)}>
                {session.title}
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <div className="chat-main">
        <header className="chat-header">
          <h1>{title ?? "New conversation"}</h1>
          <nav className="view-switch" aria-label="Conversation view">
            <button aria-pressed={view === "chat"} onClick={() => setView("chat")}><ViewIcon graph={false} />Chat</button>
            <button aria-pressed={view === "graph"} onClick={() => setView("graph")}><ViewIcon graph />Graph View</button>
          </nav>
        </header>
        {error && <div className="notice error" role="alert">{error}</div>}
        {streamError && <div className="notice" role="status">{streamError}</div>}
        {view === "chat" ? (
          <>
            <section className="chat-thread" aria-label="Messages" aria-busy={loading}>
              {!turns.length && <p className="chat-empty">{loading ? "Loading conversations…" : "Ask a question about the college database."}</p>}
              {turns.map((turn) => (
                <article className="chat-turn" key={turn.run_id}>
                  <p className="user-message">{turn.question}</p>
                  <div className="assistant-message">
                    <strong>Data assistant</strong>
                    {turn.results && <Results results={turn.results} />}
                    {turn.error && <p className="notice error">{turn.error}</p>}
                    {!terminalStatuses.has(turn.status) && <p role="status">Working on your question…</p>}
                    {turn.sql && <details><summary>View SQL</summary><pre>{turn.sql}</pre></details>}
                    <button className="trace-link" onClick={() => {
                      setRunId(turn.run_id);
                      setView("graph");
                    }}>View workflow <span aria-hidden="true">→</span></button>
                  </div>
                </article>
              ))}
              <div ref={threadEnd} />
            </section>
            <form className="chat-composer" onSubmit={(event) => void submit(event)}>
              <label htmlFor="question">Ask the database</label>
              <textarea id="question" maxLength={1000} value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="How many employees are in each department?" required />
              <button disabled={loading || submitting || workflowRunning || !question.trim()}>
                {submitting ? "Sending…" : "Send message"}
              </button>
            </form>
          </>
        ) : (
          <section className="panel chat-graph">
            {turns.length > 0 && (
              <label className="graph-picker">Question
                <select value={runId} onChange={(event) => setRunId(event.target.value)}>
                  {turns.map((turn) => <option key={turn.run_id} value={turn.run_id}>{turn.question}</option>)}
                </select>
              </label>
            )}
            <WorkflowDiagram key={runId} run={visibleRun} starting={Boolean(runId) && !visibleRun} cacheEnabled={cacheEnabled} />
          </section>
        )}
      </div>
    </main>
  );
}
