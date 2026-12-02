export type ChatContextUsage = {
  used_tokens: number;
  max_tokens: number;
  estimated: boolean;
};

export type RunMetrics = {
  status: string;
  created_at: number;
  updated_at: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  context: ChatContextUsage | null;
};

const numbers = new Intl.NumberFormat();
export function formatTokens(count: number | null | undefined) {
  return count == null ? "—" : numbers.format(count);
}

export function ContextWindow({ turns, configuredLimit }: {
  turns: RunMetrics[];
  configuredLimit: number | null;
}) {
  let latest: ChatContextUsage | null = null;
  for (const turn of turns) {
    if (turn.context) latest = turn.context;
  }
  const limit = latest?.max_tokens ?? configuredLimit;
  if (limit == null) return null;
  const remaining = latest ? Math.max(0, limit - latest.used_tokens) : turns.length ? null : limit;
  const label = latest?.estimated ? "Estimated tokens remaining" : "Tokens remaining";
  return (
    <dl className="context-window" aria-label="Conversation context window">
      <div><dt>Total token budget</dt><dd>{formatTokens(limit)}</dd></div>
      <div><dt>{label}</dt><dd>{formatTokens(remaining)}</dd></div>
    </dl>
  );
}
