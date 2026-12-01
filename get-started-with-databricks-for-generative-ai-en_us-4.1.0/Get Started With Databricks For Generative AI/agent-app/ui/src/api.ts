// Client for the agent app's routes (runtime/main.py, runtime/memory_routes.py).

export interface AppInfo {
  modelService: string | null;
  endpoint: string | null;
  experimentUrl: string | null;
}

export interface Me {
  user: string | null;
  memoryEnabled: boolean;
  local: boolean;
}

export interface SessionSummary {
  sessionId: string;
  title: string;
  createdAt: string | null;
  updatedAt: string | null;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  tools?: string[];
  error?: boolean;
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 300)}`);
  }
  return (await res.json()) as T;
}

export const fetchAppInfo = () => getJson<AppInfo>('/api/app-info');
export const fetchMe = () => getJson<Me>('/api/me');

export const fetchSessions = async () =>
  (await getJson<{ sessions: SessionSummary[] }>('/api/sessions')).sessions;

export const fetchSessionMessages = async (sessionId: string) =>
  (await getJson<{ messages: ChatMessage[] }>(`/api/sessions/${encodeURIComponent(sessionId)}`))
    .messages;

export const deleteSession = (sessionId: string) =>
  getJson(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });

interface OutputItem {
  role?: string;
  content?: unknown;
  tool_calls?: { name: string }[];
}

interface InvocationResult {
  output?: { output?: OutputItem[] };
}

/** One Agent Bricks invocation: a new id per request, the same session_id for the
 * whole conversation. The server keeps the history, so we send only the new message.
 * The signed-in user is added by the server, not here. */
export async function invokeAgent(sessionId: string, text: string): Promise<ChatMessage> {
  const data = await getJson<InvocationResult>('/api/invocations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      id: crypto.randomUUID(),
      session_id: sessionId,
      input: { messages: [{ role: 'user', content: text }] },
    }),
  });
  // DurableAgentServer wraps the adapter's result: {id, status, output: {output: [...], status}}
  const items = data.output?.output ?? [];
  const tools = items.flatMap((i) => i.tool_calls ?? []).map((t) => t.name.split('__').pop() ?? t.name);
  const answer = items
    .filter((i) => i.role === 'assistant' && typeof i.content === 'string' && i.content)
    .map((i) => i.content as string)
    .join('\n\n');
  return { role: 'assistant', content: answer || '(no answer)', tools };
}

/** "databricks-claude-sonnet-4-5" -> "Claude Sonnet 4.5" */
export function modelDisplayName(endpoint: string): string {
  const words: string[] = [];
  for (const part of endpoint.replace(/^databricks-/, '').split('-')) {
    const last = words[words.length - 1] ?? '';
    if (/^\d+$/.test(part) && /^\d+(\.\d+)*$/.test(last)) words[words.length - 1] = `${last}.${part}`;
    else if (/^(gpt|gte|bge|oss)$/i.test(part)) words.push(part.toUpperCase());
    else words.push(part.charAt(0).toUpperCase() + part.slice(1));
  }
  return words.join(' ');
}

export function relativeTime(iso: string | null): string {
  if (!iso) return '';
  const seconds = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return 'just now';
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(hours / 24);
  if (days < 7) return `${days} d ago`;
  return new Date(iso).toLocaleDateString();
}
