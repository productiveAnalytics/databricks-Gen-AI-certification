import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Alert,
  AlertDescription,
  Badge,
  Button,
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
  Separator,
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
  Spinner,
  useSidebar,
  Textarea,
} from '@databricks/appkit-ui/react';
import { ExternalLink, ShoppingBag, Moon, Send, Sun, Wrench } from 'lucide-react';
import {
  deleteSession,
  fetchAppInfo,
  fetchMe,
  fetchSessionMessages,
  fetchSessions,
  invokeAgent,
  modelDisplayName,
  type AppInfo,
  type ChatMessage,
  type Me,
  type SessionSummary,
} from './api';
import { HistoryPanel } from './HistoryPanel';
import { Markdown } from './Markdown';
import { useTheme } from './theme';

const EXAMPLES = [
  'I need a quiet coffee maker for a small kitchen. What do you recommend?',
  'Which portable speakers are in stock, and how much do they cost?',
  'Compare two ergonomic keyboards by rating and delivery time.',
];

export default function App() {
  const [appInfo, setAppInfo] = useState<AppInfo | null>(null);
  const [me, setMe] = useState<Me | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const { theme, toggleTheme } = useTheme();

  const [sessionId, setSessionId] = useState<string>(() => crypto.randomUUID());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loadingSession, setLoadingSession] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [input, setInput] = useState('');
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await fetchSessions());
      setSessionsError(null);
    } catch (e) {
      setSessionsError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    fetchAppInfo().then(setAppInfo).catch(() => undefined);
    fetchMe()
      .then(setMe)
      .catch(() => setMe({ user: null, memoryEnabled: false, local: false }));
    void refreshSessions();
  }, [refreshSessions]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, thinking]);

  const newChat = () => {
    setSessionId(crypto.randomUUID());
    setMessages([]);
    setError(null);
  };

  const openSession = async (id: string) => {
    if (thinking) return;
    setSessionId(id);
    setMessages([]);
    setError(null);
    setLoadingSession(true);
    try {
      setMessages(await fetchSessionMessages(id));
    } catch (e) {
      setError(`Couldn't load that conversation. ${(e as Error).message}`);
    } finally {
      setLoadingSession(false);
    }
  };

  const removeSession = async (id: string) => {
    if (!window.confirm('Delete this conversation? This removes it from the session store.')) return;
    try {
      await deleteSession(id);
      if (id === sessionId) newChat();
    } catch (e) {
      setError(`Couldn't delete the conversation. ${(e as Error).message}`);
    }
    void refreshSessions();
  };

  const ask = async (text: string) => {
    const question = text.trim();
    if (!question || thinking) return;
    setInput('');
    setError(null);
    setMessages((m) => [...m, { role: 'user', content: question }]);
    setThinking(true);
    try {
      const answer = await invokeAgent(sessionId, question);
      setMessages((m) => [...m, answer]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        { role: 'assistant', content: `Request failed. ${(e as Error).message}`, error: true },
      ]);
    } finally {
      setThinking(false);
      // The session list has a new or updated entry
      void refreshSessions();
    }
  };

  const activeTitle = sessions?.find((s) => s.sessionId === sessionId)?.title;

  return (
    <SidebarProvider>
      <HistoryPanel
        me={me}
        sessions={sessions}
        sessionsError={sessionsError}
        activeSessionId={sessionId}
        onNewChat={newChat}
        onOpenSession={openSession}
        onDeleteSession={removeSession}
        onRefresh={refreshSessions}
      />

      <SidebarInset className="flex h-svh flex-col">
        <header className="bg-primary px-4 py-3 text-primary-foreground">
          <div className="flex items-center gap-3">
            <ReopenPanelButton />
            <div className="min-w-0 flex-1">
              <h1 className="text-lg font-semibold leading-tight">Product Assistant</h1>
            </div>
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleTheme}
              className="text-primary-foreground hover:bg-white/10 hover:text-primary-foreground"
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {theme === 'dark' ? <Sun className="size-5" /> : <Moon className="size-5" />}
            </Button>
          </div>
        </header>

        {appInfo && (appInfo.modelService || appInfo.endpoint || appInfo.experimentUrl) && (
          <div className="flex flex-wrap items-center gap-2 border-b bg-background px-4 py-2">
            {appInfo.modelService && (
              <Badge variant="outline" className="font-normal">
                <span className="text-muted-foreground">model service:</span> {appInfo.modelService}
              </Badge>
            )}
            {appInfo.endpoint && (
              <Badge variant="outline" className="font-normal" title={appInfo.endpoint}>
                <span className="text-muted-foreground">model:</span> {modelDisplayName(appInfo.endpoint)}
              </Badge>
            )}
            {appInfo.experimentUrl && (
              <Button asChild size="sm" className="h-7">
                <a href={appInfo.experimentUrl} target="_blank" rel="noopener noreferrer">
                  MLflow Trace <ExternalLink className="size-3.5" />
                </a>
              </Button>
            )}
          </div>
        )}

        <div ref={scrollRef} className="flex-1 overflow-y-auto bg-muted/40">
          <div className="mx-auto flex w-full max-w-3xl flex-col gap-4 p-6">
            {activeTitle && messages.length > 0 && (
              <div className="flex items-center gap-3 text-xs text-muted-foreground">
                <Separator className="flex-1" />
                <span className="max-w-[60%] truncate">{activeTitle}</span>
                <Separator className="flex-1" />
              </div>
            )}

            {loadingSession && (
              <div className="flex items-center justify-center gap-2 py-10 text-sm text-muted-foreground">
                <Spinner /> Loading conversation…
              </div>
            )}

            {!loadingSession && messages.length === 0 && (
              <Empty className="py-12">
                <EmptyHeader>
                  <EmptyMedia variant="icon">
                    <ShoppingBag />
                  </EmptyMedia>
                  <EmptyTitle>How can I help?</EmptyTitle>
                  <EmptyDescription>
                    Ask about a product, its price, or availability. I remember what you tell me across
                    conversations, and your past conversations are in the side panel.
                  </EmptyDescription>
                </EmptyHeader>
                <div className="flex flex-wrap justify-center gap-2">
                  {EXAMPLES.map((e) => (
                    <Button
                      key={e}
                      variant="outline"
                      size="sm"
                      className="h-auto whitespace-normal rounded-full py-1.5 text-left"
                      onClick={() => ask(e)}
                    >
                      {e}
                    </Button>
                  ))}
                </div>
              </Empty>
            )}

            {messages.map((m, i) =>
              m.role === 'user' ? (
                <div key={i} className="flex justify-end">
                  <div className="max-w-[75%] whitespace-pre-wrap rounded-xl bg-primary px-4 py-3 text-primary-foreground shadow-sm">
                    {m.content}
                  </div>
                </div>
              ) : (
                <div key={i} className="flex justify-start">
                  <div
                    className={`max-w-[75%] rounded-xl border px-4 py-3 shadow-sm ${
                      m.error ? 'border-destructive/40 bg-destructive/5 text-destructive' : 'bg-card'
                    }`}
                  >
                    {m.tools && m.tools.length > 0 && (
                      <div className="mb-2 flex flex-wrap gap-1.5">
                        {m.tools.map((t, j) => (
                          <Badge key={j} variant="secondary" className="gap-1 font-mono text-xs font-normal">
                            <Wrench className="size-3" /> {t}
                          </Badge>
                        ))}
                      </div>
                    )}
                    {m.error ? m.content : <Markdown text={m.content} />}
                  </div>
                </div>
              ),
            )}

            {thinking && (
              <div className="flex justify-start">
                <div className="flex items-center gap-2 rounded-xl border bg-card px-4 py-3 text-sm text-muted-foreground shadow-sm">
                  <Spinner /> Thinking…
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="border-t bg-background">
          <form
            className="mx-auto flex w-full max-w-3xl flex-col gap-2 px-6 pb-4 pt-3"
            onSubmit={(e) => {
              e.preventDefault();
              void ask(input);
            }}
          >
            {error && (
              <Alert variant="destructive">
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}
            <div className="flex gap-2">
              <Textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void ask(input);
                  }
                }}
                rows={2}
                placeholder="Ask about a product, its price, or availability..."
                className="min-h-0 flex-1 resize-none bg-background"
                aria-label="Message"
              />
              <Button type="submit" disabled={thinking || !input.trim()} className="h-auto px-5">
                <Send className="size-4" /> Send
              </Button>
            </div>
            <p className="text-xs text-muted-foreground">
              Answers are AI-generated. Check important details. The agent's tools run as{' '}
              {me?.local ? 'your local Databricks profile' : "the app's service principal"}.
            </p>
          </form>
        </div>
      </SidebarInset>
    </SidebarProvider>
  );
}

/** Opens the side panel from the header, shown only while the panel is closed
 * (the panel's own button, above "New conversation", closes it). */
function ReopenPanelButton() {
  const { state, isMobile, openMobile } = useSidebar();
  const closed = isMobile ? !openMobile : state === 'collapsed';
  if (!closed) return null;
  return (
    <SidebarTrigger
      title="Show conversations"
      className="text-primary-foreground hover:bg-white/10 hover:text-primary-foreground"
    />
  );
}
