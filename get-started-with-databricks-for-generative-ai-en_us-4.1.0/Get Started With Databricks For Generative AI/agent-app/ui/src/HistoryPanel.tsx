import {
  Alert,
  AlertDescription,
  Avatar,
  AvatarFallback,
  Button,
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupAction,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarMenuSkeleton,
  SidebarRail,
  SidebarTrigger,
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@databricks/appkit-ui/react';
import { Database, MessageSquare, Plus, RefreshCw, Trash2 } from 'lucide-react';
import { relativeTime, type Me, type SessionSummary } from './api';

interface Props {
  me: Me | null;
  sessions: SessionSummary[] | null;
  sessionsError: string | null;
  activeSessionId: string;
  onNewChat: () => void;
  onOpenSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
  onRefresh: () => void;
}

function initials(user: string | null | undefined): string {
  const name = (user ?? '?').split('@')[0];
  const parts = name.split(/[._-]+/).filter(Boolean);
  return ((parts[0]?.[0] ?? '?') + (parts[1]?.[0] ?? '')).toUpperCase();
}

/** Left side panel: the user's past conversations (short-term memory), from the Session Store.
 * The facts the agent saves about the user (user memory) aren't shown here; the
 * agent reads them on every turn. */
export function HistoryPanel(props: Props) {
  const { me, sessions, activeSessionId } = props;
  const memoryOff = me !== null && !me.memoryEnabled;

  return (
    <Sidebar collapsible="offcanvas">
      <SidebarHeader>
        <SidebarTrigger title="Hide conversations" className="self-start" />
        <Button className="w-full justify-start gap-2" onClick={props.onNewChat}>
          <Plus className="size-4" /> New conversation
        </Button>
      </SidebarHeader>

      <SidebarContent>
        {memoryOff && (
          <div className="px-3 pt-2">
            <Alert>
              <AlertDescription>
                Memory is off: this app has no session or memory store (AGENT_SESSION_STORE and
                AGENT_MEMORY_STORE aren't set), so conversations last only until the app restarts.
              </AlertDescription>
            </Alert>
          </div>
        )}

        <SidebarGroup>
          <SidebarGroupLabel>Your conversations</SidebarGroupLabel>
          <SidebarGroupAction title="Refresh" onClick={props.onRefresh}>
            <RefreshCw /> <span className="sr-only">Refresh</span>
          </SidebarGroupAction>
          <SidebarGroupContent>
            <SidebarMenu>
              {sessions === null && !props.sessionsError &&
                Array.from({ length: 4 }, (_, i) => (
                  <SidebarMenuItem key={i}>
                    <SidebarMenuSkeleton />
                  </SidebarMenuItem>
                ))}
              {props.sessionsError && (
                <p className="px-2 py-1 text-xs text-destructive">
                  Couldn't load conversations. {props.sessionsError}
                </p>
              )}
              {sessions?.length === 0 && (
                <p className="px-2 py-1 text-xs text-muted-foreground">
                  No saved conversations yet. They appear here after your first message.
                </p>
              )}
              {sessions?.map((s) => (
                <SidebarMenuItem key={s.sessionId}>
                  <SidebarMenuButton
                    isActive={s.sessionId === activeSessionId}
                    onClick={() => props.onOpenSession(s.sessionId)}
                    className="h-auto py-2"
                    title={s.title}
                  >
                    <MessageSquare className="mt-0.5 self-start" />
                    <div className="flex min-w-0 flex-col">
                      <span className="truncate">{s.title}</span>
                      <span className="text-xs text-muted-foreground">
                        {relativeTime(s.updatedAt)}
                      </span>
                    </div>
                  </SidebarMenuButton>
                  <SidebarMenuAction
                    showOnHover
                    title="Delete conversation"
                    onClick={() => props.onDeleteSession(s.sessionId)}
                  >
                    <Trash2 /> <span className="sr-only">Delete conversation</span>
                  </SidebarMenuAction>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>

      </SidebarContent>

      <SidebarFooter>
        <div className="flex items-center gap-2 px-1">
          <Avatar className="size-8">
            <AvatarFallback className="text-xs">{initials(me?.user)}</AvatarFallback>
          </Avatar>
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium" title={me?.user ?? ''}>
              {me?.user ?? 'Signing in…'}
            </p>
            <Tooltip>
              <TooltipTrigger asChild>
                <p className="flex items-center gap-1 text-xs text-muted-foreground">
                  <Database className="size-3" />
                  {me?.memoryEnabled ? 'Agent Bricks memory' : 'In-memory only'}
                  {me?.local ? ' · local' : ''}
                </p>
              </TooltipTrigger>
              <TooltipContent side="top" className="max-w-64">
                Your conversations are kept in an Agent Bricks session store, and what the agent
                remembers about you in a memory store. Both are scoped to your login, so only you
                see yours.
              </TooltipContent>
            </Tooltip>
          </div>
        </div>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  );
}
