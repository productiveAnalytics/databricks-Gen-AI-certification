"""Agent memory in the Agent Bricks managed stores: session history and user facts.

Course addition (not in the Agent Bricks template). Both stores are declared in
agent.toml and shared by every learner; each entry is scoped to the signed-in user
(the store's "actor").

- Short-term memory: a **Session Store** session per conversation, holding its
  transcript. The template's ``session_store(session_id, actor)`` reads and writes
  it (agent.py); this module creates each session under the signed-in user, checks
  that later turns come from the same user, and lists a user's sessions for the
  side panel.
- Long-term memory: a **Memory Store**, which the template's ``memory_tools(actor)``
  (remember, recall, forget, list_memories) read and write. This module also adds
  the user's saved facts to the agent's instructions on every turn, so the agent
  knows them without having to call ``recall`` first.

Memory is on when ``AGENT_SESSION_STORE`` (the session store name) and
``AGENT_MEMORY_STORE`` (the memory store ID) are set. Workspace-Setup sets them at
deploy time, as ``agentbricks deploy`` would. Without them the agent falls back to
the template's in-process session and has no long-term memory.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

from databricks.sdk.errors import NotFound
from databricks_agentbricks.errors import AgentCliError
from databricks_agentkit import AgentKitClient, workspace_client
from databricks_agentkit.runtime.tool_manifest import resolve_memory_store, resolve_session_store

logger = logging.getLogger(__name__)

# How many memory files about the user go into the agent's instructions
_MEMORIES_IN_PROMPT = 50
# Session titles are the first user message, cut to this length
_TITLE_LENGTH = 80


class SessionOwnershipError(PermissionError):
    """The session id belongs to a different user."""


def enabled() -> bool:
    return bool(resolve_session_store() and resolve_memory_store())


def _client() -> AgentKitClient:
    return AgentKitClient(workspace_client())


def _session_store():
    return _client().session_stores.get(resolve_session_store())


def _not_found(error: Exception) -> bool:
    # The typed store client wraps the SDK's NotFound in AgentCliError
    return isinstance(error, NotFound) or (
        isinstance(error, AgentCliError) and getattr(error, "error_code", None) == "NOT_FOUND"
    )


def _get_session(store, session_id: str):
    """The session, or None if it doesn't exist."""
    try:
        return store.get(session_id)
    except Exception as error:
        if _not_found(error):
            return None
        raise


async def _run(fn):
    return await asyncio.get_running_loop().run_in_executor(None, fn)


# ----- sessions (short-term memory) -----------------------------------------


async def claim_session(session_id: str, user_id: str, first_message: str | None) -> None:
    """Create the session for this user, or check that it is already theirs.

    The template's session store creates a session lazily without an owner check, so
    the adapter calls this first: a user can't continue someone else's conversation.
    """

    def claim() -> None:
        store = _session_store()
        session = _get_session(store, session_id)
        if session is None:
            title = (first_message or "").strip().replace("\n", " ")[:_TITLE_LENGTH]
            store.add(
                actor_id=user_id,
                session_id=session_id,
                metadata={"client": "agent-product-assistant-ui", "title": title or "Untitled conversation"},
            )
            return
        if session.actor_id != user_id:
            raise SessionOwnershipError("This conversation belongs to a different user.")

    await _run(claim)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


async def list_sessions(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    def fetch() -> list[dict[str, Any]]:
        rows = []
        for session in _session_store().list(
            filter=f'actor_id = "{_escape(user_id)}"',
            order_by="last_activity_time desc",
            page_size=limit,
        ):
            rows.append(
                {
                    "sessionId": session.session_id,
                    "title": session.metadata.get("title") or "Untitled conversation",
                    "createdAt": _iso(session.create_time),
                    "updatedAt": _iso(session.last_activity_time or session.update_time),
                }
            )
            if len(rows) >= limit:
                break
        return rows

    return await _run(fetch)


async def get_session_messages(user_id: str, session_id: str) -> list[dict[str, Any]] | None:
    """The session's transcript as chat messages, or None if it isn't this user's."""

    def fetch() -> list[dict[str, Any]] | None:
        session = _get_session(_session_store(), session_id)
        if session is None or session.actor_id != user_id:
            return None
        items = [item.data for item in session.list_items(order_by="create_time asc")]
        return transcript_messages([i for i in items if isinstance(i, dict)])

    return await _run(fetch)


async def delete_session(user_id: str, session_id: str) -> bool:
    def delete() -> bool:
        session = _get_session(_session_store(), session_id)
        if session is None or session.actor_id != user_id:
            return False
        session.delete(force=True)
        return True

    return await _run(delete)


def transcript_messages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn stored Responses items into the UI's messages: user / assistant text
    turns, with the tools the agent called attached to the assistant turn."""
    messages: list[dict[str, Any]] = []
    pending_tools: list[str] = []
    for item in items:
        role = item.get("role")
        kind = item.get("type")
        if role == "user":
            messages.append({"role": "user", "content": _text(item.get("content"))})
            pending_tools = []
        elif kind == "function_call":
            pending_tools.append(str(item.get("name", "")).split("__")[-1])
        elif role == "assistant" and (kind in (None, "message")):
            text = _text(item.get("content"))
            if text:
                messages.append({"role": "assistant", "content": text, "tools": pending_tools})
                pending_tools = []
    return messages


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") in ("input_text", "output_text", "text")
        )
    return ""


# ----- user facts (long-term memory) ----------------------------------------


async def instructions_for(user_id: str) -> str:
    """The memory section added to the agent's instructions for this user."""

    def fetch() -> list[Any]:
        store = _client().memory_stores._handle(resolve_memory_store())
        memories = []
        for memory in store.list(actor_id=user_id, page_size=_MEMORIES_IN_PROMPT):
            memories.append(memory)
            if len(memories) >= _MEMORIES_IN_PROMPT:
                break
        return memories

    try:
        memories = await _run(fetch)
    except Exception:
        # Memory is a help, not a requirement: answer without it rather than fail the turn
        logger.warning("Could not read long-term memory for the user", exc_info=True)
        memories = []

    lines = [
        "",
        "## Memory",
        "You have a long-term memory of this shopper that carries across conversations.",
        "- When the shopper shares a lasting fact about themselves (their preferences, "
        "budget, room or setup, products they own), save it with the `remember` tool: one short fact per "
        "call, under a short topic such as `preferences` or `budget`. Don't save one-off questions "
        "or anything already listed below.",
        "- If a saved fact is wrong or the shopper asks you to forget it, call `forget` with the "
        "fact and its topic, as listed below.",
        "- Use these facts to avoid asking for information the shopper already gave you.",
        "",
    ]
    facts = [
        (memory.path, line.strip())
        for memory in sorted(memories, key=lambda m: m.path)
        for line in (memory.content or "").splitlines()
        if line.strip()
    ]
    if facts:
        lines.append("What you remember about this shopper (topic: fact):")
        lines += [f"- {path.strip('/').removesuffix('.md')}: {fact}" for path, fact in facts]
    else:
        lines.append("You don't remember anything about this shopper yet.")
    return "\n".join(lines)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None
