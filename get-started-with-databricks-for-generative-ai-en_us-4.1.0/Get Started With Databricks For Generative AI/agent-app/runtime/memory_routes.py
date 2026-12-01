"""Routes the chat UI's side panel reads: the signed-in user and their past
conversations from the Session Store. Course addition.

Every route works only on the signed-in user's own sessions (see runtime/identity.py).
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request

from agent import memory
from runtime.identity import deployed, user_from_headers


def _user(request: Request) -> str:
    user = user_from_headers(request.headers)
    if not user:
        raise HTTPException(401, "No signed-in user")
    return user


def _require_memory() -> None:
    if not memory.enabled():
        raise HTTPException(404, "Memory is not configured for this app")


def add_memory_routes(app: FastAPI) -> None:
    @app.get("/api/me")
    def me(request: Request):
        """The signed-in user, and whether memory is on."""
        return {
            "user": user_from_headers(request.headers),
            "memoryEnabled": memory.enabled(),
            "local": not deployed(),
        }

    @app.get("/api/sessions")
    async def sessions(request: Request):
        if not memory.enabled():
            return {"sessions": []}
        return {"sessions": await memory.list_sessions(_user(request))}

    @app.get("/api/sessions/{session_id}")
    async def session_messages(session_id: str, request: Request):
        _require_memory()
        messages = await memory.get_session_messages(_user(request), session_id)
        if messages is None:
            raise HTTPException(404, "Conversation not found")
        return {"sessionId": session_id, "messages": messages}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str, request: Request):
        _require_memory()
        if not await memory.delete_session(_user(request), session_id):
            raise HTTPException(404, "Conversation not found")
        return {"deleted": session_id}
