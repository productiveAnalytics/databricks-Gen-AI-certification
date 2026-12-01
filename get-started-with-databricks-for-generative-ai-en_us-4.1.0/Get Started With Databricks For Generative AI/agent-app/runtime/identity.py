"""Who is signed in, for user-scoped memory. Course addition.

On Databricks Apps, the Apps proxy authenticates every request and adds the
signed-in user's email in the ``X-Forwarded-Email`` header; clients can't set
it themselves. Running locally there is no proxy, so the user is whoever the
local Databricks profile signs in as.

``UserIdMiddleware`` copies that identity into the body of each
``POST /api/invocations`` request as ``input.user_id``, replacing any value the
client sent, so the agent always works with the real user's memory.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from typing import Mapping

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from runtime.adapter import USER_ID_FIELD

logger = logging.getLogger(__name__)

_INVOCATIONS_PATH = "/api/invocations"


def deployed() -> bool:
    return bool(os.getenv("DATABRICKS_APP_NAME"))


@lru_cache(maxsize=1)
def _local_user() -> str | None:
    try:
        from databricks.sdk import WorkspaceClient

        return WorkspaceClient().current_user.me().user_name
    except Exception:
        logger.warning("Could not look up the local Databricks user", exc_info=True)
        return None


def user_from_headers(headers: Mapping[str, str]) -> str | None:
    """The signed-in user's email (deployed) or the local profile's user."""
    if not deployed():
        return _local_user()
    email = (headers.get("x-forwarded-email") or "").strip()
    return email or (headers.get("x-forwarded-user") or "").strip() or None


class UserIdMiddleware:
    """Stamp the trusted user id into invocation request bodies."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and scope["path"].rstrip("/") == _INVOCATIONS_PATH
        ):
            await self.app(scope, receive, send)
            return

        body = b""
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            body += message.get("body", b"")
            if not message.get("more_body"):
                break

        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        body = _stamp(body, user_from_headers(headers))
        scope = dict(scope)
        scope["headers"] = [
            (k, v) for k, v in scope["headers"] if k.lower() != b"content-length"
        ] + [(b"content-length", str(len(body)).encode())]

        sent = False

        async def replay() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def _stamp(body: bytes, user_id: str | None) -> bytes:
    try:
        data = json.loads(body or b"{}")
    except json.JSONDecodeError:
        return body  # let the server return its own validation error
    if not isinstance(data, dict):
        return body
    payload = data.get("input")
    if isinstance(payload, list):
        payload = {"messages": payload}
    if not isinstance(payload, dict):
        return body
    payload.pop(USER_ID_FIELD, None)
    if user_id:
        payload[USER_ID_FIELD] = user_id
    data["input"] = payload
    return json.dumps(data).encode()
