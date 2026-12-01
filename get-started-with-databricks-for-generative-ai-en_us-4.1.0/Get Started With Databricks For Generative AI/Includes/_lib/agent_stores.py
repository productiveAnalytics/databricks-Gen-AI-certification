# Includes/_lib/agent_stores.py
"""The Agent Bricks managed stores that hold the agent app's memory.

Used by Workspace-Setup. The agent app's agent.toml declares a Memory Store
(long-term memory: facts about each user) and a Session Store (short-term memory:
each conversation's transcript). `agentbricks deploy` would create them, grant the
app's service principal WRITE, and pass them to the app as AGENT_MEMORY_STORE (the
store ID) and AGENT_SESSION_STORE (the store name). The course doesn't run the Beta
CLI live, so this module makes the same REST calls with the workspace client. Both
stores are backed by Lakebase; the store API runs the underlying Lakebase grants,
so access is always granted here through the store API, not with Postgres roles.

Store IDs must be unique beyond a single workspace, so a fixed name collides with
the same course's stores in other workspaces ("already exists", but not found
here). store_ids() adds the workspace ID to each base name, so every workspace
gets its own stores and reruns find them by ID.

Creating a store doesn't give the creator access to it, and only a store's owner
or a workspace admin can grant access. So setup grants the identity that runs it
(for example the service principal a Lakeflow job runs as) WRITE on both stores
as soon as it creates or finds them. That lets the same identity find and reuse
the stores on every later run.
"""

import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, Optional, Tuple

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError

_BASE = "/api/2.0/agents"
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


@dataclass
class AgentStores:
    memory_store_id: str       # bare ID, what AGENT_MEMORY_STORE carries
    memory_store_resource: str  # memory-stores/<id>
    session_store_name: str    # what AGENT_SESSION_STORE carries
    session_store_resource: str  # session-stores/<name>

    def app_env(self) -> Dict[str, str]:
        """The app env vars that turn on memory (see agent-app/agent/memory.py)."""
        return {
            "AGENT_MEMORY_STORE": self.memory_store_id,
            "AGENT_SESSION_STORE": self.session_store_name,
        }

    def grant_app(self, w: WorkspaceClient, app_service_principal: str) -> None:
        """Give the app's service principal WRITE (read and write) on both stores."""
        for resource in (self.memory_store_resource, self.session_store_resource):
            _grant(w, resource, ("SERVICE_PRINCIPAL", app_service_principal))
            print(f"  Granted WRITE on {resource} to the app's service principal")

    def app_can_write(self, w: WorkspaceClient, app_service_principal: str) -> bool:
        """Whether the app's service principal has a direct WRITE grant on both stores."""
        for resource, key in (
            (self.memory_store_resource, "memory_store_permissions"),
            (self.session_store_resource, "session_store_permissions"),
        ):
            grants = _paged(lambda token: w.api_client.do(
                "GET", f"{_BASE}/{resource}/permissions",
                query={"page_token": token} if token else None,
            ), key)
            if not any(
                (g.get("principal") or {}).get("name") == app_service_principal
                and g.get("permission") == "WRITE"
                for g in grants
            ):
                return False
        return True


# ---------------------------------------------------------------- helpers

# Store IDs: 3-55 characters, lowercase letters, digits, and hyphens.
_MAX_ID = 55


def _base36(n: int) -> str:
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while True:
        n, r = divmod(n, 36)
        out = digits[r] + out
        if not n:
            return out


def store_ids(w: WorkspaceClient, memory_store_name: str, session_store_name: str) -> Tuple[str, str]:
    """This workspace's store IDs: each base name followed by the workspace ID.

    The workspace ID is written in base 36 (16 digits become about 11 characters)
    to stay within the 55-character limit on store IDs.
    """
    suffix = _base36(int(w.get_workspace_id()))
    ids = (f"{memory_store_name}-{suffix}", f"{session_store_name}-{suffix}")
    for store_id in ids:
        if len(store_id) > _MAX_ID:
            raise ValueError(f"Store ID '{store_id}' is longer than {_MAX_ID} characters; shorten its base name.")
    return ids


def _already_exists(error: DatabricksError) -> bool:
    return getattr(error, "error_code", None) in ("ALREADY_EXISTS", "RESOURCE_ALREADY_EXISTS")


def _paged(fetch: Callable[[Optional[str]], dict], key: str) -> Iterator[dict]:
    token = None
    while True:
        response = fetch(token) or {}
        yield from response.get(key, [])
        token = response.get("next_page_token")
        if not token:
            return


def _caller(w: WorkspaceClient) -> Tuple[str, str]:
    """(principal_type, name) of the identity running setup, as the store grant API expects.

    A service principal's user_name is its application ID, which is the name the grant
    API takes; a user's is their email.
    """
    name = w.current_user.me().user_name
    return ("SERVICE_PRINCIPAL" if _UUID.match(name or "") else "USER", name)


def _grant(w: WorkspaceClient, resource: str, principal: Tuple[str, str], permission: str = "WRITE") -> None:
    principal_type, name = principal
    w.api_client.do(
        "POST",
        f"{_BASE}/{resource}/permissions:grant",
        body={"principal": {"principal_type": principal_type, "name": name}, "permission": permission},
    )


def _get(w: WorkspaceClient, resource: str) -> Optional[dict]:
    """The store, or None if it doesn't exist or the caller can't see it."""
    try:
        return w.api_client.do("GET", f"{_BASE}/{resource}")
    except DatabricksError:
        return None


def _find_memory_store(w: WorkspaceClient, display_name: str) -> Optional[dict]:
    stores = _paged(lambda token: w.api_client.do(
        "GET", f"{_BASE}/memory-stores", query={"page_token": token} if token else None,
    ), "managed_memory_stores")
    return next((s for s in stores if s.get("display_name") == display_name), None)


def _grant_caller(w: WorkspaceClient, resource: str) -> None:
    """Give the identity running setup WRITE on a store, so later runs can find and reuse it."""
    principal = _caller(w)
    _grant(w, resource, principal)
    print(f"  Granted WRITE on {resource} to {principal[1]} (the identity running setup)")


def _reuse(w: WorkspaceClient, resource: str, kind: str, name: str) -> dict:
    """Get an existing store, granting the identity running setup access to it first if needed."""
    store = _get(w, resource)
    if store is None:
        # Not visible yet: grant this identity WRITE (allowed for the store's owner or a
        # workspace admin), then look again.
        try:
            _grant_caller(w, resource)
        except DatabricksError as error:
            principal_type, caller = _caller(w)
            raise RuntimeError(
                f"{kind} '{name}' already exists, but {caller} ({principal_type.lower().replace('_', ' ')}), "
                "the identity running setup, has no access to it and can't grant itself access "
                f"({error}).\nFix one of these, then re-run setup:\n"
                f"  - As the store's creator or a workspace admin, grant {caller} WRITE on {resource}:\n"
                f"      POST {_BASE}/{resource}/permissions:grant\n"
                f"      {{\"principal\": {{\"principal_type\": \"{principal_type}\", \"name\": \"{caller}\"}}, "
                "\"permission\": \"WRITE\"}\n"
                f"  - Or, as its creator, delete {resource} so setup recreates it.\n"
                "  - Or run setup as a workspace admin."
            ) from error
        store = _get(w, resource)
        if store is None:
            raise RuntimeError(f"{kind} '{name}' still isn't visible after granting access to the identity running setup.")
    else:
        _grant_caller(w, resource)   # make sure the grant is explicit, so it survives admin changes
    print(f"  Reusing {kind.lower()} '{name}'")
    return store


# ---------------------------------------------------------------- stores

def ensure_memory_store(w: WorkspaceClient, display_name: str, description: str) -> dict:
    """Create the memory store, or reuse it if it exists. Its ID is its display name."""
    resource = f"memory-stores/{display_name}"
    try:
        store = w.api_client.do(
            "POST", f"{_BASE}/memory-stores",
            query={"managed_memory_store_id": display_name},
            body={"display_name": display_name, "description": description},
        )
        print(f"  Created memory store '{display_name}'")
        _grant_caller(w, store.get("name") or resource)
        return store
    except DatabricksError as error:
        if not _already_exists(error):
            raise
    # Stores from older setups may have a different ID; fall back to finding it by display name.
    if _get(w, resource) is None:
        found = _find_memory_store(w, display_name)
        if found:
            resource = found["name"]
    return _reuse(w, resource, "Memory store", display_name)


def ensure_session_store(w: WorkspaceClient, name: str, description: str) -> dict:
    """Create the session store, or reuse it if it exists."""
    resource = f"session-stores/{name}"
    try:
        store = w.api_client.do(
            "POST", f"{_BASE}/session-stores",
            query={"session_store_name": name, "session_store_id": name},
            body={"description": description},
        )
        print(f"  Created session store '{name}'")
        _grant_caller(w, store.get("name") or resource)
        return store
    except DatabricksError as error:
        if not _already_exists(error):
            raise
    return _reuse(w, resource, "Session store", name)


def ensure_agent_stores(
    w: WorkspaceClient, memory_store_name: str, session_store_name: str, description: str
) -> AgentStores:
    """Create (or reuse) this workspace's two stores, with access for the identity running setup.

    memory_store_name and session_store_name are base names (agent.toml); the stores'
    IDs add the workspace ID (see store_ids).
    """
    memory_store_name, session_store_name = store_ids(w, memory_store_name, session_store_name)
    memory = ensure_memory_store(w, memory_store_name, description)
    session = ensure_session_store(w, session_store_name, description)
    memory_resource = memory["name"]  # memory-stores/<id>
    return AgentStores(
        memory_store_id=memory_resource.split("/", 1)[-1],
        memory_store_resource=memory_resource,
        session_store_name=session_store_name,
        session_store_resource=session.get("name") or f"session-stores/{session_store_name}",
    )


def get_agent_stores(w: WorkspaceClient, memory_store_name: str, session_store_name: str) -> AgentStores:
    """Look up this workspace's two stores (base names, as in ensure_agent_stores); raises if either is missing."""
    memory_store_name, session_store_name = store_ids(w, memory_store_name, session_store_name)
    memory = _get(w, f"memory-stores/{memory_store_name}") or _find_memory_store(w, memory_store_name)
    if memory is None:
        raise RuntimeError(f"Memory store '{memory_store_name}' not found")
    session = w.api_client.do("GET", f"{_BASE}/session-stores/{session_store_name}")
    return AgentStores(
        memory_store_id=memory["name"].split("/", 1)[-1],
        memory_store_resource=memory["name"],
        session_store_name=session_store_name,
        session_store_resource=session.get("name") or f"session-stores/{session_store_name}",
    )
