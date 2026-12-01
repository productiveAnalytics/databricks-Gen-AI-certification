# _lib/resource_ledger.py
#
# A per-user record of the workspace resources course setup creates, so dev-mode teardown
# (_lib/teardown.py) can remove them no matter which config created them.
#
# Each create helper calls record() after it creates a resource. The ledger is a JSON file in
# the user's home folder, one per course:
#   /Workspace/Users/<user>/.course_resources/<course-slug>.json
# Recording is best effort: a failure to record never breaks setup. Teardown also sweeps for
# resources by the names the configs produce, so anything not recorded is still found.

import json
import re
import time
from pathlib import Path

_course: str | None = None
_user: str | None = None


def set_course(course_name: str | None) -> None:
    """Scope later record() calls to this course. The orchestrator calls this first."""
    global _course
    _course = course_name or None


def _current_user() -> str:
    global _user
    if _user is None:
        from databricks.sdk import WorkspaceClient
        _user = WorkspaceClient().current_user.me().user_name
    return _user


def _slug(course_name: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (course_name or "unscoped").lower()).strip("-") or "unscoped"


def ledger_path(course_name: str | None = None, user: str | None = None) -> Path:
    course = course_name if course_name is not None else _course
    return Path(f"/Workspace/Users/{user or _current_user()}/.course_resources/{_slug(course)}.json")


def entries(course_name: str | None = None, user: str | None = None) -> list[dict]:
    """The recorded resources for a course, oldest first. Empty if there is no ledger."""
    path = ledger_path(course_name, user)
    try:
        return json.loads(path.read_text()) if path.exists() else []
    except Exception as e:
        print(f"  Warning: couldn't read the resource ledger {path}: {e}")
        return []


def _write(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=1))


def record(kind: str, name: str, id: str | int | None = None, **extra) -> None:
    """Note that setup created (or reused) a resource. Replaces an earlier entry of the same kind and name."""
    try:
        path = ledger_path()
        items = [e for e in entries(_course) if not (e["kind"] == kind and e["name"] == name)]
        items.append({"kind": kind, "name": name, "id": None if id is None else str(id),
                      "recorded_at": int(time.time()), **extra})
        _write(path, items)
    except Exception as e:
        print(f"  Warning: couldn't record {kind} '{name}' in the resource ledger: {e}")


def forget(removed: list[dict], course_name: str | None = None, user: str | None = None) -> None:
    """Drop entries from the ledger, for example after teardown deletes them."""
    path = ledger_path(course_name, user)
    if not path.exists():
        return
    gone = {(e["kind"], e["name"]) for e in removed}
    _write(path, [e for e in entries(course_name, user) if (e["kind"], e["name"]) not in gone])
