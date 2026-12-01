# _lib/teardown.py
#
# Dev-mode teardown: remove every workspace resource course setup creates for the current user,
# whichever Includes/config/config-*.yaml created it, so a setup and lesson can be tested end to
# end from a clean slate. Ported from the "AI & AgentOps on Databricks" course's Includes/_lib.
#
# This course's setup creates the learner's labuser_<name> catalog and genai schema (the
# genai-model model service, product_specs volume, search_products UC function, and lab tables
# go with the schema), the get-started-genai / get-started-genai-evaluation MLflow experiments,
# and, in the 5.2 lab, the databricks_doc_index AI Search index. The Genie space learners
# create by hand in 4.1 is named in the UI and cannot be swept; delete those by hand.
#
# MLflow production monitoring runs an experiment's registered scorers in a job MLflow creates,
# "[<experiment_id>] Trace Metrics Computation Job". Deleting the experiment doesn't delete
# that job, so teardown deletes it first, including jobs left behind for course experiments
# already in Trash.
#
# Resources are found two ways, and each is deleted only if the current user created or owns it:
#   1. The resource ledger (_lib/resource_ledger.py), which the shared create helpers write
#      to. This course's setup helpers don't record to it yet, so it is usually empty here.
#   2. A name sweep over every Includes/config/config-*.yaml, rebuilding the names each setup
#      path produces.
#
# Never deleted: the shared course data in dbacademy.get_started_genai (Workspace-Setup), the
# shared app and its Agent Bricks memory and session stores, vs_endpoint_1, SQL warehouses, vector search endpoints, Lakebase projects, and
# anything another user owns. Other courses share the user's labuser_<name> catalog, so a
# catalog is dropped only if it holds nothing but this course's schemas; otherwise only those
# schemas go. A Vocareum or config-forced catalog is never dropped.
#
# Run it from Includes/Dev-Teardown. (The dev_mode + resource_cleanup flags in the configs run
# the narrower dev_classroom_cleanup in setup_orchestrator.py, which drops the catalog CASCADE
# blindly; they do not run this module.) teardown_course_resources() is a dry run unless
# dry_run=False.

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import resource_ledger

# The job MLflow production monitoring creates for an experiment's scorers.
_MONITOR_JOB = re.compile(r"^\[(\d+)\] Trace Metrics Computation Job$")

# Delete in this order: what depends on a resource goes before it, and catalogs go last but one.
ORDER = ["app", "serving_endpoint", "job", "pipeline", "alert", "genie_space", "vs_index",
         "model_service", "experiment", "schema", "catalog", "folder"]

# Workspace-wide setup, never torn down per user.
_SKIP_CONFIGS = {"config-workspace-setup.yaml"}


@dataclass
class Resource:
    kind: str
    name: str
    id: str | None = None
    sources: set = field(default_factory=set)     # "ledger", "config-02.yaml", ...
    status: str = "found"                          # found, deleted, failed
    error: str = ""


# ---------------------------------------------------------------- names each setup path produces

def _safe_uc_name(value: str) -> str:
    """Same rule as catalog_utils._safe_uc_name (kept here so teardown doesn't start Spark)."""
    value = re.sub(r"[^a-z0-9_]", "_", value.strip().lower())
    return re.sub(r"_+", "_", value).strip("_") or "user"


def _swept_names(cfg: dict, user: str, course_dir: Path) -> dict[str, set[str]]:
    """{kind: names} for every resource that setup with this config can create for `user`."""
    local = user.split("@")[0]
    vocareum = user.lower().endswith("@vocareum.com")
    names: dict[str, set[str]] = {k: set() for k in ORDER}

    # Catalog and schema (catalog_utils.build_user_catalog). Other courses share the user's
    # labuser_<name> catalog, so a catalog is only a candidate: _resolve drops it only if it
    # holds nothing but course schemas. A Vocareum or forced catalog is never a candidate.
    cat = cfg.get("catalog") or {}
    schema = cat.get("schema_name")
    if vocareum:
        base, own_base = _safe_uc_name(local), False
    elif cat.get("name"):
        base, own_base = cat["name"], False
    else:
        base, own_base = f"{cat.get('prefix') or 'labuser'}_{_safe_uc_name(local)[:19]}", True
    if own_base:
        names["catalog"].add(base)
    if schema:
        names["schema"].add(f"{base}.{schema}")

    # MLflow experiment (experiment_manager.create_experiment writes /Users/<user>/<name>).
    exp = (cfg.get("mlflow") or {}).get("experiment_name")
    if exp:
        names["experiment"].add(f"/Users/{user}/{exp}")

    # 5.2 Lab: the AI Search index learners build on their copy of the docs table. The docs
    # table and the search_products UC function live in the schema and go with it; an index is
    # deleted explicitly first.
    if schema:
        names["vs_index"].add(f"{base}.{schema}.databricks_doc_index")

    return names


# ---------------------------------------------------------------- finding what exists

def _normalize(kind: str, name: str) -> str:
    """Experiments and folders are compared as /Users/... paths, without the /Workspace prefix."""
    return name.removeprefix("/Workspace") if kind in ("experiment", "folder") else name


def _not_found(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return any(s in text for s in ("notfound", "not_found", "does not exist", "doesn't exist", "404"))


def _paged(w, path: str, key: str, query: dict | None = None) -> list[dict]:
    items, token = [], None
    while True:
        q = dict(query or {}, **({"page_token": token} if token else {}))
        page = w.api_client.do("GET", path, query=q) or {}
        items += page.get(key, []) or []
        token = page.get("next_page_token")
        if not token:
            return items


def _model_services_in(w, schema_fqn: str) -> list[str]:
    try:
        found = _paged(w, "/api/2.1/unity-catalog/model-services", "model_services",
                       {"parent": f"schemas/{schema_fqn}"})
    except Exception as e:
        if not _not_found(e):
            print(f"  Warning: couldn't list model services in {schema_fqn}: {e}")
        return []
    out = []
    for svc in found:
        name = (svc.get("full_name") or svc.get("name") or "").removeprefix("model-services/")
        if name:
            out.append(name if name.count(".") == 2 else f"{schema_fqn}.{name}")
    return out


def _resolve(w, wanted: dict[str, dict[str, set]], user: str, protected: set[str]) -> list[Resource]:
    """The wanted resources that exist and belong to `user`."""
    found: list[Resource] = []

    def add(kind, name, id=None, sources=None):
        found.append(Resource(kind, name, None if id is None else str(id),
                              set(wanted[kind].get(name, set())) | set(sources or ())))

    for name in wanted["app"]:
        try:
            app = w.apps.get(name=name)
            if app.creator == user:
                add("app", name)
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check app {name}: {e}")

    for name in wanted["serving_endpoint"]:
        try:
            ep = w.serving_endpoints.get(name=name)
            if ep.creator == user:
                add("serving_endpoint", name)
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check serving endpoint {name}: {e}")

    for name in wanted["job"]:
        for job in w.jobs.list(name=name):
            if job.settings and job.settings.name == name and job.creator_user_name == user:
                add("job", name, job.job_id)

    for name in wanted["pipeline"]:
        for p in w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
            if p.name == name and p.creator_user_name == user:
                add("pipeline", name, p.pipeline_id)

    if wanted["alert"]:
        for alert in _paged(w, "/api/2.0/alerts", "alerts", {"page_size": 100}):
            if alert.get("display_name") in wanted["alert"] and alert.get("owner_user_name") == user:
                add("alert", alert["display_name"], alert["id"])

    if wanted["genie_space"]:
        titles = {t.lower(): t for t in wanted["genie_space"]}
        for space in _paged(w, "/api/2.0/genie/spaces", "spaces"):
            title = (space.get("title") or "").lower()
            if title in titles:
                add("genie_space", titles[title], space.get("space_id") or space.get("id"))

    for path in wanted["experiment"]:
        if not path.startswith(f"/Users/{user}/"):
            continue
        try:
            exp = w.experiments.get_by_name(experiment_name=path).experiment
            if exp and (exp.lifecycle_stage or "active") == "active":
                add("experiment", path, exp.experiment_id)
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check experiment {path}: {e}")

    # Production monitoring jobs. One for each course experiment found above, plus any left running
    # for a course experiment that is already deleted: MLflow keeps a deleted experiment in Trash
    # under its name, or under the "<name>-deleted-<time>" name teardown gives it.
    course_experiments = {r.id for r in found if r.kind == "experiment"}
    basenames = {p.rsplit("/", 1)[-1] for p in wanted["experiment"]}
    try:
        for job in w.jobs.list():
            name = (job.settings.name if job.settings else None) or ""
            match = _MONITOR_JOB.match(name)
            if not match or job.creator_user_name != user:
                continue
            exp_id = match.group(1)
            if exp_id in course_experiments:
                add("job", name, job.job_id, sources=("monitors a course experiment",))
                continue
            try:
                exp = w.experiments.get_experiment(experiment_id=exp_id).experiment
            except Exception as e:
                if not _not_found(e):
                    print(f"  Warning: couldn't check experiment {exp_id} for {name}: {e}")
                continue
            base = (exp.name or "").rsplit("/", 1)[-1]
            if exp.lifecycle_stage == "deleted" and any(base == b or base.startswith(f"{b}-deleted-") for b in basenames):
                add("job", name, job.job_id, sources=("monitors a deleted course experiment",))
    except Exception as e:
        print(f"  Warning: couldn't list jobs to find production monitoring jobs: {e}")

    # A catalog goes only if every schema in it is a course schema. Otherwise only the course
    # schemas in it go, so another course's work in a shared labuser_<name> catalog survives.
    catalogs = []
    for name in wanted["catalog"]:
        try:
            if w.catalogs.get(name=name).owner != user:
                continue
            others = sorted(s.name for s in w.schemas.list(catalog_name=name)
                            if s.name not in ("information_schema", "default")
                            and s.full_name not in wanted["schema"])
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check catalog {name}: {e}")
            continue
        if others:
            print(f"  Keeping catalog {name}: it also holds {', '.join(others)}. Only course schemas go.")
        else:
            add("catalog", name)
            catalogs.append(name)

    schemas = []
    for name in wanted["schema"]:
        if name.split(".")[0] in catalogs:         # goes with its catalog
            continue
        try:
            if w.schemas.get(full_name=name).owner == user:
                add("schema", name)
                schemas.append(name)
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check schema {name}: {e}")

    # Model services and vector search indexes live in catalogs and schemas, but delete them
    # explicitly first rather than relying on a CASCADE drop to reach them.
    in_scope = list(schemas)
    for c in catalogs:
        try:
            in_scope += [s.full_name for s in w.schemas.list(catalog_name=c)
                         if s.name not in ("information_schema",)]
        except Exception as e:
            print(f"  Warning: couldn't list schemas in {c}: {e}")
    for name in sorted(set(wanted["model_service"]) | {m for s in in_scope for m in _model_services_in(w, s)}):
        add("model_service", name, sources=() if name in wanted["model_service"] else ("in a course schema",))

    for name in wanted["vs_index"]:
        try:
            w.vector_search_indexes.get_index(index_name=name)
            add("vs_index", name)
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check vector search index {name}: {e}")

    for path in wanted["folder"]:
        if not path.startswith(f"/Users/{user}/") or any(path == p or p.startswith(path + "/") for p in protected):
            continue                               # never the user's home, the course, or Includes
        try:
            w.workspace.get_status(path=path)
            add("folder", path)
        except Exception as e:
            if not _not_found(e):
                print(f"  Warning: couldn't check folder {path}: {e}")

    return found


# ---------------------------------------------------------------- deleting

def _wait_until_gone(get, what: str, timeout_s: int = 600) -> None:
    """Apps and serving endpoints are deleted in the background. Wait, so setup can reuse the name."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            get()
        except Exception as e:
            if _not_found(e):
                return
            raise
        time.sleep(10)
    raise TimeoutError(f"{what} was still being deleted after {timeout_s // 60} minutes")


def _delete(w, r: Resource) -> None:
    if r.kind == "app":
        w.apps.delete(name=r.name)
        _wait_until_gone(lambda: w.apps.get(name=r.name), f"App {r.name}")
        # An Agent Bricks app also has a Runtime Store, owned by the app's identity. A store left behind
        # blocks a new app with the same name from deploying, so it goes with the app.
        if r.name.startswith("agent-bricks-"):
            try:
                w.api_client.do("DELETE", f"/api/2.0/agents/runtime-stores/{r.name}")
            except Exception as e:
                if not _not_found(e):
                    print(f"  Warning: couldn't delete the Runtime Store of {r.name}: {e}")
    elif r.kind == "serving_endpoint":
        w.serving_endpoints.delete(name=r.name)
        _wait_until_gone(lambda: w.serving_endpoints.get(name=r.name), f"Serving endpoint {r.name}")
    elif r.kind == "job":
        w.jobs.delete(job_id=int(r.id))
    elif r.kind == "pipeline":
        w.pipelines.delete(pipeline_id=r.id)
    elif r.kind == "alert":
        w.api_client.do("DELETE", f"/api/2.0/alerts/{r.id}")
    elif r.kind == "genie_space":
        w.api_client.do("DELETE", f"/api/2.0/genie/spaces/{r.id}")
    elif r.kind == "vs_index":
        w.vector_search_indexes.delete_index(index_name=r.name)
    elif r.kind == "model_service":
        w.api_client.do("DELETE", f"/api/2.1/unity-catalog/model-services/{r.name}")
    elif r.kind == "experiment":
        # Rename first: a deleted experiment keeps its name, and setup would restore it.
        w.experiments.update_experiment(experiment_id=r.id, new_name=f"{r.name}-deleted-{int(time.time())}")
        w.experiments.delete_experiment(experiment_id=r.id)
    elif r.kind == "schema":
        w.schemas.delete(full_name=r.name, force=True)
    elif r.kind == "catalog":
        w.catalogs.delete(name=r.name, force=True)
    elif r.kind == "folder":
        w.workspace.delete(path=r.name, recursive=True)
    else:
        raise ValueError(f"Unknown resource kind: {r.kind}")


# ---------------------------------------------------------------- entry point

def teardown_course_resources(config_dir: str | Path | None = None, dry_run: bool = True) -> list[Resource]:
    """Find, and unless `dry_run`, delete every course resource the current user has.

    `config_dir` is Includes/config. It defaults to the one next to this module. Returns the
    resources found, with each one's status after the run.
    """
    from databricks.sdk import WorkspaceClient

    config_dir = Path(config_dir) if config_dir else Path(__file__).resolve().parent.parent / "config"
    course_dir = config_dir.resolve().parent.parent
    w = WorkspaceClient()
    user = w.current_user.me().user_name

    wanted: dict[str, dict[str, set]] = {k: {} for k in ORDER}
    courses = {""}                                 # "" is the unscoped ledger
    for path in sorted(config_dir.glob("config-*.yaml")):
        if path.name in _SKIP_CONFIGS:
            continue
        cfg = yaml.safe_load(path.read_text()) or {}
        courses.add(cfg.get("course_name") or "")
        for kind, names in _swept_names(cfg, user, course_dir).items():
            for n in names:
                wanted[kind].setdefault(_normalize(kind, n), set()).add(path.name)

    ledger = {c: resource_ledger.entries(c, user) for c in courses}
    for items in ledger.values():
        for e in items:
            if e["kind"] in wanted:
                wanted[e["kind"]].setdefault(_normalize(e["kind"], e["name"]), set()).add("ledger")

    protected = {p.removeprefix("/Workspace") for p in
                 (f"/Users/{user}", str(course_dir), str(course_dir / "Includes"))}
    found = sorted(_resolve(w, wanted, user, protected), key=lambda r: (ORDER.index(r.kind), r.name))

    mode = "DRY RUN: nothing is deleted" if dry_run else "Deleting"
    print(f"\nCourse resources for {user} ({mode})")
    if not found:
        print("  Nothing to tear down.")
    for r in found:
        print(f"  {r.kind:<17} {r.name}   [{', '.join(sorted(r.sources))}]")
    if dry_run:
        if found:
            print("\nRun teardown_course_resources(dry_run=False) to delete these.")
        return found

    for r in found:
        try:
            _delete(w, r)
            r.status = "deleted"
        except Exception as e:
            if _not_found(e):                      # already gone, e.g. with its catalog
                r.status = "deleted"
            else:
                r.status, r.error = "failed", str(e).splitlines()[0]
                print(f"  Couldn't delete {r.kind} {r.name}: {r.error}")

    # The ledger keeps only what is still there.
    for course, items in ledger.items():
        failed = {(r.kind, r.name) for r in found if r.status == "failed"}
        resource_ledger.forget([e for e in items if (e["kind"], e["name"]) not in failed], course, user)

    deleted = sum(r.status == "deleted" for r in found)
    failed = [r for r in found if r.status == "failed"]
    print(f"\nTeardown done: {deleted} deleted" + (f", {len(failed)} failed (see above)." if failed else "."))
    return found
