"""Chrono MCP server — fourteen tool-decorated async functions.

Design decisions:
- FastMCP decorator API used (auto-generates schemas from type hints).
- _surface_odoo_errors wraps every tool: OdooError/AuthError become a structured
  {"status": "error", "message": ...} dict instead of propagating with an empty
  reason through FastMCP. ValueError/NoRepoError (usage guards) still propagate.
- Module-level _client seam: tests replace chrono.server._client with an AsyncMock.
- _session singleton imported from chrono.session; tests mutate it directly.
- import git at top level so tests can patch chrono.server.git.
- log_hours: validates hours > 0 BEFORE calling OdooClient (tool-level guard).
- close_session: checks _session.start_time is not None before logging hours.
- log_from_branch: 1.0h per ConceptualEntry (flat, deterministic allocation).
  Filter commits by committed_datetime within the since_hours window.
- suggest_task_from_branch: reads git context, fetches list_my_tasks(), delegates
  ranking to matcher.suggest(). Signal detection uses matcher internals
  (_tokenize, _BRANCH_STOPWORDS) to determine status before calling suggest().
  Status priority: no_tasks_found > detached_head > branch_not_informative > ok.
"""
from __future__ import annotations

import functools
import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import TypeVar

import git

from mcp.server.fastmcp import FastMCP

from chrono.errors import AuthError, NoRepoError, OdooError
from chrono.grouper import Commit, group
from chrono import matcher
from chrono.matcher import _BRANCH_STOPWORDS, _tokenize
from chrono.odoo import OdooClient
from chrono.session import _session

# Module-level MCP instance
mcp = FastMCP("chrono")

# Lazy injectable client seam — tests replace with AsyncMock(spec=OdooClient).
_client: OdooClient | None = None


async def _get_client() -> OdooClient:
    """Return the module-level client, creating and authenticating it lazily."""
    global _client
    if _client is None:
        _client = OdooClient(
            url=os.environ["ODOO_URL"],
            db=os.environ["ODOO_DB"],
            user=os.environ["ODOO_USER"],
            api_key=os.environ["ODOO_API_KEY"],
        )
        await _client.authenticate()
    return _client


def _today_iso() -> str:
    """Return today's date as an ISO 8601 string (UTC). Pure helper — no side effects."""
    return datetime.now(UTC).date().isoformat()


_T = TypeVar("_T")


def _surface_odoo_errors(
    fn: Callable[..., Awaitable[_T]],
) -> Callable[..., Awaitable[_T | dict]]:
    """Convert Odoo-layer failures into a structured error dict.

    FastMCP does not reliably forward exception messages to the LLM client —
    a raised OdooError/AuthError surfaces as a tool error with an EMPTY reason.
    Wrapping each tool catches those two and returns
    ``{"status": "error", "message": str(exc), "error_type": ...}`` so the
    caller always sees why the call failed.

    Usage guards (ValueError) and environment errors (NoRepoError) are NOT
    caught — they are caller/environment bugs and must propagate.
    """

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except (OdooError, AuthError) as exc:
            return {
                "status": "error",
                "message": str(exc),
                "error_type": type(exc).__name__,
            }

    return wrapper


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_surface_odoo_errors
async def get_projects() -> list[dict]:
    """Return the list of active Odoo projects visible to the configured user."""
    client = await _get_client()
    return await client.list_projects()


@mcp.tool()
@_surface_odoo_errors
async def get_tasks(project_id: int) -> list[dict]:
    """Return tasks associated with the given project."""
    client = await _get_client()
    return await client.list_tasks(project_id)


@mcp.tool()
@_surface_odoo_errors
async def create_task(project_id: int, name: str) -> dict:
    """Return a task for (project_id, name), creating it if it does not exist.

    Idempotent: if a task with the given name already exists on the project,
    the existing task dict is returned without creating a duplicate.
    """
    client = await _get_client()
    return await client.create_task(project_id, name)


@mcp.tool()
@_surface_odoo_errors
async def log_hours(
    project_id: int,
    task_id: int,
    hours: float,
    description: str,
) -> dict:
    """Create a timesheet entry for today.

    Raises ValueError if hours <= 0 — validated BEFORE any Odoo call.
    """
    if hours <= 0:
        raise ValueError(f"hours must be positive, got {hours!r}")

    client = await _get_client()
    date_str = _today_iso()
    entry_id = await client.create_timesheet_entry(
        project_id=project_id,
        task_id=task_id,
        hours=hours,
        description=description,
        date=date_str,
    )
    return {"status": "ok", "entry_id": entry_id, "hours": hours}


@mcp.tool()
@_surface_odoo_errors
async def close_session(
    project_id: int,
    task_id: int,
    description: str,
    hours_override: float | None = None,
) -> dict:
    """Log hours for the active session and reset session state.

    The duration is auto-detected from _session.start_time. If hours_override
    is provided, that value is used instead of the detected duration.

    Returns an error dict (no exception raised) when no session is active.
    """
    if _session.start_time is None:
        return {"status": "error", "message": "No active session in progress"}

    detected_hours = _session.duration_hours()
    logged_hours = hours_override if hours_override is not None else detected_hours

    client = await _get_client()
    date_str = _today_iso()
    entry_id = await client.create_timesheet_entry(
        project_id=project_id,
        task_id=task_id,
        hours=logged_hours,
        description=description,
        date=date_str,
    )

    _session.reset()

    return {
        "status": "ok",
        "entry_id": entry_id,
        "detected_hours": detected_hours,
        "logged_hours": logged_hours,
    }


@mcp.tool()
@_surface_odoo_errors
async def log_from_branch(
    project_id: int | None = None,
    task_id: int | None = None,
    since_hours: int = 24,
) -> dict:
    """Read the git log of cwd, group conventional commits, and log entries in Odoo.

    Dual-mode dispatch:
    - Both project_id and task_id absent → suggest mode (no Odoo writes).
    - Both provided → log mode (creates timesheet entries).
    - Exactly one provided → error, no side effects.

    One timesheet entry of 1.0h is created per ConceptualEntry produced by
    grouper.group(). Non-conventional commits pass through with warning=True.

    Raises NoRepoError if cwd is not a git repository.
    """
    # 1. Asymmetric guard — must precede any I/O
    if (project_id is None) != (task_id is None):
        return {
            "status": "error",
            "message": "Provide both project_id and task_id, or neither.",
        }

    # 2. Suggest mode — both IDs absent
    if project_id is None and task_id is None:
        result = await _suggest_from_branch(since_hours)
        if result["status"] == "ok":
            result["status"] = "needs_confirmation"
        return result

    # 3. Log mode — both IDs provided
    try:
        repo = git.Repo(os.getcwd())
    except git.InvalidGitRepositoryError as exc:
        raise NoRepoError(f"Not a git repository: {os.getcwd()}") from exc

    cutoff = datetime.now(UTC) - timedelta(hours=since_hours)

    raw_commits = [
        c for c in repo.iter_commits()
        if c.committed_datetime >= cutoff
    ]

    commits = [Commit(message=c.message.strip()) for c in raw_commits]
    entries = group(commits)

    client = await _get_client()
    date_str = _today_iso()

    for entry in entries:
        await client.create_timesheet_entry(
            project_id=project_id,
            task_id=task_id,
            hours=1.0,
            description=entry.description,
            date=date_str,
        )

    warning_count = sum(1 for e in entries if e.warning)

    return {
        "status": "ok",
        "entries_logged": len(entries),
        "warnings": warning_count,
        "commits_processed": len(commits),
    }


async def _suggest_from_branch(since_hours: int) -> dict:
    """Private helper: validate since_hours, read git context, fetch tasks, rank candidates.

    Raises:
        ValueError: if since_hours < 1.
        NoRepoError: if cwd is not a git repository.

    Returns:
        {
            "status": "ok" | "branch_not_informative" | "no_tasks_found" | "detached_head",
            "branch": str | None,
            "commit_count": int,
            "candidates": [...]
        }
    """
    if since_hours < 1:
        raise ValueError(f"since_hours must be >= 1, got {since_hours!r}")

    try:
        repo = git.Repo(os.getcwd())
    except git.InvalidGitRepositoryError as exc:
        raise NoRepoError(f"Not a git repository: {os.getcwd()}") from exc

    # --- Detect branch name (TypeError in detached HEAD state) ---------------
    branch_str: str | None
    try:
        branch_str = repo.active_branch.name
    except TypeError:
        branch_str = None

    # --- Collect recent commit subjects --------------------------------------
    cutoff = datetime.now(UTC) - timedelta(hours=since_hours)
    raw_commits = [
        c for c in repo.iter_commits()
        if c.committed_datetime >= cutoff
    ]
    commit_subjects = [c.message.strip().split("\n")[0] for c in raw_commits]

    # --- Fetch tasks ---------------------------------------------------------
    client = await _get_client()
    tasks = await client.list_my_tasks()

    if not tasks:
        return {
            "status": "no_tasks_found",
            "branch": branch_str,
            "commit_count": len(raw_commits),
            "candidates": [],
        }

    # --- Determine query signal ----------------------------------------------
    # Compute branch tokens (applying stopwords) and commit tokens to detect
    # whether there is any informative signal before calling matcher.suggest().
    if branch_str is not None:
        branch_tokens = _tokenize(branch_str) - _BRANCH_STOPWORDS
    else:
        branch_tokens = frozenset()

    commit_tokens: frozenset[str] = frozenset()
    for subject in commit_subjects:
        commit_tokens = commit_tokens | _tokenize(subject)

    query_tokens = branch_tokens | commit_tokens

    # Build status
    if branch_str is None:
        # Detached HEAD — ranking proceeds on commit subjects only
        status = "detached_head"
    elif not query_tokens:
        status = "branch_not_informative"
    else:
        status = "ok"

    # --- Rank tasks ----------------------------------------------------------
    candidates = matcher.suggest(
        branch=branch_str if branch_str is not None else "",
        commits=commit_subjects,
        tasks=tasks,
    )

    return {
        "status": status,
        "branch": branch_str,
        "commit_count": len(raw_commits),
        "candidates": [
            {
                "task_id": c.task_id,
                "task_name": c.task_name,
                "project_id": c.project_id,
                "project_name": c.project_name,
                "score": c.score,
                "confidence": c.confidence,
            }
            for c in candidates
        ],
    }


@mcp.tool()
@_surface_odoo_errors
async def suggest_task_from_branch(since_hours: int = 24) -> dict:
    """Suggest Odoo tasks matching the current git branch + recent commits.

    Reads the active branch name and recent commit subjects from the git repo
    in cwd, fetches tasks assigned to the authenticated user, and returns a
    ranked list of candidates based on token-overlap similarity.

    Returns:
        {
            "status": "ok" | "branch_not_informative" | "no_tasks_found" | "detached_head",
            "branch": str | None,
            "commit_count": int,
            "candidates": [
                {
                    "task_id": int, "task_name": str,
                    "project_id": int, "project_name": str,
                    "score": float, "confidence": "high"|"medium"|"low"
                },
                ...   # up to 3
            ]
        }

    Raises:
        ValueError: if since_hours < 1.
    """
    return await _suggest_from_branch(since_hours)


@mcp.tool()
@_surface_odoo_errors
async def get_task_detail(task_id: int) -> dict:
    """Return metadata for a task: name, description, stage, project, and assignees."""
    client = await _get_client()
    detail = await client.get_task_detail(task_id)
    if not detail:
        return {"status": "not_found", "task_id": task_id}
    return {"status": "ok", **detail}


@mcp.tool()
@_surface_odoo_errors
async def update_task_description(task_id: int, description: str) -> dict:
    """Overwrite the description of an Odoo task.

    Returns {"status": "ok", "task_id": id} on success,
    {"status": "not_found", "task_id": id} if the task does not exist.
    Empty description is allowed (clears the field).
    """
    client = await _get_client()
    updated = await client.update_task_description(task_id, description)
    if not updated:
        return {"status": "not_found", "task_id": task_id}
    return {"status": "ok", "task_id": task_id}


@mcp.tool()
@_surface_odoo_errors
async def get_task_hours(task_id: int) -> dict:
    """Return all timesheet entries registered for a task.

    Useful for checking what hours have already been logged before adding more.
    Returns entries ordered by date descending with total hours summary.
    """
    client = await _get_client()
    entries = await client.list_task_hours(task_id)
    total = sum(e["hours"] for e in entries)
    return {
        "status": "ok",
        "task_id": task_id,
        "total_hours": total,
        "entry_count": len(entries),
        "entries": entries,
    }


@mcp.tool()
@_surface_odoo_errors
async def get_my_hours_today() -> dict:
    """Return a summary of today's timesheet entries for the authenticated user.

    Fetches all account.analytic.line rows where user_id matches the current user
    and date equals today.  Returns a total, an entry count, a by-task breakdown,
    and the full entry list.

    Returns::

        {
            "status": "ok",
            "date": "YYYY-MM-DD",
            "total_hours": float,
            "entry_count": int,
            "by_task": [
                {"task_id_num": int | None, "task": str | None, "project": str | None, "hours": float},
                ...
            ],
            "entries": [...],   # raw mapped entries from OdooClient
        }
    """
    client = await _get_client()
    entries = await client.list_my_hours_today()
    total_hours = sum(e["hours"] for e in entries)

    # Build by_task: aggregate hours per task_id_num (key), keeping first seen name/project
    by_task_map: dict = {}
    for entry in entries:
        key = entry["task_id_num"]
        if key not in by_task_map:
            by_task_map[key] = {
                "task_id_num": key,
                "task": entry["task_id"],
                "project": entry["project"],
                "hours": 0.0,
            }
        by_task_map[key]["hours"] += entry["hours"]

    by_task = list(by_task_map.values())

    return {
        "status": "ok",
        "date": _today_iso(),
        "total_hours": total_hours,
        "entry_count": len(entries),
        "by_task": by_task,
        "entries": entries,
    }


@mcp.tool()
@_surface_odoo_errors
async def get_subtasks(task_id: int) -> dict:
    """Return a task's parent and its direct subtasks.

    Fetches the parent task (if any) and the list of immediate children,
    letting the caller see the full hierarchy around a task — both up and
    one level down.  Useful before reparenting or before deciding whether
    it is safe to delete.

    Returns ``{"status": "not_found", "task_id": id}`` when the task does
    not exist, or ``{"status": "ok", "task_id", "parent_id", "parent_name",
    "subtasks": [...]}`` on success.
    """
    client = await _get_client()
    result = await client.get_subtasks(task_id)
    if not result:
        return {"status": "not_found", "task_id": task_id}
    return {"status": "ok", **result}


@mcp.tool()
@_surface_odoo_errors
async def set_parent_task(task_id: int, parent_id: int | None = None) -> dict:
    """Set or clear the parent of a task (reparenting).

    Pass parent_id to attach the task under a parent.  Pass parent_id=None
    (or omit it) to detach the task from its current parent, making it a
    top-level task.

    Returns ``{"status": "ok", "task_id": id}`` on success,
    ``{"status": "not_found", "task_id": id}`` if the task does not exist.
    """
    client = await _get_client()
    updated = await client.set_parent_task(task_id, parent_id)
    if not updated:
        return {"status": "not_found", "task_id": task_id}
    return {"status": "ok", "task_id": task_id}


@mcp.tool()
@_surface_odoo_errors
async def delete_task(task_id: int, cascade: bool = False) -> dict:
    """Permanently delete an Odoo task.

    WARNING: this action is irreversible.  The task and all its timesheet
    entries are removed from Odoo with no undo.

    Safety guard: if the task has subtasks, the deletion is REFUSED and an
    error dict is returned explaining how many children exist.  Pass
    cascade=True to override this guard and delete the parent (Odoo will
    cascade the deletion to all child tasks automatically).

    Return shapes:

    - ``{"status": "deleted", "task_id": int}`` — deleted successfully.
    - ``{"status": "not_found", "task_id": int}`` — task does not exist.
    - ``{"status": "has_subtasks", "child_count": int, "child_ids": [...]}``
      — refused; pass cascade=True to force deletion of the parent.  How child
      tasks are handled depends on the ``ondelete`` rule configured for
      ``project.task.parent_id`` in this Odoo instance — they may be deleted
      or orphaned (parent_id cleared).  Verify against the live instance.
    """
    client = await _get_client()
    return await client.delete_task(task_id, cascade)


@mcp.tool()
@_surface_odoo_errors
async def update_task_stage(task_id: int, stage: str) -> dict:
    """Move a task to a named stage.

    Resolves the stage name (e.g. 'To Do', 'En Proceso', 'Code Review',
    'Testing', 'Delivery') to its Odoo id, then writes stage_id on the task.
    Stage name lookup is global (not project-scoped) — v1 behaviour.

    Return shapes:

    - ``{"status": "ok", "task_id": int, "stage": str}`` — stage updated.
    - ``{"status": "stage_not_found", "stage": str}`` — no stage with that name exists.
    - ``{"status": "not_found", "task_id": int}`` — task does not exist.
    """
    client = await _get_client()
    return await client.update_task_stage(task_id, stage)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    """Start the MCP server. Fails fast if required env vars are missing."""
    from dotenv import load_dotenv

    load_dotenv()

    required = ["ODOO_URL", "ODOO_DB", "ODOO_USER", "ODOO_API_KEY"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing required env vars: {missing}")

    mcp.run()
