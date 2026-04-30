"""Chrono MCP server — six tool-decorated async functions.

Design decisions:
- FastMCP decorator API used (auto-generates schemas from type hints).
- Module-level _client seam: tests replace chrono.server._client with an AsyncMock.
- _session singleton imported from chrono.session; tests mutate it directly.
- import git at top level so tests can patch chrono.server.git.
- log_hours: validates hours > 0 BEFORE calling OdooClient (tool-level guard).
- close_session: checks _session.start_time is not None before logging hours.
- log_from_branch: 1.0h per ConceptualEntry (flat, deterministic allocation).
  Filter commits by committed_datetime within the since_hours window.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import git

from mcp.server.fastmcp import FastMCP

from chrono.errors import NoRepoError
from chrono.grouper import Commit, group
from chrono.odoo import OdooClient
from chrono.session import _session

# Module-level MCP instance
mcp = FastMCP("chrono")

# Lazy injectable client seam — tests replace with AsyncMock(spec=OdooClient).
_client: OdooClient | None = None


def _get_client() -> OdooClient:
    """Return the module-level client, creating it lazily from env vars if needed."""
    global _client
    if _client is None:
        _client = OdooClient(
            url=os.environ["ODOO_URL"],
            user=os.environ["ODOO_USER"],
            api_key=os.environ["ODOO_API_KEY"],
        )
    return _client


def _today_iso() -> str:
    """Return today's date as an ISO 8601 string (UTC). Pure helper — no side effects."""
    return datetime.now(UTC).date().isoformat()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def get_projects() -> list[dict]:
    """Return the list of active Odoo projects visible to the configured user."""
    client = _get_client()
    return await client.list_projects()


@mcp.tool()
async def get_tasks(project_id: int) -> list[dict]:
    """Return tasks associated with the given project."""
    client = _get_client()
    return await client.list_tasks(project_id)


@mcp.tool()
async def create_task(project_id: int, name: str) -> dict:
    """Return a task for (project_id, name), creating it if it does not exist.

    Idempotent: if a task with the given name already exists on the project,
    the existing task dict is returned without creating a duplicate.
    """
    client = _get_client()
    return await client.create_task(project_id, name)


@mcp.tool()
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

    client = _get_client()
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

    client = _get_client()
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
async def log_from_branch(
    project_id: int,
    task_id: int,
    since_hours: int = 24,
) -> dict:
    """Read the git log of cwd, group conventional commits, and log entries in Odoo.

    One timesheet entry of 1.0h is created per ConceptualEntry produced by
    grouper.group(). Non-conventional commits pass through with warning=True.

    Raises NoRepoError if cwd is not a git repository.
    """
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

    client = _get_client()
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


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    """Start the MCP server. Fails fast if required env vars are missing."""
    from dotenv import load_dotenv

    load_dotenv()

    required = ["ODOO_URL", "ODOO_USER", "ODOO_API_KEY"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing required env vars: {missing}")

    mcp.run()
