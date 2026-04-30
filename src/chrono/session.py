"""In-memory session state for the Chrono MCP server.

SessionContext tracks the active work session: when it started, what work
was done, and which Odoo project/task is being targeted.

Design decisions:
- stamp_start() is idempotent: only sets start_time when it is None.
- duration_hours() returns 0.0 if stamp_start() has not been called —
  read-only browsing must not pollute timing.
- reset() returns all fields to their defaults (None / empty list).
- _session is the module-level singleton used by server.py tool functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass
class SessionContext:
    start_time: datetime | None
    work_items: list[str]
    project_id: int | None
    task_id: int | None

    def stamp_start(self) -> None:
        """Record the session start time. Idempotent — no-op if already started."""
        if self.start_time is None:
            self.start_time = datetime.now(UTC)

    def duration_hours(self) -> float:
        """Return elapsed hours since stamp_start(), or 0.0 if not yet started."""
        if self.start_time is None:
            return 0.0
        elapsed = datetime.now(UTC) - self.start_time
        return elapsed.total_seconds() / 3600

    def reset(self) -> None:
        """Zero all session state back to defaults."""
        self.start_time = None
        self.work_items = []
        self.project_id = None
        self.task_id = None


# Module-level singleton — tool functions in server.py mutate this object.
_session = SessionContext(
    start_time=None,
    work_items=[],
    project_id=None,
    task_id=None,
)
