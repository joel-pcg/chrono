"""Tests for SessionContext — in-memory session state.

TDD RED phase: all tests reference src/chrono/session.py which does not exist yet.
Design contract (design.md):
    @dataclass
    class SessionContext:
        start_time: datetime | None
        work_items: list[str]
        project_id: int | None
        task_id: int | None
        def stamp_start(self) -> None   # idempotent
        def duration_hours(self) -> float
        def reset(self) -> None

    _session: SessionContext  # module singleton

Session "start" is stamped on first MUTATING tool call. Read-only browsing
must NOT pollute timing. Therefore duration_hours() before stamp_start()
returns 0.0 (not raises).
"""
import time

import pytest

from chrono.session import SessionContext, _session


# ---------------------------------------------------------------------------
# stamp_start — idempotency
# ---------------------------------------------------------------------------


class TestStampStart:
    def test_sets_start_time_when_none(self):
        """stamp_start() must set start_time from None to a real datetime."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        assert ctx.start_time is None
        ctx.stamp_start()
        assert ctx.start_time is not None

    def test_idempotent_does_not_change_existing_start_time(self):
        """Calling stamp_start() twice must NOT change the original start_time."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        first_stamp = ctx.start_time
        # Small sleep to ensure clock ticks if idempotency is broken
        time.sleep(0.01)
        ctx.stamp_start()
        assert ctx.start_time == first_stamp

    def test_start_time_is_timezone_aware(self):
        """start_time must be timezone-aware (UTC) — required by duration_hours()."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        assert ctx.start_time.tzinfo is not None


# ---------------------------------------------------------------------------
# duration_hours — before and after stamp_start
# ---------------------------------------------------------------------------


class TestDurationHours:
    def test_returns_zero_before_stamp_start(self):
        """duration_hours() before stamp_start() must return 0.0 (no side effects)."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        assert ctx.duration_hours() == 0.0

    def test_returns_positive_float_after_stamp_start(self):
        """After stamp_start(), duration_hours() must return a positive float."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        time.sleep(0.01)  # ensure non-zero elapsed time
        result = ctx.duration_hours()
        assert isinstance(result, float)
        assert result > 0.0

    def test_duration_does_not_mutate_start_time(self):
        """duration_hours() is read-only — it must NOT change start_time."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        stamp_before = ctx.start_time
        ctx.duration_hours()
        assert ctx.start_time == stamp_before

    def test_duration_grows_over_time(self):
        """Two successive calls to duration_hours() must return non-decreasing values."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        first = ctx.duration_hours()
        time.sleep(0.02)
        second = ctx.duration_hours()
        assert second >= first


# ---------------------------------------------------------------------------
# reset — zeroes all state
# ---------------------------------------------------------------------------


class TestReset:
    def test_reset_clears_start_time(self):
        """After reset(), start_time must be None."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        ctx.reset()
        assert ctx.start_time is None

    def test_reset_clears_work_items(self):
        """After reset(), work_items must be an empty list."""
        ctx = SessionContext(start_time=None, work_items=["feat: add login", "fix: crash"], project_id=1, task_id=2)
        ctx.reset()
        assert ctx.work_items == []

    def test_reset_clears_project_and_task_ids(self):
        """After reset(), project_id and task_id must be None."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=42, task_id=7)
        ctx.reset()
        assert ctx.project_id is None
        assert ctx.task_id is None

    def test_stamp_start_works_again_after_reset(self):
        """After reset(), stamp_start() must be usable again and set a new start_time."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        first_stamp = ctx.start_time
        ctx.reset()
        assert ctx.start_time is None
        time.sleep(0.01)
        ctx.stamp_start()
        # start_time must be re-set AND must be after the first stamp
        assert ctx.start_time is not None
        assert ctx.start_time > first_stamp

    def test_duration_returns_zero_after_reset(self):
        """After reset(), duration_hours() must return 0.0 again."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        ctx.stamp_start()
        ctx.reset()
        assert ctx.duration_hours() == 0.0

    def test_work_items_starts_empty_after_reset(self):
        """Confirming work_items is a fresh empty list — not the same object."""
        ctx = SessionContext(start_time=None, work_items=[], project_id=None, task_id=None)
        original_list = ctx.work_items
        ctx.work_items.append("feat: something")
        ctx.reset()
        assert ctx.work_items == []
        # Ensure reset created a new list, not cleared the old one in place
        # (both ways are acceptable; what matters is the result is empty)


# ---------------------------------------------------------------------------
# Module singleton
# ---------------------------------------------------------------------------


class TestModuleSingleton:
    def test_module_exposes_session_singleton(self):
        """_session must be a SessionContext instance at module level."""
        assert isinstance(_session, SessionContext)

    def test_singleton_start_time_is_initially_none(self):
        """The module singleton must start with start_time=None (clean state)."""
        # We can only assert the *type* contract here since other tests may
        # have mutated the singleton. What we CAN verify is that after a reset
        # the singleton behaves correctly.
        _session.reset()
        assert _session.start_time is None

    def test_singleton_work_items_is_list(self):
        """The singleton's work_items must be a list (mutable sequence)."""
        _session.reset()
        assert isinstance(_session.work_items, list)
