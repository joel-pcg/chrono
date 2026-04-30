"""Tests for chrono MCP server tools.

TDD RED phase: all tests reference src/chrono/server.py which does not exist yet.

Design contract (design.md + spec):
    FastMCP instance with six @mcp.tool() decorated async functions.
    Module-level _client: OdooClient | None — injectable for testing.
    Imports _session from chrono.session (module singleton).

Tool signatures:
    async def get_projects() -> list[dict]
    async def get_tasks(project_id: int) -> list[dict]
    async def create_task(project_id: int, name: str) -> dict
    async def log_hours(project_id: int, task_id: int, hours: float, description: str) -> dict
    async def close_session(project_id: int, task_id: int, description: str, hours_override: float | None = None) -> dict
    async def log_from_branch(project_id: int, task_id: int, since_hours: int = 24) -> dict

Seams:
    - chrono.server._client    — replaced with AsyncMock(spec=OdooClient) in tests
    - chrono.server._session   — mutated/reset per test via autouse fixture
    - chrono.server.git        — patched so git.Repo() returns a fake repo with fake commits

log_from_branch hours allocation:
    1.0h per ConceptualEntry (flat, deterministic)
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import chrono.server as server_module
from chrono.errors import NoRepoError
from chrono.grouper import Commit, ConceptualEntry
from chrono.odoo import OdooClient
from chrono.session import SessionContext


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_mock_client() -> AsyncMock:
    """Return an AsyncMock with OdooClient spec."""
    return AsyncMock(spec=OdooClient)


@pytest.fixture(autouse=True)
def reset_server_state():
    """Reset module-level state before every test.

    - Replace _client with a fresh mock (avoids pollution from other tests).
    - Reset _session to clean state.
    Any test that needs a custom client overrides server_module._client after this.
    """
    mock_client = _make_mock_client()
    original_client = server_module._client
    server_module._client = mock_client

    server_module._session.reset()

    yield mock_client  # tests receive the pre-wired mock

    # Restore
    server_module._client = original_client
    server_module._session.reset()


# ---------------------------------------------------------------------------
# 1. get_projects — returns project list from OdooClient
# ---------------------------------------------------------------------------


class TestGetProjects:
    async def test_returns_project_list_from_client(self, reset_server_state):
        """get_projects() must delegate to OdooClient.list_projects() and return the list."""
        mock_client = reset_server_state
        projects = [{"id": 1, "name": "Alpha"}, {"id": 2, "name": "Beta"}]
        mock_client.list_projects.return_value = projects

        result = await server_module.get_projects()

        mock_client.list_projects.assert_called_once()
        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[0]["name"] == "Alpha"

    async def test_returns_empty_list_when_no_projects(self, reset_server_state):
        """get_projects() must return [] when OdooClient returns an empty list."""
        mock_client = reset_server_state
        mock_client.list_projects.return_value = []

        result = await server_module.get_projects()

        assert result == []


# ---------------------------------------------------------------------------
# 2. get_tasks — returns task list for a given project_id
# ---------------------------------------------------------------------------


class TestGetTasks:
    async def test_returns_task_list_for_project(self, reset_server_state):
        """get_tasks(project_id) must call OdooClient.list_tasks(project_id) and return tasks."""
        mock_client = reset_server_state
        tasks = [{"id": 10, "name": "Task A"}, {"id": 11, "name": "Task B"}]
        mock_client.list_tasks.return_value = tasks

        result = await server_module.get_tasks(project_id=5)

        mock_client.list_tasks.assert_called_once_with(5)
        assert len(result) == 2
        assert result[0]["id"] == 10

    async def test_passes_project_id_to_client(self, reset_server_state):
        """get_tasks() must forward project_id exactly to OdooClient."""
        mock_client = reset_server_state
        mock_client.list_tasks.return_value = []

        await server_module.get_tasks(project_id=42)

        mock_client.list_tasks.assert_called_once_with(42)


# ---------------------------------------------------------------------------
# 3. create_task — idempotent, delegates to OdooClient
# ---------------------------------------------------------------------------


class TestCreateTask:
    async def test_delegates_to_client_and_returns_task_dict(self, reset_server_state):
        """create_task() must call OdooClient.create_task() and return its result."""
        mock_client = reset_server_state
        task = {"id": 99, "name": "My Task"}
        mock_client.create_task.return_value = task

        result = await server_module.create_task(project_id=5, name="My Task")

        mock_client.create_task.assert_called_once_with(5, "My Task")
        assert result["id"] == 99
        assert result["name"] == "My Task"

    async def test_idempotent_returns_existing_task(self, reset_server_state):
        """Calling create_task() with an existing name returns the existing task (client is idempotent)."""
        mock_client = reset_server_state
        existing = {"id": 77, "name": "Existing Task"}
        mock_client.create_task.return_value = existing

        # Call twice with same args — client handles idempotency
        result1 = await server_module.create_task(project_id=5, name="Existing Task")
        result2 = await server_module.create_task(project_id=5, name="Existing Task")

        assert result1["id"] == result2["id"] == 77


# ---------------------------------------------------------------------------
# 4. log_hours — valid positive hours succeeds
# ---------------------------------------------------------------------------


class TestLogHoursValidHours:
    async def test_valid_hours_calls_create_timesheet_entry(self, reset_server_state):
        """log_hours() with positive hours must call OdooClient.create_timesheet_entry."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 500

        result = await server_module.log_hours(
            project_id=5, task_id=10, hours=1.5, description="some work"
        )

        mock_client.create_timesheet_entry.assert_called_once()
        assert result["status"] == "ok"
        assert result["entry_id"] == 500

    async def test_small_positive_hours_succeeds(self, reset_server_state):
        """log_hours() with hours=0.001 must succeed (positive value, above zero)."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 501

        result = await server_module.log_hours(
            project_id=5, task_id=10, hours=0.001, description="tiny bit of work"
        )

        mock_client.create_timesheet_entry.assert_called_once()
        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# 5. log_hours — zero hours → validation error BEFORE Odoo call
# ---------------------------------------------------------------------------


class TestLogHoursZeroHours:
    async def test_zero_hours_raises_before_odoo_call(self, reset_server_state):
        """log_hours() with hours=0 must raise ValueError without calling OdooClient."""
        mock_client = reset_server_state

        with pytest.raises(ValueError, match="hours"):
            await server_module.log_hours(
                project_id=5, task_id=10, hours=0, description="nothing"
            )

        mock_client.create_timesheet_entry.assert_not_called()


# ---------------------------------------------------------------------------
# 6. log_hours — negative hours → validation error BEFORE Odoo call
# ---------------------------------------------------------------------------


class TestLogHoursNegativeHours:
    async def test_negative_hours_raises_before_odoo_call(self, reset_server_state):
        """log_hours() with hours=-1.0 must raise ValueError without calling OdooClient."""
        mock_client = reset_server_state

        with pytest.raises(ValueError, match="hours"):
            await server_module.log_hours(
                project_id=5, task_id=10, hours=-1.0, description="negative"
            )

        mock_client.create_timesheet_entry.assert_not_called()


# ---------------------------------------------------------------------------
# 7. close_session — happy path logs hours and resets session
# ---------------------------------------------------------------------------


class TestCloseSessionHappyPath:
    async def test_happy_path_logs_hours_and_resets_session(self, reset_server_state):
        """close_session() must read duration from _session, log it, then reset session."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 600

        # Stamp a session start 2 hours ago
        server_module._session.start_time = datetime.now(UTC) - timedelta(hours=2)

        result = await server_module.close_session(
            project_id=5, task_id=10, description="end of session"
        )

        # Odoo was called
        mock_client.create_timesheet_entry.assert_called_once()
        # Session was reset
        assert server_module._session.start_time is None
        # Result contains expected fields
        assert result["status"] == "ok"
        assert "logged_hours" in result


# ---------------------------------------------------------------------------
# 8. close_session — hours_override uses override value
# ---------------------------------------------------------------------------


class TestCloseSessionWithOverride:
    async def test_hours_override_used_instead_of_detected_duration(self, reset_server_state):
        """close_session() with hours_override must log the override, not detected duration."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 601

        # Session started 3 hours ago, but we override to 1.5
        server_module._session.start_time = datetime.now(UTC) - timedelta(hours=3)

        result = await server_module.close_session(
            project_id=5, task_id=10, description="end of session", hours_override=1.5
        )

        # Inspect the call — hours passed to create_timesheet_entry must be 1.5
        call_kwargs = mock_client.create_timesheet_entry.call_args
        # hours is the 3rd positional arg or 'hours' keyword
        called_hours = (
            call_kwargs.kwargs.get("hours")
            or call_kwargs.args[2]
        )
        assert called_hours == 1.5
        assert result["logged_hours"] == 1.5


# ---------------------------------------------------------------------------
# 9. close_session — no active session → error, no Odoo call
# ---------------------------------------------------------------------------


class TestCloseSessionNoActiveSession:
    async def test_no_active_session_returns_error(self, reset_server_state):
        """close_session() with start_time=None must return error without calling Odoo."""
        mock_client = reset_server_state
        # _session is already reset (start_time=None) by the autouse fixture

        result = await server_module.close_session(
            project_id=5, task_id=10, description="nothing"
        )

        mock_client.create_timesheet_entry.assert_not_called()
        assert result["status"] == "error"
        assert "no active session" in result["message"].lower()


# ---------------------------------------------------------------------------
# 10. log_from_branch — conventional commits grouped and logged
# ---------------------------------------------------------------------------


class TestLogFromBranchConventional:
    async def test_conventional_commits_grouped_and_logged(self, reset_server_state):
        """log_from_branch() must group conventional commits and log one entry per ConceptualEntry."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 700

        # Build fake git commits (recent enough to pass since_hours=24 filter)
        fake_commit_feat = MagicMock()
        fake_commit_feat.message = "feat: add login page"
        fake_commit_feat.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_commit_fix = MagicMock()
        fake_commit_fix.message = "fix: button crash"
        fake_commit_fix.committed_datetime = datetime.now(UTC) - timedelta(hours=2)

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit_feat, fake_commit_fix]

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.log_from_branch(project_id=5, task_id=10)

        # feat → "feature work", fix → "improvements" = 2 ConceptualEntries
        assert mock_client.create_timesheet_entry.call_count == 2
        assert result["status"] == "ok"
        assert result["entries_logged"] == 2

    async def test_each_entry_logs_one_hour_flat(self, reset_server_state):
        """Each ConceptualEntry from log_from_branch must log 1.0h (flat allocation)."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 701

        fake_commit = MagicMock()
        fake_commit.message = "feat: new feature"
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            await server_module.log_from_branch(project_id=5, task_id=10)

        call_args = mock_client.create_timesheet_entry.call_args
        called_hours = call_args.kwargs.get("hours") or call_args.args[2]
        assert called_hours == 1.0


# ---------------------------------------------------------------------------
# 10b. log_from_branch — since_hours filter excludes older commits
# ---------------------------------------------------------------------------


class TestLogFromBranchSinceFilter:
    async def test_commits_outside_window_are_excluded(self, reset_server_state):
        """log_from_branch() must only process commits within the since_hours window.

        Setup: 3 commits total — 2 within 24h window, 1 at 30h ago (outside).
        Assert: only 2 entries are logged, not 3.
        """
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 703

        inside_1 = MagicMock()
        inside_1.message = "feat: feature one"
        inside_1.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        inside_2 = MagicMock()
        inside_2.message = "fix: bug fix"
        inside_2.committed_datetime = datetime.now(UTC) - timedelta(hours=23)

        outside = MagicMock()
        outside.message = "chore: old maintenance"
        outside.committed_datetime = datetime.now(UTC) - timedelta(hours=30)  # outside 24h

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [inside_1, inside_2, outside]

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.log_from_branch(project_id=5, task_id=10, since_hours=24)

        # feat → "feature work" (1 entry), fix → "improvements" (1 entry)
        # chore outside window → excluded
        assert mock_client.create_timesheet_entry.call_count == 2
        assert result["commits_processed"] == 2  # only 2 commits passed the filter
        assert result["entries_logged"] == 2


# ---------------------------------------------------------------------------
# 11. log_from_branch — non-conventional commits pass through with warning
# ---------------------------------------------------------------------------


class TestLogFromBranchNonConventional:
    async def test_non_conventional_commits_pass_through_with_warning(self, reset_server_state):
        """Non-conventional commits must be included with a warning in the result."""
        mock_client = reset_server_state
        mock_client.create_timesheet_entry.return_value = 702

        fake_commit = MagicMock()
        fake_commit.message = "WIP: random thing without conventional prefix"
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.log_from_branch(project_id=5, task_id=10)

        # Still logged — passthrough, not aborted
        assert mock_client.create_timesheet_entry.call_count == 1
        assert result["status"] == "ok"
        assert result["warnings"] > 0


# ---------------------------------------------------------------------------
# 12. log_from_branch — non-repo cwd raises NoRepoError
# ---------------------------------------------------------------------------


class TestLogFromBranchNotARepo:
    async def test_non_repo_cwd_raises_no_repo_error(self, reset_server_state):
        """log_from_branch() in a non-git directory must raise NoRepoError."""
        with patch("chrono.server.git") as mock_git:
            mock_git.InvalidGitRepositoryError = RuntimeError
            mock_git.Repo.side_effect = RuntimeError("Not a git repo")

            with pytest.raises(NoRepoError):
                await server_module.log_from_branch(project_id=5, task_id=10)
