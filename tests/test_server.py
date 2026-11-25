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
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

import chrono.server as server_module
from chrono.errors import AuthError, NoRepoError, OdooError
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


# ---------------------------------------------------------------------------
# 13. suggest_task_from_branch — happy path (informative branch, matching task)
# ---------------------------------------------------------------------------


class TestSuggestTaskFromBranchHappyPath:
    async def test_informative_branch_returns_ok_with_high_confidence(
        self, reset_server_state
    ):
        """suggest_task_from_branch() with an informative branch and a matching task
        must return status 'ok', first candidate 'confidence: high', and ≤3 candidates.
        """
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {
                "id": 42,
                "name": "Chrono MCP Server",
                "project_id": 1,
                "project_name": "Chrono",
            }
        ]

        fake_commit = MagicMock()
        # Use a subject that tokenizes cleanly — no conventional prefix colon noise
        fake_commit.message = "chrono mcp server implementation"
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_branch = MagicMock()
        fake_branch.name = "feat/chrono-mcp-server"

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "ok"
        assert len(result["candidates"]) <= 3
        assert result["candidates"][0]["confidence"] == "high"
        assert result["candidates"][0]["task_id"] == 42
        assert result["branch"] == "feat/chrono-mcp-server"
        assert result["commit_count"] >= 1

    async def test_multiple_tasks_capped_at_three_candidates(
        self, reset_server_state
    ):
        """suggest_task_from_branch() with 5 tasks must return at most 3 candidates."""
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": i, "name": f"Task {i}", "project_id": 1, "project_name": "P"}
            for i in range(1, 6)  # 5 tasks
        ]

        fake_branch = MagicMock()
        fake_branch.name = "feat/task-one"

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = []
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        # When query IS informative, capped at 3 (matcher default top_n=3)
        assert len(result["candidates"]) <= 3


# ---------------------------------------------------------------------------
# 14. suggest_task_from_branch — detached HEAD
# ---------------------------------------------------------------------------


class TestSuggestTaskFromBranchDetachedHead:
    async def test_detached_head_returns_detached_head_status(
        self, reset_server_state
    ):
        """suggest_task_from_branch() in detached HEAD state must return
        status 'detached_head', branch=None, and not raise an unhandled exception.
        """
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": 1, "name": "Some Task", "project_id": 1, "project_name": "Proj"}
        ]

        fake_commit = MagicMock()
        fake_commit.message = "feat: some work"
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]
        # Simulate detached HEAD — accessing active_branch raises TypeError
        type(fake_repo).active_branch = PropertyMock(side_effect=TypeError)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "detached_head"
        assert result["branch"] is None
        assert "commit_count" in result
        assert "candidates" in result

    async def test_detached_head_still_returns_candidates_from_commit_subjects(
        self, reset_server_state
    ):
        """Detached HEAD proceeds with commit subjects only — candidates must be returned."""
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": 7, "name": "Some Work", "project_id": 1, "project_name": "P"}
        ]

        fake_commit = MagicMock()
        fake_commit.message = "some work in progress"
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]
        type(fake_repo).active_branch = PropertyMock(side_effect=TypeError)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "detached_head"
        assert result["branch"] is None
        # Candidates are populated — ranking used commit subjects
        assert len(result["candidates"]) >= 1


# ---------------------------------------------------------------------------
# 15. suggest_task_from_branch — opaque branch (branch_not_informative)
# ---------------------------------------------------------------------------


class TestSuggestTaskFromBranchNotInformative:
    async def test_opaque_branch_and_non_informative_commits_returns_branch_not_informative(
        self, reset_server_state
    ):
        """suggest_task_from_branch() with branch 'main' and commits that produce
        zero informative tokens after normalization must return status 'branch_not_informative'.
        """
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": 1, "name": "Some Task", "project_id": 1, "project_name": "Proj"}
        ]

        # Commit subject that produces zero meaningful tokens after normalization
        # Empty message → _tokenize("") returns frozenset()
        fake_commit = MagicMock()
        fake_commit.message = ""
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_branch = MagicMock()
        fake_branch.name = "main"  # stopword → zero branch tokens

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "branch_not_informative"
        assert result["branch"] == "main"

    async def test_informative_branch_with_same_setup_returns_ok(
        self, reset_server_state
    ):
        """An informative branch (non-stopword, non-empty tokens) returns 'ok', not 'branch_not_informative'."""
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": 1, "name": "Some Task", "project_id": 1, "project_name": "Proj"}
        ]

        fake_commit = MagicMock()
        fake_commit.message = ""
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_branch = MagicMock()
        fake_branch.name = "feat/some-real-feature"  # informative tokens: some, real, feature

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# 16. suggest_task_from_branch — no tasks in Odoo
# ---------------------------------------------------------------------------


class TestSuggestTaskFromBranchNoTasks:
    async def test_empty_task_list_returns_no_tasks_found(
        self, reset_server_state
    ):
        """suggest_task_from_branch() when list_my_tasks() returns [] must return
        status 'no_tasks_found' and candidates=[].
        """
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = []

        fake_branch = MagicMock()
        fake_branch.name = "feat/some-feature"

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = []
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "no_tasks_found"
        assert result["candidates"] == []

    async def test_no_tasks_returns_commit_count_in_response(
        self, reset_server_state
    ):
        """Even when no tasks are found, commit_count and branch must be present."""
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = []

        fake_commit = MagicMock()
        fake_commit.message = "some work"
        fake_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        fake_branch = MagicMock()
        fake_branch.name = "feat/some-feature"

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [fake_commit]
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["status"] == "no_tasks_found"
        assert result["commit_count"] == 1
        assert result["branch"] == "feat/some-feature"


# ---------------------------------------------------------------------------
# 17. suggest_task_from_branch — since_hours recency filter
# ---------------------------------------------------------------------------


class TestSuggestTaskFromBranchSinceHours:
    async def test_commits_older_than_since_hours_excluded_from_commit_count(
        self, reset_server_state
    ):
        """suggest_task_from_branch() with since_hours=1 must exclude commits
        older than 1 hour from commit_count.
        """
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": 5, "name": "My Feature", "project_id": 2, "project_name": "P"}
        ]

        # Within window (30 min ago)
        recent_commit = MagicMock()
        recent_commit.message = "feat: recent work"
        recent_commit.committed_datetime = datetime.now(UTC) - timedelta(minutes=30)

        # Outside window (2 hours ago, but since_hours=1)
        old_commit = MagicMock()
        old_commit.message = "feat: old work"
        old_commit.committed_datetime = datetime.now(UTC) - timedelta(hours=2)

        fake_branch = MagicMock()
        fake_branch.name = "feat/my-feature"

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [recent_commit, old_commit]
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=1)

        # Only the recent commit is within the 1-hour window
        assert result["commit_count"] == 1

    async def test_all_commits_within_window_all_counted(
        self, reset_server_state
    ):
        """Commits within the window are all counted in commit_count."""
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [
            {"id": 5, "name": "My Feature", "project_id": 2, "project_name": "P"}
        ]

        # Both within 24-hour window
        c1 = MagicMock()
        c1.message = "work item one"
        c1.committed_datetime = datetime.now(UTC) - timedelta(hours=1)

        c2 = MagicMock()
        c2.message = "work item two"
        c2.committed_datetime = datetime.now(UTC) - timedelta(hours=23)

        fake_branch = MagicMock()
        fake_branch.name = "feat/my-feature"

        fake_repo = MagicMock()
        fake_repo.iter_commits.return_value = [c1, c2]
        type(fake_repo).active_branch = PropertyMock(return_value=fake_branch)

        with patch("chrono.server.git") as mock_git:
            mock_git.Repo.return_value = fake_repo
            mock_git.InvalidGitRepositoryError = Exception

            result = await server_module.suggest_task_from_branch(since_hours=24)

        assert result["commit_count"] == 2


# ---------------------------------------------------------------------------
# 18. log_from_branch — asymmetric input: project_id only
# ---------------------------------------------------------------------------


class TestLogFromBranchAsymmetricProjectIdOnly:
    async def test_project_id_only_returns_error_dict(self, reset_server_state):
        """log_from_branch(project_id=1) with no task_id must return a status:error dict."""
        result = await server_module.log_from_branch(project_id=1)

        assert result["status"] == "error"
        assert "project_id" in result["message"].lower() or "both" in result["message"].lower()

    async def test_project_id_only_makes_zero_odoo_calls(self, reset_server_state):
        """log_from_branch(project_id=1) must not call any Odoo method."""
        mock_client = reset_server_state

        await server_module.log_from_branch(project_id=1)

        mock_client.create_timesheet_entry.assert_not_called()
        mock_client.list_my_tasks.assert_not_called()


# ---------------------------------------------------------------------------
# 19. log_from_branch — asymmetric input: task_id only
# ---------------------------------------------------------------------------


class TestLogFromBranchAsymmetricTaskIdOnly:
    async def test_task_id_only_returns_error_dict(self, reset_server_state):
        """log_from_branch(task_id=2) with no project_id must return a status:error dict."""
        result = await server_module.log_from_branch(task_id=2)

        assert result["status"] == "error"
        assert "task_id" in result["message"].lower() or "both" in result["message"].lower()

    async def test_task_id_only_makes_zero_odoo_calls(self, reset_server_state):
        """log_from_branch(task_id=2) must not call any Odoo method."""
        mock_client = reset_server_state

        await server_module.log_from_branch(task_id=2)

        mock_client.create_timesheet_entry.assert_not_called()
        mock_client.list_my_tasks.assert_not_called()


# ---------------------------------------------------------------------------
# 20. log_from_branch — both-None path: helper returns ok → needs_confirmation
# ---------------------------------------------------------------------------


class TestLogFromBranchBothNoneOkRemapped:
    async def test_both_none_ok_remapped_to_needs_confirmation(self, reset_server_state):
        """log_from_branch() with no IDs: helper ok → needs_confirmation with candidates."""
        suggest_result = {
            "status": "ok",
            "branch": "feat/auto-suggest",
            "commit_count": 3,
            "candidates": [
                {
                    "task_id": 42,
                    "task_name": "MCP Server",
                    "project_id": 1,
                    "project_name": "Chrono",
                    "score": 0.9,
                    "confidence": "high",
                }
            ],
        }

        with patch(
            "chrono.server._suggest_from_branch",
            new_callable=AsyncMock,
            return_value=suggest_result,
        ):
            result = await server_module.log_from_branch()

        assert result["status"] == "needs_confirmation"
        assert len(result["candidates"]) == 1
        assert result["candidates"][0]["task_id"] == 42

    async def test_both_none_no_odoo_write_calls(self, reset_server_state):
        """log_from_branch() in suggest mode must not call create_timesheet_entry."""
        mock_client = reset_server_state

        suggest_result = {
            "status": "ok",
            "branch": "feat/x",
            "commit_count": 1,
            "candidates": [
                {
                    "task_id": 7,
                    "task_name": "T",
                    "project_id": 1,
                    "project_name": "P",
                    "score": 0.8,
                    "confidence": "medium",
                }
            ],
        }

        with patch(
            "chrono.server._suggest_from_branch",
            new_callable=AsyncMock,
            return_value=suggest_result,
        ):
            await server_module.log_from_branch()

        mock_client.create_timesheet_entry.assert_not_called()


# ---------------------------------------------------------------------------
# 21. log_from_branch — both-None path: non-ok statuses propagated verbatim
# ---------------------------------------------------------------------------


class TestLogFromBranchBothNoneStatusPropagation:
    @pytest.mark.parametrize(
        "propagated_status",
        ["detached_head", "branch_not_informative", "no_tasks_found"],
    )
    async def test_non_ok_status_propagated_verbatim(
        self, reset_server_state, propagated_status
    ):
        """log_from_branch() in suggest mode must pass through non-ok statuses unchanged."""
        suggest_result = {
            "status": propagated_status,
            "branch": None,
            "commit_count": 0,
            "candidates": [],
        }

        with patch(
            "chrono.server._suggest_from_branch",
            new_callable=AsyncMock,
            return_value=suggest_result,
        ):
            result = await server_module.log_from_branch()

        assert result["status"] == propagated_status

    @pytest.mark.parametrize(
        "propagated_status",
        ["detached_head", "branch_not_informative", "no_tasks_found"],
    )
    async def test_non_ok_status_no_odoo_write_calls(
        self, reset_server_state, propagated_status
    ):
        """Non-ok suggest statuses: no Odoo write calls occur."""
        mock_client = reset_server_state

        suggest_result = {
            "status": propagated_status,
            "branch": None,
            "commit_count": 0,
            "candidates": [],
        }

        with patch(
            "chrono.server._suggest_from_branch",
            new_callable=AsyncMock,
            return_value=suggest_result,
        ):
            await server_module.log_from_branch()

        mock_client.create_timesheet_entry.assert_not_called()


# ---------------------------------------------------------------------------
# 22. log_from_branch — both-None path calls _suggest_from_branch once with correct since_hours
# ---------------------------------------------------------------------------


class TestLogFromBranchCallsHelperOnce:
    async def test_calls_suggest_helper_exactly_once_with_since_hours(
        self, reset_server_state
    ):
        """log_from_branch(since_hours=48) in suggest mode must call _suggest_from_branch(48) once."""
        suggest_result = {
            "status": "ok",
            "branch": "feat/x",
            "commit_count": 0,
            "candidates": [],
        }

        with patch(
            "chrono.server._suggest_from_branch",
            new_callable=AsyncMock,
            return_value=suggest_result,
        ) as mock_helper:
            await server_module.log_from_branch(since_hours=48)

        mock_helper.assert_called_once_with(48)


# ---------------------------------------------------------------------------
# 23. log_from_branch — MCP schema: project_id and task_id are nullable
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# update_task_description — MCP tool delegation + envelope
# ---------------------------------------------------------------------------


class TestUpdateTaskDescription:
    async def test_ok_envelope_on_success(self, reset_server_state):
        """update_task_description() must delegate to client and return ok envelope."""
        mock_client = reset_server_state
        mock_client.update_task_description.return_value = True

        result = await server_module.update_task_description(task_id=10, description="x")

        mock_client.update_task_description.assert_called_once_with(10, "x")
        assert result == {"status": "ok", "task_id": 10}

    async def test_not_found_envelope_when_client_returns_false(self, reset_server_state):
        """update_task_description() must return not_found envelope when client returns False."""
        mock_client = reset_server_state
        mock_client.update_task_description.return_value = False

        result = await server_module.update_task_description(task_id=999, description="some text")

        assert result == {"status": "not_found", "task_id": 999}

    async def test_empty_description_delegates(self, reset_server_state):
        """update_task_description() with description="" must delegate and return ok (no server-side rejection)."""
        mock_client = reset_server_state
        mock_client.update_task_description.return_value = True

        result = await server_module.update_task_description(task_id=10, description="")

        mock_client.update_task_description.assert_called_once_with(10, "")
        assert result["status"] == "ok"


class TestLogFromBranchSchema:
    async def test_project_id_and_task_id_nullable_in_mcp_schema(self):
        """log_from_branch inputSchema must allow null for project_id and task_id.

        FastMCP (async list_tools) emits anyOf:[integer, null] for int | None = None params.
        """
        from chrono.server import mcp

        tools = await mcp.list_tools()
        log_tool = next((t for t in tools if t.name == "log_from_branch"), None)

        assert log_tool is not None, "log_from_branch must be registered as an MCP tool"

        schema = log_tool.inputSchema
        props = schema.get("properties", {})

        # project_id must be nullable
        pid_schema = props.get("project_id", {})
        pid_types = [entry.get("type") for entry in pid_schema.get("anyOf", [])]
        assert "null" in pid_types, (
            f"project_id must allow null; got anyOf={pid_schema.get('anyOf')}"
        )

        # task_id must be nullable
        tid_schema = props.get("task_id", {})
        tid_types = [entry.get("type") for entry in tid_schema.get("anyOf", [])]
        assert "null" in tid_types, (
            f"task_id must allow null; got anyOf={tid_schema.get('anyOf')}"
        )


# ---------------------------------------------------------------------------
# get_subtasks — hierarchy tool
# ---------------------------------------------------------------------------


class TestGetSubtasks:
    async def test_ok_envelope_with_hierarchy(self, reset_server_state):
        """get_subtasks() must delegate to client and wrap result in ok envelope."""
        mock_client = reset_server_state
        mock_client.get_subtasks.return_value = {
            "task_id": 10,
            "parent_id": 5,
            "parent_name": "Parent Task",
            "subtasks": [{"id": 20, "name": "Child A", "stage": "To Do"}],
        }

        result = await server_module.get_subtasks(task_id=10)

        mock_client.get_subtasks.assert_called_once_with(10)
        assert result["status"] == "ok"
        assert result["task_id"] == 10
        assert result["parent_id"] == 5
        assert result["parent_name"] == "Parent Task"
        assert len(result["subtasks"]) == 1

    async def test_not_found_envelope_when_client_returns_empty(self, reset_server_state):
        """get_subtasks() must return not_found envelope when client returns {}."""
        mock_client = reset_server_state
        mock_client.get_subtasks.return_value = {}

        result = await server_module.get_subtasks(task_id=999)

        assert result == {"status": "not_found", "task_id": 999}

    async def test_ok_envelope_no_parent_no_children(self, reset_server_state):
        """get_subtasks() with a root task with no children must return ok with empty subtasks."""
        mock_client = reset_server_state
        mock_client.get_subtasks.return_value = {
            "task_id": 10,
            "parent_id": None,
            "parent_name": None,
            "subtasks": [],
        }

        result = await server_module.get_subtasks(task_id=10)

        assert result["status"] == "ok"
        assert result["parent_id"] is None
        assert result["subtasks"] == []


# ---------------------------------------------------------------------------
# set_parent_task — reparenting tool
# ---------------------------------------------------------------------------


class TestSetParentTask:
    async def test_ok_envelope_on_success(self, reset_server_state):
        """set_parent_task() must delegate to client and return ok envelope."""
        mock_client = reset_server_state
        mock_client.set_parent_task.return_value = True

        result = await server_module.set_parent_task(task_id=10, parent_id=5)

        mock_client.set_parent_task.assert_called_once_with(10, 5)
        assert result == {"status": "ok", "task_id": 10}

    async def test_not_found_envelope_when_client_returns_false(self, reset_server_state):
        """set_parent_task() must return not_found envelope when client returns False."""
        mock_client = reset_server_state
        mock_client.set_parent_task.return_value = False

        result = await server_module.set_parent_task(task_id=999, parent_id=5)

        assert result == {"status": "not_found", "task_id": 999}

    async def test_clear_parent_passes_none_to_client(self, reset_server_state):
        """set_parent_task() with no parent_id must pass None to client (clears parent)."""
        mock_client = reset_server_state
        mock_client.set_parent_task.return_value = True

        result = await server_module.set_parent_task(task_id=10)

        mock_client.set_parent_task.assert_called_once_with(10, None)
        assert result == {"status": "ok", "task_id": 10}


# ---------------------------------------------------------------------------
# delete_task — deletion tool with subtask guard
# ---------------------------------------------------------------------------


class TestDeleteTask:
    async def test_deleted_status_passthrough(self, reset_server_state):
        """delete_task() must delegate and pass through deleted status dict."""
        mock_client = reset_server_state
        mock_client.delete_task.return_value = {"status": "deleted", "task_id": 10}

        result = await server_module.delete_task(task_id=10)

        mock_client.delete_task.assert_called_once_with(10, False)
        assert result == {"status": "deleted", "task_id": 10}

    async def test_not_found_status_passthrough(self, reset_server_state):
        """delete_task() must pass through not_found dict from client."""
        mock_client = reset_server_state
        mock_client.delete_task.return_value = {"status": "not_found", "task_id": 999}

        result = await server_module.delete_task(task_id=999)

        assert result == {"status": "not_found", "task_id": 999}

    async def test_has_subtasks_status_passthrough(self, reset_server_state):
        """delete_task() must pass through has_subtasks guard dict from client."""
        mock_client = reset_server_state
        mock_client.delete_task.return_value = {
            "status": "has_subtasks",
            "child_count": 3,
            "child_ids": [20, 21, 22],
        }

        result = await server_module.delete_task(task_id=10)

        assert result["status"] == "has_subtasks"
        assert result["child_count"] == 3

    async def test_cascade_true_is_forwarded_to_client(self, reset_server_state):
        """delete_task(cascade=True) must pass cascade=True to the client method."""
        mock_client = reset_server_state
        mock_client.delete_task.return_value = {"status": "deleted", "task_id": 10}

        await server_module.delete_task(task_id=10, cascade=True)

        mock_client.delete_task.assert_called_once_with(10, True)


# ---------------------------------------------------------------------------
# update_task_stage — stage move tool
# ---------------------------------------------------------------------------


class TestUpdateTaskStage:
    async def test_ok_status_passthrough(self, reset_server_state):
        """update_task_stage() must delegate to client and pass through ok dict."""
        mock_client = reset_server_state
        mock_client.update_task_stage.return_value = {
            "status": "ok",
            "task_id": 10,
            "stage": "Code Review",
        }

        result = await server_module.update_task_stage(task_id=10, stage="Code Review")

        mock_client.update_task_stage.assert_called_once_with(10, "Code Review")
        assert result == {"status": "ok", "task_id": 10, "stage": "Code Review"}

    async def test_stage_not_found_passthrough(self, reset_server_state):
        """update_task_stage() must pass through stage_not_found dict from client."""
        mock_client = reset_server_state
        mock_client.update_task_stage.return_value = {
            "status": "stage_not_found",
            "stage": "Bogus Stage",
        }

        result = await server_module.update_task_stage(task_id=10, stage="Bogus Stage")

        assert result == {"status": "stage_not_found", "stage": "Bogus Stage"}

    async def test_task_not_found_passthrough(self, reset_server_state):
        """update_task_stage() must pass through not_found dict from client."""
        mock_client = reset_server_state
        mock_client.update_task_stage.return_value = {
            "status": "not_found",
            "task_id": 999,
        }

        result = await server_module.update_task_stage(task_id=999, stage="To Do")

        assert result == {"status": "not_found", "task_id": 999}

    async def test_stage_forwarded_exactly_to_client(self, reset_server_state):
        """update_task_stage() must forward stage string unchanged to client."""
        mock_client = reset_server_state
        mock_client.update_task_stage.return_value = {"status": "ok", "task_id": 5, "stage": "Delivery"}

        await server_module.update_task_stage(task_id=5, stage="Delivery")

        mock_client.update_task_stage.assert_called_once_with(5, "Delivery")


# ---------------------------------------------------------------------------
# Odoo error surfacing — OdooError / AuthError become {"status": "error", ...}
# instead of propagating with an empty message through FastMCP.
# ---------------------------------------------------------------------------


class TestOdooErrorsSurfacedAsDict:
    async def test_create_task_odoo_error_returns_error_dict(self, reset_server_state):
        """OdooError from the client must become a structured error dict, not propagate."""
        mock_client = reset_server_state
        mock_client.create_task.side_effect = OdooError("Access Denied")

        result = await server_module.create_task(project_id=690, name="Nueva task")

        assert result["status"] == "error"
        assert result["message"] == "Access Denied"
        assert result["error_type"] == "OdooError"

    async def test_get_projects_auth_error_returns_error_dict(self, reset_server_state):
        """AuthError must be surfaced as a structured error dict with its message."""
        mock_client = reset_server_state
        mock_client.list_projects.side_effect = AuthError("Session expired")

        result = await server_module.get_projects()

        assert result["status"] == "error"
        assert result["message"] == "Session expired"
        assert result["error_type"] == "AuthError"

    async def test_log_hours_still_raises_value_error(self, reset_server_state):
        """Usage guards (ValueError) MUST still propagate — they are not Odoo errors."""
        with pytest.raises(ValueError, match="hours"):
            await server_module.log_hours(
                project_id=1, task_id=2, hours=0, description="x"
            )

    async def test_log_from_branch_still_raises_no_repo_error(self, reset_server_state):
        """NoRepoError MUST still propagate — it is a usage/environment error."""
        mock_client = reset_server_state
        mock_client.list_my_tasks.return_value = [{"id": 1, "name": "t", "project_id": 1, "project_name": "p"}]
        with patch.object(server_module.git, "Repo") as mock_repo:
            mock_repo.side_effect = server_module.git.InvalidGitRepositoryError("nope")
            with pytest.raises(NoRepoError):
                await server_module.log_from_branch(project_id=1, task_id=2)


# ---------------------------------------------------------------------------
# get_my_hours_today — today's timesheet entries for the current user
# ---------------------------------------------------------------------------


class TestGetMyHoursToday:
    async def test_returns_ok_status_total_hours_entry_count(self, reset_server_state):
        """get_my_hours_today() must return status ok, correct total_hours, and entry_count."""
        mock_client = reset_server_state
        entries = [
            {
                "id": 101, "date": "2026-06-22", "hours": 1.5,
                "description": "feature work", "employee": "Joel German",
                "task_id": "Build parser", "task_id_num": 10,
                "project": "Project Alpha", "project_id_num": 5,
            },
            {
                "id": 102, "date": "2026-06-22", "hours": 2.0,
                "description": "wrote tests", "employee": "Joel German",
                "task_id": "Write docs", "task_id_num": 11,
                "project": "Project Alpha", "project_id_num": 5,
            },
        ]
        mock_client.list_my_hours_today.return_value = entries

        result = await server_module.get_my_hours_today()

        mock_client.list_my_hours_today.assert_called_once()
        assert result["status"] == "ok"
        assert result["total_hours"] == 3.5
        assert result["entry_count"] == 2

    async def test_by_task_breakdown_sums_per_task(self, reset_server_state):
        """get_my_hours_today() must include a by_task list that sums hours per task."""
        mock_client = reset_server_state
        entries = [
            {
                "id": 101, "date": "2026-06-22", "hours": 1.5,
                "description": "first session", "employee": "Joel German",
                "task_id": "Build parser", "task_id_num": 10,
                "project": "Project Alpha", "project_id_num": 5,
            },
            {
                "id": 102, "date": "2026-06-22", "hours": 0.5,
                "description": "second session", "employee": "Joel German",
                "task_id": "Build parser", "task_id_num": 10,
                "project": "Project Alpha", "project_id_num": 5,
            },
            {
                "id": 103, "date": "2026-06-22", "hours": 2.0,
                "description": "docs work", "employee": "Joel German",
                "task_id": "Write docs", "task_id_num": 11,
                "project": "Project Alpha", "project_id_num": 5,
            },
        ]
        mock_client.list_my_hours_today.return_value = entries

        result = await server_module.get_my_hours_today()

        assert result["status"] == "ok"
        assert result["total_hours"] == 4.0
        by_task = result["by_task"]
        assert isinstance(by_task, list)

        # Build a lookup by task_id_num for easy assertion
        by_task_dict = {row["task_id_num"]: row for row in by_task}
        assert by_task_dict[10]["hours"] == 2.0
        assert by_task_dict[10]["task"] == "Build parser"
        assert by_task_dict[10]["project"] == "Project Alpha"
        assert by_task_dict[11]["hours"] == 2.0
        assert by_task_dict[11]["task"] == "Write docs"

    async def test_entries_list_included_in_result(self, reset_server_state):
        """get_my_hours_today() must include the full entries list in the result."""
        mock_client = reset_server_state
        entries = [
            {
                "id": 101, "date": "2026-06-22", "hours": 1.0,
                "description": "some work", "employee": "Joel German",
                "task_id": "Task A", "task_id_num": 10,
                "project": "Proj", "project_id_num": 5,
            },
        ]
        mock_client.list_my_hours_today.return_value = entries

        result = await server_module.get_my_hours_today()

        assert "entries" in result
        assert len(result["entries"]) == 1
        assert result["entries"][0]["id"] == 101

    async def test_date_field_present_in_result(self, reset_server_state):
        """get_my_hours_today() must include today's ISO date (UTC) in the result.

        The server uses _today_iso() which is datetime.now(UTC).date().isoformat() —
        matching the UTC date, consistent with all other tool date fields.
        """
        from datetime import UTC, datetime
        mock_client = reset_server_state
        mock_client.list_my_hours_today.return_value = []

        result = await server_module.get_my_hours_today()

        assert "date" in result
        assert result["date"] == datetime.now(UTC).date().isoformat()

    async def test_empty_entries_returns_zero_totals(self, reset_server_state):
        """get_my_hours_today() with no entries must return total_hours=0 and empty by_task."""
        mock_client = reset_server_state
        mock_client.list_my_hours_today.return_value = []

        result = await server_module.get_my_hours_today()

        assert result["status"] == "ok"
        assert result["total_hours"] == 0
        assert result["entry_count"] == 0
        assert result["by_task"] == []
