"""Tests for the chrono exception hierarchy.

TDD RED phase: all tests reference src/chrono/errors.py which does not exist yet.
Every assertion exercises real production code — subclass checks are real isinstance
checks against the class hierarchy, and message round-trips verify __str__ plumbing.
"""
import pytest

from chrono.errors import (
    AuthError,
    ChronoError,
    GitError,
    NoCommitsError,
    NoRepoError,
    OdooError,
)


# ---------------------------------------------------------------------------
# ChronoError — base exception
# ---------------------------------------------------------------------------


class TestChronoError:
    def test_is_exception_subclass(self):
        """ChronoError must derive from Python's built-in Exception."""
        assert issubclass(ChronoError, Exception)

    def test_message_roundtrip(self):
        """str(e) must equal the message passed at construction."""
        err = ChronoError("something went wrong")
        assert str(err) == "something went wrong"

    def test_can_be_raised_and_caught_as_exception(self):
        """ChronoError can be raised and caught via the base Exception type."""
        with pytest.raises(Exception):
            raise ChronoError("base error")


# ---------------------------------------------------------------------------
# OdooError — generic Odoo API error
# ---------------------------------------------------------------------------


class TestOdooError:
    def test_is_chrono_error_subclass(self):
        assert issubclass(OdooError, ChronoError)

    def test_message_roundtrip(self):
        err = OdooError("Odoo API returned 500")
        assert str(err) == "Odoo API returned 500"

    def test_can_be_caught_as_chrono_error(self):
        """OdooError must be catchable via ChronoError (Liskov)."""
        with pytest.raises(ChronoError):
            raise OdooError("upstream failure")

    def test_api_key_not_stored_as_attribute(self):
        """OdooError must NOT expose an api_key attribute — spec: key never leaks."""
        err = OdooError("some message")
        assert not hasattr(err, "api_key")


# ---------------------------------------------------------------------------
# AuthError — authentication / credentials failure
# ---------------------------------------------------------------------------


class TestAuthError:
    def test_is_chrono_error_subclass(self):
        assert issubclass(AuthError, ChronoError)

    def test_message_roundtrip(self):
        err = AuthError("Invalid credentials")
        assert str(err) == "Invalid credentials"

    def test_can_be_caught_as_chrono_error(self):
        with pytest.raises(ChronoError):
            raise AuthError("bad token")

    def test_api_key_not_stored_as_attribute(self):
        """AuthError must NOT expose credentials via attributes."""
        err = AuthError("auth failed")
        assert not hasattr(err, "api_key")
        assert not hasattr(err, "password")


# ---------------------------------------------------------------------------
# GitError — git repository / operation failure
# ---------------------------------------------------------------------------


class TestGitError:
    def test_is_chrono_error_subclass(self):
        assert issubclass(GitError, ChronoError)

    def test_message_roundtrip(self):
        err = GitError("Not a git repository: /tmp/norepo")
        assert str(err) == "Not a git repository: /tmp/norepo"

    def test_can_be_caught_as_chrono_error(self):
        with pytest.raises(ChronoError):
            raise GitError("git error")


# ---------------------------------------------------------------------------
# NoCommitsError — no commits found in the date range
# ---------------------------------------------------------------------------


class TestNoCommitsError:
    def test_is_chrono_error_subclass(self):
        assert issubclass(NoCommitsError, ChronoError)

    def test_message_roundtrip(self):
        err = NoCommitsError("No commits found since 2024-01-01")
        assert str(err) == "No commits found since 2024-01-01"

    def test_can_be_caught_as_git_error(self):
        """NoCommitsError is a specific kind of GitError — subclass check."""
        assert issubclass(NoCommitsError, GitError)

    def test_can_be_caught_as_chrono_error(self):
        with pytest.raises(ChronoError):
            raise NoCommitsError("empty range")


# ---------------------------------------------------------------------------
# NoRepoError — cwd is not a git repository
# ---------------------------------------------------------------------------


class TestNoRepoError:
    def test_is_chrono_error_subclass(self):
        assert issubclass(NoRepoError, ChronoError)

    def test_message_roundtrip(self):
        err = NoRepoError("No git repo at /Users/joel/projects/notarepo")
        assert str(err) == "No git repo at /Users/joel/projects/notarepo"

    def test_can_be_caught_as_git_error(self):
        """NoRepoError is a specific kind of GitError."""
        assert issubclass(NoRepoError, GitError)

    def test_can_be_caught_as_chrono_error(self):
        with pytest.raises(ChronoError):
            raise NoRepoError("not a repo")

    def test_path_preserved_in_message(self):
        """The cwd path must survive in the message — spec requires it."""
        path = "/some/path/without/git"
        err = NoRepoError(f"No git repo at {path}")
        assert path in str(err)
