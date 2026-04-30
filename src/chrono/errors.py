"""Exception hierarchy for the chrono MCP server.

All exceptions derive from ChronoError so callers can catch everything with a
single ``except ChronoError`` clause.  The MCP server layer maps each subclass
to a structured tool-error response before surfacing it to the LLM client.

Design rule: credentials (API key, password) MUST NOT appear as attributes on
any exception.  Include only a human-readable ``message`` string.
"""


class ChronoError(Exception):
    """Base exception for all chrono-specific errors.

    Passes *message* straight through to the built-in ``Exception`` so that
    ``str(err)`` returns the original message unchanged.
    """


class OdooError(ChronoError):
    """Raised when the Odoo JSON-RPC API returns an unexpected response."""


class AuthError(ChronoError):
    """Raised when Odoo credentials are invalid or a session has expired.

    Distinct from :class:`OdooError` so callers can decide whether to prompt
    the user for new credentials vs. retrying the same call.
    """


class GitError(ChronoError):
    """Raised when a git repository operation fails."""


class NoCommitsError(GitError):
    """Raised when no commits are found in the requested date range."""


class NoRepoError(GitError):
    """Raised when the current working directory is not inside a git repo."""
