"""Pure commit-clustering logic for the chrono MCP server.

No I/O, no external dependencies — deterministic and trivially testable.

Clustering rules (from design artifact):
  - feat               → "feature work"
  - fix + refactor     → "improvements"
  - chore              → "maintenance"
  - unknown / no type  → passthrough (original message, warning=True)

One ConceptualEntry is emitted per cluster type.  Multiple commits of the
same type are collapsed: their count is summed.  Non-conventional commits
each become their own passthrough entry (no merging).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Commit:
    """Minimal commit representation consumed by :func:`group`.

    Only ``message`` is required — downstream callers (gitpython integration)
    will populate this from ``commit.message``.
    """

    message: str


@dataclass(frozen=True)
class ConceptualEntry:
    """A conceptual unit of work derived from one or more commits.

    Attributes:
        description:  Human-readable description of the cluster
                      (e.g. "feature work") or the original commit message for
                      passthrough entries.
        commit_count: Number of source commits that produced this entry.
        warning:      ``True`` when the source commit(s) did not follow the
                      conventional commit format and passed through unchanged.
    """

    description: str
    commit_count: int
    warning: bool = False


# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

# Conventional commit type → conceptual description
_TYPE_MAP: dict[str, str] = {
    "feat": "feature work",
    "fix": "improvements",
    "refactor": "improvements",
    "chore": "maintenance",
}

# Regex to extract the type from "type(scope): description" or "type: description"
_CONVENTIONAL_RE = re.compile(r"^([a-z]+)(?:\([^)]*\))?!?:\s")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _parse_type(message: str) -> str | None:
    """Return the conventional commit type from *message*, or ``None``."""
    m = _CONVENTIONAL_RE.match(message)
    return m.group(1) if m else None


def group(commits: list[Commit]) -> list[ConceptualEntry]:
    """Cluster *commits* into conceptual entries.

    - Conventional commits with a known type are grouped by their mapped
      description; the commit counts are summed.
    - Non-conventional commits (missing or unrecognised type) each produce
      an individual :class:`ConceptualEntry` with ``warning=True``.

    The function is pure: it has no side effects and always returns the same
    result for the same input.
    """
    if not commits:
        return []

    # Accumulate counts per conceptual description (insertion-ordered dict)
    cluster_counts: dict[str, int] = {}
    passthroughs: list[ConceptualEntry] = []

    for commit in commits:
        commit_type = _parse_type(commit.message)
        description = _TYPE_MAP.get(commit_type, None) if commit_type else None

        if description is not None:
            cluster_counts[description] = cluster_counts.get(description, 0) + 1
        else:
            # Non-conventional — pass through individually with warning
            passthroughs.append(
                ConceptualEntry(
                    description=commit.message,
                    commit_count=1,
                    warning=True,
                )
            )

    # Build the result: conventional clusters first, then passthroughs
    result: list[ConceptualEntry] = [
        ConceptualEntry(description=desc, commit_count=count)
        for desc, count in cluster_counts.items()
    ]
    result.extend(passthroughs)
    return result
