"""Pure task-suggestion module for chrono.

No I/O, no global state, no external calls.  All functions are deterministic.

Design overview:
    Given a git branch name and a list of recent commit subjects, rank a list
    of Odoo tasks by token-overlap relevance and return the top candidates.

Normalization pipeline for a text string:
    1.  Strip ticket-ID sub-strings that match [A-Z]+-\\d+ from the RAW text
        before any splitting (so 'CHR-123' is removed as a whole token before
        the hyphen separator splits it into 'chr' and '123').
    2.  Lowercase the result.
    3.  Split on the separator regex [-_/\\s]+.
    4.  Drop empty segments.
    5.  Drop git-flow prefix tokens (only when they appear as the SOLE token in
        a slash-separated segment, e.g. the leading 'feat' in 'feat/something').
    6.  Drop pure-numeric tokens (remaining digits after ticket-ID removal).

Stopwords (main, master, dev, …) are applied in suggest() to the BRANCH ONLY,
not to task names or commit subjects.

Scoring:
    Token-overlap score = Jaccard(query_tokens, task_tokens).
    Tie-break:  SequenceMatcher.ratio(raw_query_string, task_name) descending,
                then task_id ascending.

Confidence labels:
    high   ≥ 0.6
    medium ≥ 0.3 and < 0.6
    low    < 0.3

Empty-query override:
    When the combined query token set (branch + commits) is empty after all
    normalization and stopword removal, ALL tasks are returned with
    confidence='low' in task_id ascending order — the top_n cap does NOT apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """A ranked task candidate returned by :func:`suggest`.

    Attributes:
        task_id:      Odoo task record id.
        task_name:    Odoo task display name.
        project_id:   Odoo project record id.
        project_name: Odoo project display name.
        score:        Jaccard similarity score in [0.0, 1.0].
        confidence:   'high' | 'medium' | 'low'.
    """

    task_id: int
    task_name: str
    project_id: int
    project_name: str
    score: float
    confidence: str


# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

_GIT_FLOW_PREFIXES: frozenset[str] = frozenset(
    {
        "feat",
        "fix",
        "bugfix",
        "chore",
        "hotfix",
        "release",
    }
)

_BRANCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "main",
        "master",
        "dev",
        "develop",
        "staging",
        "prod",
        "production",
    }
)

# Matches ticket IDs in raw (pre-lowercase) text, e.g. "CHR-123" or "PROJ-42".
_TICKET_RE: re.Pattern[str] = re.compile(r"[A-Z]+-\d+")

# Separator pattern for splitting after ticket removal and lowercasing.
_SEP_RE: re.Pattern[str] = re.compile(r"[-_/\s]+")

# Confidence thresholds
_HIGH_THRESHOLD: float = 0.6
_MEDIUM_THRESHOLD: float = 0.3


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> frozenset[str]:
    """Normalize *text* and return a frozenset of meaningful tokens.

    Steps:
    1. Remove ticket-ID sub-strings (``[A-Z]+-\\d+``) from raw text.
    2. Lowercase.
    3. Split on ``[-_/\\s]+``.
    4. Drop empty segments and pure-numeric tokens.
    5. Drop git-flow prefix tokens.
    """
    # Step 1: strip ticket IDs from raw text (before lowercasing)
    cleaned = _TICKET_RE.sub("", text)

    # Step 2: lowercase
    cleaned = cleaned.lower()

    # Step 3-4: split, drop empty and pure-numeric
    raw_tokens = [t for t in _SEP_RE.split(cleaned) if t and not t.isdigit()]

    # Step 5: drop git-flow prefix tokens
    tokens = [t for t in raw_tokens if t not in _GIT_FLOW_PREFIXES]

    return frozenset(tokens)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Return the Jaccard similarity coefficient for sets *a* and *b*.

    Returns 0.0 when both sets are empty (no meaningful overlap possible).
    """
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _confidence(score: float) -> str:
    """Map a Jaccard *score* to a confidence label string."""
    if score >= _HIGH_THRESHOLD:
        return "high"
    if score >= _MEDIUM_THRESHOLD:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def suggest(
    branch: str,
    commits: list[str],
    tasks: list[dict],
    top_n: int = 3,
) -> list[Candidate]:
    """Rank *tasks* by relevance to *branch* and *commits*.

    Args:
        branch:  Current git branch name (raw string).
        commits: Recent commit subject lines.
        tasks:   Task dicts with keys: ``id``, ``name``, ``project_id``,
                 ``project_name``.
        top_n:   Maximum number of candidates to return when the query is
                 non-empty.  Ignored when the query is empty (all tasks
                 are returned with ``confidence='low'``).

    Returns:
        List of :class:`Candidate` objects, sorted by score descending.
        When the query is empty: all tasks with ``confidence='low'``, sorted
        by ``task_id`` ascending.
    """
    if not tasks:
        return []

    # --- Build query token set -------------------------------------------
    # Apply branch stopwords ONLY to the branch (not to commits or task names)
    branch_tokens = _tokenize(branch) - _BRANCH_STOPWORDS

    commit_tokens: frozenset[str] = frozenset()
    for subject in commits:
        commit_tokens = commit_tokens | _tokenize(subject)

    query_tokens = branch_tokens | commit_tokens

    # --- Empty-query override ---------------------------------------------
    if not query_tokens:
        return [
            Candidate(
                task_id=t["id"],
                task_name=t["name"],
                project_id=t["project_id"],
                project_name=t["project_name"],
                score=0.0,
                confidence="low",
            )
            for t in sorted(tasks, key=lambda x: x["id"])
        ]

    # --- Build raw query string for SequenceMatcher tiebreaker -----------
    # Use the raw, unnormalized text so the tiebreaker reflects surface
    # similarity rather than the already-computed token set.
    raw_query = branch + (" " + " ".join(commits) if commits else "")

    # --- Score every task ------------------------------------------------
    scored: list[tuple[float, float, int, dict]] = []
    for task in tasks:
        task_tokens = _tokenize(task["name"])
        score = _jaccard(query_tokens, task_tokens)
        tiebreaker = SequenceMatcher(None, raw_query, task["name"]).ratio()
        scored.append((score, tiebreaker, task["id"], task))

    # Sort: score desc, tiebreaker desc, task_id asc
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))

    candidates = [
        Candidate(
            task_id=task["id"],
            task_name=task["name"],
            project_id=task["project_id"],
            project_name=task["project_name"],
            score=score,
            confidence=_confidence(score),
        )
        for score, _tb, _tid, task in scored[:top_n]
    ]
    return candidates
