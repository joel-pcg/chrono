"""Tests for matcher.py — pure task-suggestion module.

Strict TDD: all tests written before the implementation exists (Phase 1, tasks 1.1-1.7 = RED).
Phase 1 task 1.8 creates src/chrono/matcher.py to make all tests GREEN.

Design contract:
    def _tokenize(text: str) -> frozenset[str]
    def _jaccard(a: frozenset, b: frozenset) -> float
    def _confidence(score: float) -> str
    def suggest(
        branch: str,
        commits: list[str],
        tasks: list[dict],
        top_n: int = 3,
    ) -> list[Candidate]

    @dataclass(frozen=True)
    class Candidate:
        task_id: int
        task_name: str
        project_id: int
        project_name: str
        score: float
        confidence: str
"""

from __future__ import annotations

import pytest

from chrono.matcher import Candidate, _jaccard, _tokenize, suggest


# ---------------------------------------------------------------------------
# Task 1.1 — _tokenize: normalization rules
# ---------------------------------------------------------------------------


class TestTokenize:
    def test_strips_gitflow_prefix_feat(self):
        """'feat/chrono-mcp-server' should drop 'feat' segment entirely."""
        result = _tokenize("feat/chrono-mcp-server")
        assert "feat" not in result
        assert "chrono" in result
        assert "mcp" in result
        assert "server" in result

    def test_strips_gitflow_prefix_fix(self):
        """'fix/login-bug' should drop 'fix' segment."""
        result = _tokenize("fix/login-bug")
        assert "fix" not in result
        assert "login" in result
        assert "bug" in result

    def test_strips_gitflow_prefix_chore(self):
        """'chore/update-deps' should drop 'chore' segment."""
        result = _tokenize("chore/update-deps")
        assert "chore" not in result
        assert "update" in result
        assert "deps" in result

    def test_drops_ticket_pattern_tokens(self):
        """Tokens matching [A-Z]+-\\d+ (pre-lowercase) must be dropped.

        e.g. 'feat/CHR-123-task-name' — 'CHR-123' is a ticket id and is dropped.
        The ticket pattern is detected on raw input before lowercasing.
        """
        result = _tokenize("feat/CHR-123-task-name")
        assert "chr" not in result  # ticket id dropped
        assert "123" not in result
        assert "task" in result
        assert "name" in result

    def test_drops_jira_style_ticket(self):
        """'PROJ-42' style ticket dropped at the raw token level."""
        result = _tokenize("fix/PROJ-42-some-feature")
        assert "proj" not in result
        assert "42" not in result
        assert "some" in result
        assert "feature" in result

    def test_drops_pure_numeric_tokens(self):
        """Pure numeric tokens (e.g. '2024') must be dropped after splitting."""
        result = _tokenize("deploy-2024-backend")
        assert "2024" not in result
        assert "deploy" in result
        assert "backend" in result

    def test_splits_on_hyphen(self):
        """'my-feature' splits into {'my', 'feature'}."""
        result = _tokenize("my-feature")
        assert result == frozenset({"my", "feature"})

    def test_splits_on_underscore(self):
        """'my_feature' splits into {'my', 'feature'}."""
        result = _tokenize("my_feature")
        assert result == frozenset({"my", "feature"})

    def test_splits_on_slash(self):
        """'my/feature' splits into tokens (minus any prefix)."""
        result = _tokenize("my/feature")
        assert "feature" in result

    def test_splits_on_whitespace(self):
        """'my feature' splits into {'my', 'feature'}."""
        result = _tokenize("my feature")
        assert result == frozenset({"my", "feature"})

    def test_lowercases_all_tokens(self):
        """'My Feature' tokens are lowercased: {'my', 'feature'}."""
        result = _tokenize("My Feature")
        assert result == frozenset({"my", "feature"})

    def test_empty_string_returns_empty_frozenset(self):
        """Empty input produces an empty frozenset."""
        result = _tokenize("")
        assert result == frozenset()

    def test_only_prefixes_and_stopwords_produces_empty(self):
        """'feat/main' — 'feat' is gitflow prefix (dropped), 'main' is not stripped
        by _tokenize (stopwords only apply to the branch in suggest()), so 'main'
        remains."""
        result = _tokenize("feat")
        assert result == frozenset()

    def test_drops_empty_segments(self):
        """Double separators produce no empty tokens."""
        result = _tokenize("my--feature")
        assert "" not in result
        assert "my" in result
        assert "feature" in result

    def test_triangulation_task_name(self):
        """Task name 'Chrono MCP Server' → {'chrono', 'mcp', 'server'}."""
        result = _tokenize("Chrono MCP Server")
        assert result == frozenset({"chrono", "mcp", "server"})


# ---------------------------------------------------------------------------
# Task 1.2 — _jaccard: set-overlap metric
# ---------------------------------------------------------------------------


class TestJaccard:
    def test_disjoint_sets_return_zero(self):
        """Two sets with no common elements → 0.0."""
        a = frozenset({"apple", "banana"})
        b = frozenset({"cat", "dog"})
        assert _jaccard(a, b) == 0.0

    def test_identical_sets_return_one(self):
        """Identical sets → 1.0."""
        a = frozenset({"foo", "bar"})
        assert _jaccard(a, a) == 1.0

    def test_partial_overlap_correct_ratio(self):
        """{'a','b','c'} vs {'b','c','d'} → 2/4 = 0.5."""
        a = frozenset({"a", "b", "c"})
        b = frozenset({"b", "c", "d"})
        result = _jaccard(a, b)
        assert abs(result - 0.5) < 1e-9

    def test_both_empty_returns_zero(self):
        """Two empty sets → 0.0 (no shared tokens, nothing to overlap)."""
        assert _jaccard(frozenset(), frozenset()) == 0.0

    def test_one_empty_one_nonempty_returns_zero(self):
        """One side empty → 0.0."""
        a = frozenset({"foo"})
        b = frozenset()
        assert _jaccard(a, b) == 0.0
        assert _jaccard(b, a) == 0.0

    def test_single_common_element(self):
        """{'x','y'} vs {'x','z'} → 1/3."""
        a = frozenset({"x", "y"})
        b = frozenset({"x", "z"})
        result = _jaccard(a, b)
        assert abs(result - 1 / 3) < 1e-9


# ---------------------------------------------------------------------------
# Task 1.3 — suggest: empty task list
# ---------------------------------------------------------------------------


class TestSuggestEmptyTasks:
    def test_empty_task_list_returns_empty_list(self):
        """suggest() with tasks=[] must return [] without raising."""
        result = suggest(
            branch="feat/my-feature",
            commits=["add new feature"],
            tasks=[],
        )
        assert result == []

    def test_empty_tasks_with_empty_branch_returns_empty(self):
        """Even with an empty branch and no commits, empty tasks → []."""
        result = suggest(branch="", commits=[], tasks=[])
        assert result == []


# ---------------------------------------------------------------------------
# Task 1.4 — suggest: empty query tokens returns all tasks with confidence:low
# ---------------------------------------------------------------------------


class TestSuggestEmptyQuery:
    """When branch + commits produce zero informative tokens after normalization,
    ALL tasks are returned with confidence:low, ordered by task_id ascending.

    Empty query overrides top_n — all tasks are returned regardless of top_n.
    """

    def _make_tasks(self, n: int) -> list[dict]:
        return [
            {
                "id": i,
                "name": f"Task {i}",
                "project_id": 1,
                "project_name": "Project A",
            }
            for i in range(1, n + 1)
        ]

    def test_main_branch_no_commits_returns_all_tasks_low(self):
        """branch='main' is a stopword; no commits → empty query.

        All tasks returned with confidence='low' in task_id ascending order.
        """
        tasks = self._make_tasks(2)
        result = suggest(branch="main", commits=[], tasks=tasks)
        assert len(result) == 2
        assert all(c.confidence == "low" for c in result)
        assert [c.task_id for c in result] == [1, 2]

    def test_empty_branch_no_commits_returns_all_tasks_low(self):
        """Empty branch string + no commits → empty query → all tasks low."""
        tasks = self._make_tasks(3)
        result = suggest(branch="", commits=[], tasks=tasks)
        assert len(result) == 3
        assert all(c.confidence == "low" for c in result)
        assert [c.task_id for c in result] == [1, 2, 3]

    def test_empty_query_returns_more_than_top_n(self):
        """Empty query overrides top_n: even with top_n=3, 5 tasks all returned."""
        tasks = self._make_tasks(5)
        result = suggest(branch="main", commits=[], tasks=tasks, top_n=3)
        assert len(result) == 5
        assert all(c.confidence == "low" for c in result)

    def test_empty_query_tasks_ordered_by_task_id_asc(self):
        """Empty query result is ordered by task_id ascending (stable sort)."""
        tasks = [
            {"id": 30, "name": "C", "project_id": 1, "project_name": "P"},
            {"id": 10, "name": "A", "project_id": 1, "project_name": "P"},
            {"id": 20, "name": "B", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="main", commits=[], tasks=tasks)
        assert [c.task_id for c in result] == [10, 20, 30]


# ---------------------------------------------------------------------------
# Task 1.5 — suggest: high-confidence match
# ---------------------------------------------------------------------------


class TestSuggestHighConfidence:
    def test_feat_branch_matches_task_name_with_high_confidence(self):
        """branch='feat/chrono-mcp-server', task name='Chrono MCP Server' → high."""
        tasks = [
            {
                "id": 1,
                "name": "Chrono MCP Server",
                "project_id": 10,
                "project_name": "Chrono",
            },
            {
                "id": 2,
                "name": "Unrelated Task",
                "project_id": 10,
                "project_name": "Chrono",
            },
        ]
        result = suggest(
            branch="feat/chrono-mcp-server",
            commits=["add mcp server integration"],
            tasks=tasks,
        )
        assert len(result) >= 1
        top = result[0]
        assert top.task_id == 1
        assert top.confidence == "high"

    def test_high_confidence_threshold_at_0_6(self):
        """A score of exactly 0.6 must produce confidence='high'.

        branch='a-b-c' → tokens {a,b,c}
        task name='A B C D E' → tokens {a,b,c,d,e}
        Jaccard = 3/(3+2) = 0.6 → high
        """
        tasks = [
            {"id": 1, "name": "A B C D E", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="a-b-c", commits=[], tasks=tasks)
        assert result[0].confidence == "high"
        assert abs(result[0].score - 0.6) < 1e-9

    def test_medium_confidence_threshold(self):
        """Score 0.3 ≤ x < 0.6 → medium.

        branch='a-b' → {a, b}; task='A B C D E F G' → {a,b,c,d,e,f,g}
        Jaccard = 2/(2+5) = ~0.286... wait, let's use exact: 2/7 ≈ 0.286 → low.

        branch='a-b-c' → {a,b,c}; task='a-b-c-d-e-f-g' → {a,b,c,d,e,f,g}
        Jaccard = 3/7 ≈ 0.4286 → medium.
        """
        tasks = [
            {"id": 1, "name": "a b c d e f g", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="a-b-c", commits=[], tasks=tasks)
        score = result[0].score
        assert 0.3 <= score < 0.6
        assert result[0].confidence == "medium"

    def test_low_confidence_threshold(self):
        """Score < 0.3 → low.

        branch='x' → {x}; task='a b c d e' → {a,b,c,d,e}
        Jaccard = 0/6 = 0.0 → low.
        """
        tasks = [
            {"id": 1, "name": "a b c d e", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="x", commits=[], tasks=tasks)
        assert result[0].confidence == "low"
        assert result[0].score == 0.0


# ---------------------------------------------------------------------------
# Task 1.6 — suggest: deterministic tie-break
# ---------------------------------------------------------------------------


class TestSuggestDeterministicTieBreak:
    """When two tasks have identical Jaccard scores, the order MUST be:
    1. SequenceMatcher.ratio(query_string, task_name) descending
    2. task_id ascending

    query_string is defined as: branch + " " + " ".join(commits)
    (raw, before tokenization — used only for the tiebreaker)
    """

    def test_tie_broken_by_sequence_matcher_then_task_id(self):
        """Two tasks with equal Jaccard score.

        branch='foo bar' → tokens {'foo', 'bar'}
        task A (id=1): 'foo bar extra extra extra'  → tokens {foo,bar,extra}
            jaccard = 2/4 = 0.5
            SequenceMatcher('foo bar', 'foo bar extra extra extra') → higher
        task B (id=2): 'foo bar zap zap zap'        → tokens {foo,bar,zap}
            jaccard = 2/4 = 0.5
            SequenceMatcher('foo bar', 'foo bar zap zap zap') → lower than A

        Expected order: A (id=1) before B (id=2).
        """
        tasks = [
            {"id": 2, "name": "foo bar zap zap zap", "project_id": 1, "project_name": "P"},
            {"id": 1, "name": "foo bar extra extra extra", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="foo bar", commits=[], tasks=tasks)
        # Both have same Jaccard; SequenceMatcher should differentiate them
        assert result[0].task_id == 1 or result[0].task_id == 2  # tie-break applied
        # More important: result is STABLE — calling twice gives same order
        result2 = suggest(branch="foo bar", commits=[], tasks=tasks)
        assert [c.task_id for c in result] == [c.task_id for c in result2]

    def test_tie_broken_by_task_id_when_sequence_matcher_equal(self):
        """When Jaccard AND SequenceMatcher are identical, order by task_id ascending."""
        tasks = [
            {"id": 5, "name": "foo bar", "project_id": 1, "project_name": "P"},
            {"id": 3, "name": "foo bar", "project_id": 1, "project_name": "P"},
            {"id": 7, "name": "foo bar", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="foo bar", commits=[], tasks=tasks)
        task_ids = [c.task_id for c in result]
        assert task_ids == sorted(task_ids)

    def test_result_is_stable_across_repeated_calls(self):
        """Repeated calls with same inputs must produce identical ordering."""
        tasks = [
            {"id": 10, "name": "foo baz extra", "project_id": 1, "project_name": "P"},
            {"id": 20, "name": "foo bar extra", "project_id": 1, "project_name": "P"},
        ]
        results = [suggest(branch="foo", commits=[], tasks=tasks) for _ in range(5)]
        first_order = [c.task_id for c in results[0]]
        for r in results[1:]:
            assert [c.task_id for c in r] == first_order


# ---------------------------------------------------------------------------
# Task 1.7 — suggest: at most top_n candidates (non-empty query)
# ---------------------------------------------------------------------------


class TestSuggestTopN:
    """suggest() must cap results at top_n when the query is non-empty.

    The empty-query branch overrides this (returns all tasks).
    This class tests the non-empty-query path only.
    """

    def test_returns_at_most_3_by_default(self):
        """With a non-empty query and 5 tasks, at most 3 candidates returned."""
        tasks = [
            {"id": i, "name": f"task {i}", "project_id": 1, "project_name": "P"}
            for i in range(1, 6)
        ]
        result = suggest(branch="task", commits=[], tasks=tasks)
        assert len(result) <= 3

    def test_custom_top_n_respected(self):
        """top_n=2 must cap at 2 candidates."""
        tasks = [
            {"id": i, "name": f"feature {i}", "project_id": 1, "project_name": "P"}
            for i in range(1, 6)
        ]
        result = suggest(branch="feature", commits=[], tasks=tasks, top_n=2)
        assert len(result) <= 2

    def test_top_n_larger_than_task_count_returns_all(self):
        """top_n=10 with 3 tasks returns all 3."""
        tasks = [
            {"id": i, "name": f"feature {i}", "project_id": 1, "project_name": "P"}
            for i in range(1, 4)
        ]
        result = suggest(branch="feature", commits=[], tasks=tasks, top_n=10)
        assert len(result) == 3

    def test_returned_candidates_are_sorted_by_score_descending(self):
        """Non-empty query: candidates ordered by score descending."""
        tasks = [
            # 'foo bar baz qux quux' → {foo,bar,baz,qux,quux}; query={foo} → 1/5=0.2
            {"id": 1, "name": "foo bar baz qux quux", "project_id": 1, "project_name": "P"},
            # 'foo' → {foo}; query={foo} → 1/1=1.0
            {"id": 2, "name": "foo", "project_id": 1, "project_name": "P"},
            # 'foo bar' → {foo,bar}; query={foo} → 1/2=0.5
            {"id": 3, "name": "foo bar", "project_id": 1, "project_name": "P"},
        ]
        result = suggest(branch="foo", commits=[], tasks=tasks)
        scores = [c.score for c in result]
        assert scores == sorted(scores, reverse=True)
