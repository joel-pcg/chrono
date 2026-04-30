"""Tests for grouper.py — pure commit clustering logic.

TDD RED phase: tests reference src/chrono/grouper.py which does not exist yet.
All assertions verify real production behavior — no trivial/tautology assertions.
"""
import pytest

from chrono.grouper import Commit, ConceptualEntry, group


# ---------------------------------------------------------------------------
# Helpers — build Commit instances
# ---------------------------------------------------------------------------


def commit(message: str) -> Commit:
    return Commit(message=message)


# ---------------------------------------------------------------------------
# Empty input
# ---------------------------------------------------------------------------


class TestGroupEmpty:
    def test_empty_list_returns_empty_list(self):
        """group([]) must return [] — pure function, no side effects."""
        result = group([])
        assert result == []


# ---------------------------------------------------------------------------
# Single commit
# ---------------------------------------------------------------------------


class TestGroupSingleCommit:
    def test_single_feat_returns_one_feature_work_entry(self):
        """One feat commit → exactly one ConceptualEntry with 'feature work'."""
        result = group([commit("feat(auth): add login")])
        assert len(result) == 1
        assert result[0].description == "feature work"
        assert result[0].commit_count == 1
        assert result[0].warning is False

    def test_single_fix_returns_one_improvements_entry(self):
        result = group([commit("fix: correct null pointer in user lookup")])
        assert len(result) == 1
        assert result[0].description == "improvements"
        assert result[0].commit_count == 1
        assert result[0].warning is False

    def test_single_refactor_returns_one_improvements_entry(self):
        result = group([commit("refactor(auth): extract token parser")])
        assert len(result) == 1
        assert result[0].description == "improvements"
        assert result[0].commit_count == 1
        assert result[0].warning is False

    def test_single_chore_returns_one_maintenance_entry(self):
        result = group([commit("chore: update dependencies")])
        assert len(result) == 1
        assert result[0].description == "maintenance"
        assert result[0].commit_count == 1
        assert result[0].warning is False


# ---------------------------------------------------------------------------
# Mixed conventional commits — multiple types → multiple entries
# ---------------------------------------------------------------------------


class TestGroupMixedConventional:
    def test_feat_fix_refactor_chore_produces_three_entries(self):
        """feat → 'feature work'; fix+refactor → 'improvements'; chore → 'maintenance'."""
        commits = [
            commit("feat(ui): add dashboard"),
            commit("fix: handle empty state"),
            commit("refactor: clean up router"),
            commit("chore: bump ruff"),
        ]
        result = group(commits)
        # Exactly 3 entries (fix + refactor collapse into one 'improvements' cluster)
        assert len(result) == 3

        descriptions = {e.description for e in result}
        assert "feature work" in descriptions
        assert "improvements" in descriptions
        assert "maintenance" in descriptions

    def test_fix_and_refactor_share_improvements_cluster(self):
        """fix + refactor must both count toward the same 'improvements' entry."""
        commits = [
            commit("fix: correct timeout handling"),
            commit("refactor(auth): simplify token flow"),
        ]
        result = group(commits)
        assert len(result) == 1
        assert result[0].description == "improvements"
        assert result[0].commit_count == 2

    def test_multiple_feats_produce_single_entry_with_summed_count(self):
        """Two feat commits → one 'feature work' entry with commit_count == 2."""
        commits = [
            commit("feat(auth): add login"),
            commit("feat(dashboard): add summary widget"),
        ]
        result = group(commits)
        assert len(result) == 1
        assert result[0].description == "feature work"
        assert result[0].commit_count == 2

    def test_multiple_chores_produce_single_maintenance_entry(self):
        commits = [
            commit("chore: update deps"),
            commit("chore: fix ci config"),
            commit("chore: clean temp files"),
        ]
        result = group(commits)
        assert len(result) == 1
        assert result[0].description == "maintenance"
        assert result[0].commit_count == 3


# ---------------------------------------------------------------------------
# Mixed ordering — clusters form regardless of commit order
# ---------------------------------------------------------------------------


class TestGroupMixedOrdering:
    def test_chore_between_two_feats_still_groups_correctly(self):
        """Interleaved types must still cluster — order doesn't prevent grouping."""
        commits = [
            commit("feat(auth): add login"),
            commit("chore: update deps"),
            commit("feat(dashboard): add summary"),
        ]
        result = group(commits)
        assert len(result) == 2

        feat_entry = next(e for e in result if e.description == "feature work")
        chore_entry = next(e for e in result if e.description == "maintenance")

        assert feat_entry.commit_count == 2
        assert chore_entry.commit_count == 1

    def test_commit_with_scope_but_no_body_parsed_correctly(self):
        """'feat(scope): description' — scope portion must not affect type detection."""
        result = group([commit("fix(api): something")])
        assert len(result) == 1
        assert result[0].description == "improvements"
        assert result[0].commit_count == 1

    def test_feat_fix_chore_interleaved(self):
        """All three types interleaved → 3 separate clusters."""
        commits = [
            commit("fix: a"),
            commit("feat: b"),
            commit("chore: c"),
            commit("fix: d"),
            commit("feat: e"),
        ]
        result = group(commits)
        assert len(result) == 3

        by_desc = {e.description: e for e in result}
        assert by_desc["feature work"].commit_count == 2
        assert by_desc["improvements"].commit_count == 2
        assert by_desc["maintenance"].commit_count == 1


# ---------------------------------------------------------------------------
# Non-conventional commits (unknown type prefix or no prefix at all)
# ---------------------------------------------------------------------------


class TestGroupNonConventional:
    def test_non_conventional_single_passthrough_with_warning(self):
        """A commit with no conventional prefix must pass through with warning=True."""
        result = group([commit("Updated README for clarity")])
        assert len(result) == 1
        assert result[0].description == "Updated README for clarity"
        assert result[0].commit_count == 1
        assert result[0].warning is True

    def test_non_conventional_preserves_original_message_as_description(self):
        """The passthrough description must equal the original commit message."""
        msg = "WIP: half-baked feature"
        result = group([commit(msg)])
        assert result[0].description == msg

    def test_non_conventional_does_not_abort_processing(self):
        """Non-conventional commits must not prevent conventional ones from grouping."""
        commits = [
            commit("feat(ui): add button"),
            commit("This has no type prefix"),
            commit("chore: tidy up"),
        ]
        result = group(commits)
        # feat → 1 entry, chore → 1 entry, non-conventional → 1 entry
        assert len(result) == 3

        conventional_descs = {e.description for e in result if not e.warning}
        assert "feature work" in conventional_descs
        assert "maintenance" in conventional_descs

        non_conv = [e for e in result if e.warning]
        assert len(non_conv) == 1
        assert non_conv[0].description == "This has no type prefix"

    def test_multiple_non_conventional_each_passthrough_separately(self):
        """Each non-conventional commit becomes its own passthrough entry."""
        commits = [
            commit("WIP: draft"),
            commit("Merge branch 'main'"),
        ]
        result = group(commits)
        assert len(result) == 2
        assert all(e.warning is True for e in result)
        descriptions = {e.description for e in result}
        assert "WIP: draft" in descriptions
        assert "Merge branch 'main'" in descriptions


# ---------------------------------------------------------------------------
# ConceptualEntry contract
# ---------------------------------------------------------------------------


class TestConceptualEntry:
    def test_is_frozen(self):
        """ConceptualEntry must be a frozen dataclass — immutable."""
        entry = ConceptualEntry(description="feature work", commit_count=1)
        with pytest.raises(Exception):  # FrozenInstanceError
            entry.description = "mutated"  # type: ignore[misc]

    def test_default_warning_is_false(self):
        """Warning defaults to False for conventional-commit entries."""
        entry = ConceptualEntry(description="feature work", commit_count=3)
        assert entry.warning is False
