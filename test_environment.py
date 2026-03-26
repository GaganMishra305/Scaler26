"""
Test suite for the Dependency Vulnerability Triage environment.
Run: python -m pytest test_environment.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pytest
from server.environment import DepVulnEnvironment
from server.cve_database import get_cves_for_package, check_compatibility
from models import DepVulnAction, GraderResult


# ── CVE database tests ──────────────────────────────────────────────────────

class TestCVEDatabase:
    def test_requests_old_is_vulnerable(self):
        cves = get_cves_for_package("requests", "2.28.0")
        assert any(c["id"] == "CVE-2023-32681" for c in cves)

    def test_requests_fixed_is_clean(self):
        cves = get_cves_for_package("requests", "2.31.0")
        assert cves == []

    def test_pillow_old_has_two_cves(self):
        cves = get_cves_for_package("pillow", "9.5.0")
        ids = [c["id"] for c in cves]
        assert "CVE-2023-44271" in ids
        assert "CVE-2023-50447" in ids

    def test_pillow_mid_has_one_cve(self):
        cves = get_cves_for_package("pillow", "10.0.1")
        ids = [c["id"] for c in cves]
        assert "CVE-2023-44271" not in ids
        assert "CVE-2023-50447" in ids

    def test_pillow_fully_fixed(self):
        cves = get_cves_for_package("pillow", "10.2.0")
        assert cves == []

    def test_unknown_package_returns_empty(self):
        assert get_cves_for_package("nonexistent-pkg", "1.0.0") == []

    def test_compatibility_conflict_detected(self):
        errors = check_compatibility("pillow", "10.2.0", {"numpy": "1.21.0"})
        assert len(errors) == 1
        assert "numpy" in errors[0]

    def test_compatibility_no_conflict_when_dep_satisfied(self):
        errors = check_compatibility("pillow", "10.2.0", {"numpy": "1.24.0"})
        assert errors == []

    def test_compatibility_no_conflict_for_untracked_dep(self):
        # numpy not in requirements → no conflict raised
        errors = check_compatibility("pillow", "10.2.0", {"scipy": "1.10.0"})
        assert errors == []


# ── Environment: task_easy ──────────────────────────────────────────────────

class TestTaskEasy:
    def setup_method(self):
        self.env = DepVulnEnvironment()
        self.obs = self.env.reset("task_easy")

    def test_reset_returns_one_cve(self):
        assert len(self.obs.active_cves) == 1
        assert self.obs.active_cves[0].id == "CVE-2023-32681"

    def test_reset_step_count_zero(self):
        assert self.obs.step_count == 0

    def test_fix_resolves_cve_and_terminates(self):
        obs, reward, done, info = self.env.step(
            DepVulnAction(task_id="task_easy", package="requests", version="2.31.0")
        )
        assert obs.active_cves == []
        assert done is True
        assert reward > 0

    def test_reward_positive_on_fix(self):
        _, reward, _, _ = self.env.step(
            DepVulnAction(task_id="task_easy", package="requests", version="2.31.0")
        )
        assert reward > 0

    def test_grade_perfect_after_fix(self):
        self.env.step(
            DepVulnAction(task_id="task_easy", package="requests", version="2.31.0")
        )
        grade = self.env.grade()
        assert grade.score == 1.0
        assert grade.passed is True

    def test_grade_zero_before_fix(self):
        grade = self.env.grade()
        assert grade.score == 0.0
        assert grade.passed is False

    def test_invalid_package_penalized(self):
        _, reward, _, _ = self.env.step(
            DepVulnAction(task_id="task_easy", package="django", version="4.2.6")
        )
        assert reward < 0

    def test_invalid_version_penalized(self):
        _, reward, _, _ = self.env.step(
            DepVulnAction(task_id="task_easy", package="requests", version="99.0.0")
        )
        assert reward < 0

    def test_done_action_ends_episode(self):
        obs, _, done, _ = self.env.step(
            DepVulnAction(task_id="task_easy", done=True)
        )
        assert done is True

    def test_step_after_done_raises(self):
        self.env.step(DepVulnAction(task_id="task_easy", done=True))
        with pytest.raises(RuntimeError):
            self.env.step(DepVulnAction(task_id="task_easy", package="requests", version="2.31.0"))


# ── Environment: task_medium ────────────────────────────────────────────────

class TestTaskMedium:
    def setup_method(self):
        self.env = DepVulnEnvironment()
        self.obs = self.env.reset("task_medium")

    def test_reset_has_four_cves(self):
        assert len(self.obs.active_cves) == 4

    def test_partial_fix_partial_grade(self):
        self.env.step(DepVulnAction(task_id="task_medium", package="requests", version="2.31.0"))
        grade = self.env.grade()
        assert 0.0 < grade.score < 1.0

    def test_transitive_conflict_captured(self):
        obs, reward, _, _ = self.env.step(
            DepVulnAction(task_id="task_medium", package="pillow", version="10.2.0")
        )
        assert len(obs.introduced_errors) > 0
        # Net reward positive (2 CVEs resolved) but less than a clean fix
        assert reward < 0.5

    def test_full_resolution_passes(self):
        actions = [
            ("requests", "2.31.0"),
            ("pillow", "10.2.0"),
            ("numpy", "1.24.0"),
            ("cryptography", "41.0.3"),
        ]
        for pkg, ver in actions:
            self.env.step(DepVulnAction(task_id="task_medium", package=pkg, version=ver))
        grade = self.env.grade()
        assert grade.cves_resolved == 4
        assert grade.score >= 0.8

    def test_state_tracks_steps(self):
        self.env.step(DepVulnAction(task_id="task_medium", package="requests", version="2.31.0"))
        state = self.env.state()
        assert state.step_count == 1

    def test_cumulative_reward_accumulates(self):
        self.env.step(DepVulnAction(task_id="task_medium", package="requests", version="2.31.0"))
        state = self.env.state()
        assert state.cumulative_reward != 0.0


# ── Environment: task_hard ──────────────────────────────────────────────────

class TestTaskHard:
    def setup_method(self):
        self.env = DepVulnEnvironment()
        self.obs = self.env.reset("task_hard")

    def test_reset_has_eight_cves(self):
        assert len(self.obs.active_cves) == 8

    def test_max_steps_is_twenty(self):
        state = self.env.state()
        assert state.max_steps == 20

    def test_optimal_path_passes(self):
        """Optimal solution: fix all CVEs + all transitive deps."""
        actions = [
            ("requests", "2.31.0"),
            ("pillow", "10.2.0"),
            ("numpy", "1.24.0"),
            ("cryptography", "41.0.3"),
            ("django", "4.2.6"),
            ("sqlparse", "0.3.1"),
            ("aiohttp", "3.9.4"),
            ("yarl", "1.9.0"),
        ]
        obs = self.obs
        for pkg, ver in actions:
            obs, _, done, _ = self.env.step(
                DepVulnAction(task_id="task_hard", package=pkg, version=ver)
            )
        grade = self.env.grade()
        assert grade.cves_resolved == 8
        assert grade.passed is True
        assert grade.score >= 0.9

    def test_grade_score_in_range(self):
        grade = self.env.grade()
        assert 0.0 <= grade.score <= 1.0


# ── Grader: score bounds ─────────────────────────────────────────────────────

class TestGrader:
    def test_score_always_between_0_and_1(self):
        env = DepVulnEnvironment()
        for task_id in ["task_easy", "task_medium", "task_hard"]:
            env.reset(task_id)
            grade = env.grade()
            assert 0.0 <= grade.score <= 1.0, f"Score out of range for {task_id}"

    def test_grade_deterministic(self):
        """Same sequence of actions always produces same grade."""
        scores = []
        for _ in range(3):
            env = DepVulnEnvironment()
            env.reset("task_easy")
            env.step(DepVulnAction(task_id="task_easy", package="requests", version="2.31.0"))
            scores.append(env.grade().score)
        assert scores[0] == scores[1] == scores[2]

    def test_reset_clears_state(self):
        env = DepVulnEnvironment()
        env.reset("task_easy")
        env.step(DepVulnAction(task_id="task_easy", package="requests", version="2.31.0"))
        assert env.grade().score == 1.0
        # Reset to a harder task — should be back to 0
        env.reset("task_hard")
        assert env.grade().score == 0.0
