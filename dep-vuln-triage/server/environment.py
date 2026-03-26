"""
Dependency Vulnerability Triage — Core Environment Logic.

Each episode:
  - Agent receives a requirements dict with known CVEs.
  - Per step: agent proposes (package, version) → env validates, updates state.
  - Episode ends when all CVEs resolved, max_steps reached, or agent signals done.
  - Reward is dense: partial credit for each CVE fixed, penalties for conflicts.
"""

import uuid
import copy
from typing import Dict, List, Optional, Tuple

from server.cve_database import (
    CVE_DB,
    AVAILABLE_VERSIONS,
    get_cves_for_package,
    check_compatibility,
)
from server.tasks import get_task, TASKS
from models import (
    DepVulnAction,
    DepVulnObservation,
    DepVulnReward,
    DepVulnState,
    CVEInfo,
    GraderResult,
)


class DepVulnEnvironment:
    """
    Manages one episode of dependency vulnerability triage.
    Thread-safe when each request creates a fresh instance or uses
    the session-scoped state managed by the FastAPI app.
    """

    def __init__(self):
        self._state: Optional[DepVulnState] = None
        self._requirements: Dict[str, str] = {}
        self._resolved_cves: List[str] = []
        self._compatibility_errors: List[str] = []  # historical log
        self._cumulative_reward: float = 0.0
        self._task: Optional[dict] = None

    def _count_active_conflicts(self) -> int:
        """Re-check all compatibility constraints against current requirements."""
        count = 0
        from server.cve_database import COMPATIBILITY_CONSTRAINTS
        for pkg, ver in self._requirements.items():
            for fix_ver, constraints in COMPATIBILITY_CONSTRAINTS.get(pkg, {}).items():
                from packaging.version import Version
                try:
                    if Version(ver) >= Version(fix_ver):
                        errors = check_compatibility(pkg, ver, self._requirements)
                        count += len(errors)
                except Exception:
                    pass
        return count

    # ── Public API ──────────────────────────────────────────────────────────

    def reset(self, task_id: str = "task_easy") -> DepVulnObservation:
        task = get_task(task_id)
        self._task = task
        self._requirements = copy.deepcopy(task["initial_requirements"])
        self._resolved_cves = []
        self._compatibility_errors = []
        self._cumulative_reward = 0.0

        total_cves = self._count_active_cves()
        self._state = DepVulnState(
            episode_id=str(uuid.uuid4())[:8],
            task_id=task_id,
            step_count=0,
            total_cves_at_start=total_cves,
            resolved_cves_count=0,
            active_cves_count=total_cves,
            compatibility_errors_count=0,
            max_steps=task["max_steps"],
            cumulative_reward=0.0,
            done=False,
        )
        return self._build_observation(reward=0.0, feedback="Episode started. Fix all CVEs.")

    def step(self, action: DepVulnAction) -> Tuple[DepVulnObservation, float, bool, dict]:
        if self._state is None or self._state.done:
            raise RuntimeError("Call reset() before step(), or episode is already done.")

        self._state.step_count += 1
        reward_obj = DepVulnReward()
        feedback_parts: List[str] = []

        # ── Agent signals it's done ──────────────────────────────────────
        if action.done:
            return self._finalize(reward_obj, "Agent submitted final state.")

        # ── Validate package exists in requirements ──────────────────────
        pkg = action.package.strip().lower()
        ver = action.version.strip()

        if not pkg or not ver:
            reward_obj.invalid_action_penalty = -0.1
            feedback_parts.append("Invalid action: package and version must be non-empty.")
            return self._apply_reward(reward_obj, " ".join(feedback_parts))

        if pkg not in self._requirements:
            reward_obj.invalid_action_penalty = -0.1
            feedback_parts.append(f"Package '{pkg}' is not in requirements.")
            return self._apply_reward(reward_obj, " ".join(feedback_parts))

        # ── Validate version is known ────────────────────────────────────
        known_versions = AVAILABLE_VERSIONS.get(pkg, [])
        if known_versions and ver not in known_versions:
            reward_obj.invalid_action_penalty = -0.05
            feedback_parts.append(
                f"Version '{ver}' not available for '{pkg}'. "
                f"Available: {', '.join(known_versions)}"
            )
            return self._apply_reward(reward_obj, " ".join(feedback_parts))

        # ── Check compatibility ──────────────────────────────────────────
        conflicts = check_compatibility(pkg, ver, self._requirements)
        if conflicts:
            self._compatibility_errors.extend(conflicts)
            reward_obj.compatibility_penalty = -0.1 * len(conflicts)
            self._state.compatibility_errors_count += len(conflicts)
            feedback_parts.append(
                f"Compatibility conflicts: {'; '.join(conflicts)}"
            )
            # Still apply the upgrade but penalize
            feedback_parts.append(
                "(Upgrade applied but has conflicts — fix transitive deps too.)"
            )

        # ── Apply upgrade ────────────────────────────────────────────────
        old_ver = self._requirements[pkg]
        self._requirements[pkg] = ver

        # ── Check which CVEs were resolved by this upgrade ───────────────
        newly_resolved = []
        if pkg in CVE_DB:
            for cve_id, cve_info in CVE_DB[pkg].items():
                if cve_id not in self._resolved_cves:
                    # Was it present before?
                    old_cves = get_cves_for_package(pkg, old_ver)
                    old_cve_ids = [c["id"] for c in old_cves]
                    new_cves = get_cves_for_package(pkg, ver)
                    new_cve_ids = [c["id"] for c in new_cves]
                    if cve_id in old_cve_ids and cve_id not in new_cve_ids:
                        newly_resolved.append(cve_id)
                        self._resolved_cves.append(cve_id)

        if newly_resolved:
            reward_obj.cve_resolution_bonus = 0.25 * len(newly_resolved)
            feedback_parts.append(
                f"Resolved {len(newly_resolved)} CVE(s): {', '.join(newly_resolved)}"
            )
        else:
            old_cves = get_cves_for_package(pkg, old_ver)
            if not old_cves:
                feedback_parts.append(
                    f"'{pkg}' had no CVEs — this upgrade had no security impact."
                )
            else:
                feedback_parts.append(
                    f"No CVEs resolved. '{pkg}' still has vulnerabilities at {ver}."
                )

        # ── Time penalty ─────────────────────────────────────────────────
        reward_obj.time_penalty = -0.02

        # ── Completion bonus ─────────────────────────────────────────────
        remaining = self._count_active_cves()
        active_conflicts = self._count_active_conflicts()
        if remaining == 0 and active_conflicts == 0:
            reward_obj.completion_bonus = 0.2
            feedback_parts.append("🎉 All CVEs resolved with no conflicts!")

        # ── Check done conditions ────────────────────────────────────────
        active_conflicts = self._count_active_conflicts()
        self._state.compatibility_errors_count = active_conflicts
        clean_done = (remaining == 0 and active_conflicts == 0)
        if clean_done or self._state.step_count >= self._state.max_steps:
            return self._finalize(reward_obj, " ".join(feedback_parts))

        return self._apply_reward(reward_obj, " ".join(feedback_parts))

    def state(self) -> DepVulnState:
        if self._state is None:
            return DepVulnState()
        self._state.resolved_cves_count = len(self._resolved_cves)
        self._state.active_cves_count = self._count_active_cves()
        self._state.cumulative_reward = self._cumulative_reward
        return self._state

    def grade(self) -> GraderResult:
        """Score the current episode state on 0.0–1.0 scale."""
        if self._state is None or self._task is None:
            return GraderResult(task_id="unknown", score=0.0,
                                cves_resolved=0, total_cves=0,
                                compatibility_errors=0, steps_taken=0)

        total = self._state.total_cves_at_start
        resolved = len(self._resolved_cves)
        active = self._count_active_cves()
        conflicts = self._count_active_conflicts()  # live check

        # Base score: fraction of CVEs resolved
        if total == 0:
            cve_score = 1.0
        else:
            cve_score = resolved / total

        # Penalty for unresolved conflicts (up to -0.3)
        conflict_penalty = min(0.3, conflicts * 0.1)

        # Efficiency bonus: if solved in fewer steps
        max_steps = self._state.max_steps
        steps = self._state.step_count
        efficiency = max(0.0, (max_steps - steps) / max_steps) * 0.1

        score = max(0.0, min(1.0, cve_score - conflict_penalty + (efficiency if active == 0 else 0)))

        return GraderResult(
            task_id=self._state.task_id,
            score=round(score, 4),
            cves_resolved=resolved,
            total_cves=total,
            compatibility_errors=conflicts,
            steps_taken=steps,
            breakdown={
                "cve_score": round(cve_score, 4),
                "conflict_penalty": round(-conflict_penalty, 4),
                "efficiency_bonus": round(efficiency if active == 0 else 0, 4),
            },
            passed=(active == 0 and conflicts == 0),
        )

    # ── Private helpers ─────────────────────────────────────────────────────

    def _count_active_cves(self) -> int:
        count = 0
        for pkg, ver in self._requirements.items():
            count += len(get_cves_for_package(pkg, ver))
        return count

    def _active_cve_objects(self) -> List[CVEInfo]:
        result = []
        for pkg, ver in self._requirements.items():
            for cve in get_cves_for_package(pkg, ver):
                result.append(CVEInfo(**cve))
        return result

    def _build_observation(self, reward: float, feedback: str) -> DepVulnObservation:
        active_cves = self._active_cve_objects()
        # Suggest available safe versions for vulnerable packages
        suggestions: Dict[str, List[str]] = {}
        for cve in active_cves:
            pkg = cve.package
            if pkg not in suggestions:
                suggestions[pkg] = AVAILABLE_VERSIONS.get(pkg, [])

        return DepVulnObservation(
            requirements=dict(self._requirements),
            active_cves=active_cves,
            resolved_cves=list(self._resolved_cves),
            introduced_errors=list(self._compatibility_errors),
            available_versions=suggestions,
            last_action_feedback=feedback,
            done=self._state.done if self._state else False,
            reward=reward,
            step_count=self._state.step_count if self._state else 0,
        )

    def _apply_reward(self, reward_obj: DepVulnReward, feedback: str):
        total = (
            reward_obj.cve_resolution_bonus
            + reward_obj.compatibility_penalty
            + reward_obj.time_penalty
            + reward_obj.completion_bonus
            + reward_obj.invalid_action_penalty
        )
        reward_obj.total = round(total, 4)
        self._cumulative_reward += total

        if self._state:
            self._state.resolved_cves_count = len(self._resolved_cves)
            self._state.active_cves_count = self._count_active_cves()
            self._state.cumulative_reward = self._cumulative_reward

        obs = self._build_observation(reward=total, feedback=feedback)
        done = obs.done
        return obs, total, done, {"reward_breakdown": reward_obj.model_dump()}

    def _finalize(self, reward_obj: DepVulnReward, feedback: str):
        if self._state:
            self._state.done = True
        return self._apply_reward(reward_obj, feedback)
