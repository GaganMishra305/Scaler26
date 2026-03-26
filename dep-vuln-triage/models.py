"""
Typed Pydantic models for the Dependency Vulnerability Triage environment.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Action ──────────────────────────────────────────────────────────────────


class DepVulnAction(BaseModel):
    """
    One step: the agent proposes a version upgrade for a single package.

    Fields:
        task_id:     Which task this action belongs to.
        package:     Package name to upgrade (e.g. "requests").
        version:     Target version string (e.g. "2.31.0").
        done:        Agent signals end of episode (submit final state).
        metadata:    Optional free-form extras.
    """

    task_id: str
    package: str = ""
    version: str = ""
    done: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ── Observation ──────────────────────────────────────────────────────────────


class CVEInfo(BaseModel):
    id: str
    package: str
    description: str
    severity: str
    cvss: float
    affected_below: str
    fix_version: str


class DepVulnObservation(BaseModel):
    """
    What the agent sees after each step.

    Fields:
        requirements:         Current requirements dict {package: version}.
        active_cves:          CVEs still present in the environment.
        resolved_cves:        CVE IDs fixed so far this episode.
        introduced_errors:    Compatibility / version errors from last action.
        available_versions:   Suggested safe versions for each vulnerable pkg.
        last_action_feedback: Human-readable result of the last action.
        done:                 Whether the episode is complete.
        reward:               Reward for the last step.
        step_count:           How many steps taken so far.
        metadata:             Optional extras.
    """

    requirements: Dict[str, str] = Field(default_factory=dict)
    active_cves: List[CVEInfo] = Field(default_factory=list)
    resolved_cves: List[str] = Field(default_factory=list)
    introduced_errors: List[str] = Field(default_factory=list)
    available_versions: Dict[str, List[str]] = Field(default_factory=dict)
    last_action_feedback: str = ""
    done: bool = False
    reward: float = 0.0
    step_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ── State ────────────────────────────────────────────────────────────────────


class DepVulnState(BaseModel):
    """
    Episode-level metadata.
    """

    episode_id: str = ""
    task_id: str = ""
    step_count: int = 0
    total_cves_at_start: int = 0
    resolved_cves_count: int = 0
    active_cves_count: int = 0
    compatibility_errors_count: int = 0
    max_steps: int = 0
    cumulative_reward: float = 0.0
    done: bool = False


# ── Reward ───────────────────────────────────────────────────────────────────


class DepVulnReward(BaseModel):
    """
    Detailed reward breakdown for transparency.
    """

    cve_resolution_bonus: float = 0.0   # +0.25 per CVE resolved
    compatibility_penalty: float = 0.0  # -0.1 per conflict introduced
    time_penalty: float = 0.0           # -0.02 per step
    completion_bonus: float = 0.0       # +0.2 if all CVEs cleared this step
    invalid_action_penalty: float = 0.0 # -0.1 for unknown package/version
    total: float = 0.0


# ── Grader result ────────────────────────────────────────────────────────────


class GraderResult(BaseModel):
    task_id: str
    score: float = Field(ge=0.0, le=1.0)
    cves_resolved: int
    total_cves: int
    compatibility_errors: int
    steps_taken: int
    breakdown: Dict[str, float] = Field(default_factory=dict)
    passed: bool = False
