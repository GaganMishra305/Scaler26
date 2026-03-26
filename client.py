"""
HTTP client for the Dependency Vulnerability Triage environment.
Compatible with both sync and async usage.
"""

import json
from typing import Optional, Tuple
import requests as http_requests

from models import DepVulnAction, DepVulnObservation, DepVulnState, GraderResult


class DepVulnEnv:
    """
    Sync HTTP client for the Dependency Vulnerability Triage environment.

    Usage:
        env = DepVulnEnv(base_url="http://localhost:8000")
        obs = env.reset(task_id="task_medium")
        obs, reward, done, info = env.step(
            DepVulnAction(task_id="task_medium", package="requests", version="2.31.0")
        )
        state = env.state()
        grade = env.grade()
    """

    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def reset(self, task_id: str = "task_easy") -> DepVulnObservation:
        resp = http_requests.post(
            f"{self.base_url}/reset",
            json={"task_id": task_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return DepVulnObservation(**resp.json())

    def step(self, action: DepVulnAction) -> Tuple[DepVulnObservation, float, bool, dict]:
        resp = http_requests.post(
            f"{self.base_url}/step",
            json=action.model_dump(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return (
            DepVulnObservation(**data["observation"]),
            data["reward"],
            data["done"],
            data["info"],
        )

    def state(self) -> DepVulnState:
        resp = http_requests.get(f"{self.base_url}/state", timeout=self.timeout)
        resp.raise_for_status()
        return DepVulnState(**resp.json())

    def grade(self) -> GraderResult:
        resp = http_requests.get(f"{self.base_url}/grader", timeout=self.timeout)
        resp.raise_for_status()
        return GraderResult(**resp.json())

    def health(self) -> dict:
        resp = http_requests.get(f"{self.base_url}/health", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def tasks(self) -> dict:
        resp = http_requests.get(f"{self.base_url}/tasks", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()
