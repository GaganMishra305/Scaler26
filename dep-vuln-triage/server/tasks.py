"""
Task definitions: easy → medium → hard.
Each task specifies an initial requirements set and the expected solution.
"""

from typing import Dict, List

TASKS: Dict[str, dict] = {
    "task_easy": {
        "id": "task_easy",
        "name": "Single Package Fix",
        "difficulty": "easy",
        "description": (
            "A Python service uses `requests==2.28.0`. A recent security audit "
            "flagged CVE-2023-32681 (Proxy-Authorization header leak on redirect). "
            "Your goal: update the requirements so no CVEs remain. "
            "No transitive conflicts exist for this task."
        ),
        "initial_requirements": {
            "requests": "2.28.0",
            "flask": "2.3.0",
            "click": "8.1.3",
        },
        "max_steps": 5,
        "target_cve_count": 0,
    },
    "task_medium": {
        "id": "task_medium",
        "name": "Multi-Package Triage with Transitive Conflict",
        "difficulty": "medium",
        "description": (
            "A data pipeline has 3 vulnerable packages: requests==2.28.0 "
            "(CVE-2023-32681), pillow==9.5.0 (CVE-2023-44271, CVE-2023-50447), "
            "and cryptography==40.0.0 (CVE-2023-38325). "
            "Fixing pillow requires numpy>=1.23.0, but numpy==1.21.0 is pinned. "
            "You must resolve all CVEs AND fix the transitive conflict."
        ),
        "initial_requirements": {
            "requests": "2.28.0",
            "pillow": "9.5.0",
            "cryptography": "40.0.0",
            "numpy": "1.21.0",
            "scipy": "1.10.0",
        },
        "max_steps": 10,
        "target_cve_count": 0,
    },
    "task_hard": {
        "id": "task_hard",
        "name": "Full Dependency Graph Audit",
        "difficulty": "hard",
        "description": (
            "A production web application has 6 CVEs across 5 packages. "
            "requests==2.28.0 (CVE-2023-32681), "
            "pillow==9.5.0 (CVE-2023-44271, CVE-2023-50447), "
            "cryptography==40.0.0 (CVE-2023-38325), "
            "django==4.2.1 (CVE-2023-36053, CVE-2023-43665), "
            "aiohttp==3.9.0 (CVE-2024-23334, CVE-2024-27306). "
            "Multiple transitive conflicts exist: "
            "pillow fix requires numpy>=1.23.0 (numpy==1.21.0 is pinned), "
            "django fix requires sqlparse>=0.3.1 (sqlparse==0.3.0 is pinned), "
            "aiohttp fix requires yarl>=1.9.0 (yarl==1.8.0 is pinned). "
            "Resolve all CVEs and all transitive conflicts."
        ),
        "initial_requirements": {
            "requests": "2.28.0",
            "pillow": "9.5.0",
            "cryptography": "40.0.0",
            "django": "4.2.1",
            "aiohttp": "3.9.0",
            "numpy": "1.21.0",
            "sqlparse": "0.3.0",
            "yarl": "1.8.0",
            "celery": "5.3.0",
            "gunicorn": "21.2.0",
        },
        "max_steps": 20,
        "target_cve_count": 0,
    },
}


def get_task(task_id: str) -> dict:
    if task_id not in TASKS:
        raise ValueError(f"Unknown task_id: {task_id}. Valid: {list(TASKS.keys())}")
    return TASKS[task_id]


def list_tasks() -> List[dict]:
    return [
        {
            "id": t["id"],
            "name": t["name"],
            "difficulty": t["difficulty"],
            "description": t["description"],
            "max_steps": t["max_steps"],
        }
        for t in TASKS.values()
    ]
