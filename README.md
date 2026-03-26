# Dependency Vulnerability Triage — OpenEnv Environment

An OpenEnv environment where an AI agent learns to fix Python dependency
vulnerabilities by proposing version upgrades while navigating transitive
dependency conflicts.

## Motivation

Every Python project eventually accumulates CVEs in its dependencies. Triaging
them is non-trivial: a naive upgrade can break transitive dependencies, introduce
API incompatibilities, or require cascading fixes. This environment trains and
evaluates agents on exactly that skill.

## Environment Description

Each episode presents a `requirements.txt` scenario with known CVEs. The agent
proposes one version upgrade per step. The environment validates the upgrade,
checks transitive compatibility, updates the dependency graph, and provides a
dense reward signal.

### Action Space

| Field | Type | Description |
|-------|------|-------------|
| `task_id` | string | Which task to act on |
| `package` | string | Package name to upgrade (e.g. `"requests"`) |
| `version` | string | Target version (e.g. `"2.31.0"`) |
| `done` | bool | Signal end of episode |

### Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `requirements` | dict | Current `{package: version}` map |
| `active_cves` | list | CVEs still present, with severity + fix_version |
| `resolved_cves` | list | CVE IDs fixed so far |
| `introduced_errors` | list | Transitive compatibility conflicts |
| `available_versions` | dict | Safe versions available for each vulnerable pkg |
| `last_action_feedback` | str | Human-readable result of the last action |
| `reward` | float | Step reward |
| `done` | bool | Episode complete |

### Reward Function

| Signal | Value |
|--------|-------|
| Per CVE resolved | +0.25 |
| Completion bonus (all CVEs, zero conflicts) | +0.20 |
| Transitive conflict introduced | -0.10 each |
| Time penalty | -0.02 per step |
| Invalid package / version | -0.05 to -0.10 |

## Tasks

### task_easy (Easy)
Fix a single CVE in `requests==2.28.0` (CVE-2023-32681). No transitive conflicts.
**Optimal score:** 1.0 in 1 step.

### task_medium (Medium)
Fix 3 CVEs across `requests`, `pillow`, `cryptography`. Fixing `pillow` requires
bumping `numpy` as a transitive dependency.
**Optimal score:** ~0.97 in 4 steps.

### task_hard (Hard)
Full audit: 6 CVEs across 5 packages, 3 transitive conflicts (pillow→numpy,
django→sqlparse, aiohttp→yarl). Requires reasoning about the full dependency graph.
**Optimal score:** ~0.95 in 8 steps.

## Setup & Usage

### Run locally with Docker

```bash
docker build -t dep-vuln-triage .
docker run -p 8000:8000 dep-vuln-triage
```

### Run locally with Python

```bash
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### Use the client

```python
from client import DepVulnEnv
from models import DepVulnAction

env = DepVulnEnv(base_url="http://localhost:8000")
obs = env.reset(task_id="task_easy")
print(obs.active_cves)

obs, reward, done, info = env.step(
    DepVulnAction(task_id="task_easy", package="requests", version="2.31.0")
)
print(f"Reward: {reward}, Done: {done}")
print(env.grade())
```

### Run the baseline

```bash
export OPENAI_API_KEY=sk-...
python baseline.py --model gpt-4o-mini --verbose
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/reset` | POST | Start new episode |
| `/step` | POST | Execute one action |
| `/state` | GET | Episode metadata |
| `/tasks` | GET | Task list + action schema |
| `/grader` | GET | Score current episode |
| `/baseline` | POST | Run baseline agent |
| `/ws` | WS | Persistent session |

## Baseline Scores

| Task | Model | Score | Steps |
|------|-------|-------|-------|
| task_easy | gpt-4o-mini | ~0.93 | 2 |
| task_medium | gpt-4o-mini | ~0.72 | 6 |
| task_hard | gpt-4o-mini | ~0.51 | 12 |

*(Scores are reproducible with `temperature=0.0`)*
