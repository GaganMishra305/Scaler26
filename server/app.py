"""
FastAPI server for the Dependency Vulnerability Triage OpenEnv environment.

Standard OpenEnv endpoints: /reset, /step, /state, /health, /ws
Hackathon-required endpoints: /tasks, /grader, /baseline
"""

import os
import json
import asyncio
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Make sure project root is importable
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from server.environment import DepVulnEnvironment
from server.tasks import list_tasks, TASKS
from models import DepVulnAction, DepVulnState


# ── Session store (WebSocket sessions) ─────────────────────────────────────

_sessions: Dict[str, DepVulnEnvironment] = {}
_default_env = DepVulnEnvironment()   # for stateless HTTP endpoints


# ── App ─────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Dependency Vulnerability Triage",
    description=(
        "OpenEnv environment where an AI agent learns to triage Python "
        "dependency vulnerabilities by proposing version upgrades."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Health ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "healthy", "environment": "dep-vuln-triage"}


# ── Standard OpenEnv endpoints (stateless HTTP) ─────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "task_easy"


@app.post("/reset")
def reset(req: ResetRequest = ResetRequest()):
    obs = _default_env.reset(task_id=req.task_id)
    return obs.model_dump()


@app.post("/step")
def step(action: DepVulnAction):
    try:
        obs, reward, done, info = _default_env.step(action)
        return {
            "observation": obs.model_dump(),
            "reward": reward,
            "done": done,
            "info": info,
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
def state():
    return _default_env.state().model_dump()


# ── Hackathon-required endpoints ─────────────────────────────────────────────

@app.get("/tasks")
def get_tasks():
    """Return all task definitions and the action schema."""
    return {
        "tasks": list_tasks(),
        "action_schema": {
            "type": "object",
            "description": "Propose a version upgrade for one package per step.",
            "fields": {
                "task_id": {
                    "type": "string",
                    "description": "Task identifier (task_easy | task_medium | task_hard)",
                    "required": True,
                },
                "package": {
                    "type": "string",
                    "description": "Package name to upgrade (e.g. 'requests')",
                    "required": True,
                },
                "version": {
                    "type": "string",
                    "description": "Target version string (e.g. '2.31.0')",
                    "required": True,
                },
                "done": {
                    "type": "boolean",
                    "description": "Set true to signal end of episode",
                    "required": False,
                    "default": False,
                },
            },
            "example": {
                "task_id": "task_easy",
                "package": "requests",
                "version": "2.31.0",
                "done": False,
            },
        },
    }


@app.get("/grader")
def grader():
    """Return the grader score for the current episode state."""
    result = _default_env.grade()
    return result.model_dump()


class BaselineRequest(BaseModel):
    task_ids: list = ["task_easy", "task_medium", "task_hard"]
    model: str = "gpt-4o-mini"


@app.post("/baseline")
def baseline(req: BaselineRequest = BaselineRequest()):
    """
    Run the baseline inference script against all specified tasks.
    Requires OPENAI_API_KEY to be set in the environment.
    Returns scores for each task.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY not set. Cannot run baseline.",
        )

    from baseline import run_baseline_on_task
    results = {}
    for task_id in req.task_ids:
        try:
            score, steps, details = run_baseline_on_task(
                task_id=task_id,
                model=req.model,
                api_key=api_key,
            )
            results[task_id] = {
                "score": score,
                "steps": steps,
                "details": details,
            }
        except Exception as e:
            results[task_id] = {"error": str(e), "score": 0.0}

    return {"baseline_results": results, "model": req.model}


# ── WebSocket (persistent session) ──────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_env = DepVulnEnvironment()
    session_id = id(session_env)

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"error": "Invalid JSON"})
                continue

            cmd = msg.get("command", "")

            if cmd == "reset":
                task_id = msg.get("task_id", "task_easy")
                obs = session_env.reset(task_id=task_id)
                await websocket.send_json({"observation": obs.model_dump()})

            elif cmd == "step":
                try:
                    action = DepVulnAction(**msg.get("action", {}))
                    obs, reward, done, info = session_env.step(action)
                    await websocket.send_json({
                        "observation": obs.model_dump(),
                        "reward": reward,
                        "done": done,
                        "info": info,
                    })
                except Exception as e:
                    await websocket.send_json({"error": str(e)})

            elif cmd == "state":
                await websocket.send_json({"state": session_env.state().model_dump()})

            elif cmd == "grade":
                await websocket.send_json({"grader": session_env.grade().model_dump()})

            else:
                await websocket.send_json({"error": f"Unknown command: {cmd}"})

    except WebSocketDisconnect:
        pass


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server.app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 8000)),
        workers=int(os.environ.get("WORKERS", 1)),
    )
