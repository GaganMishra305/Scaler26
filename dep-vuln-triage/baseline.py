"""
Baseline inference script for the Dependency Vulnerability Triage environment.

Uses the OpenAI API client (as required by the hackathon spec).
Reads OPENAI_API_KEY from environment variables.

Usage:
    python baseline.py                          # run all 3 tasks
    python baseline.py --task task_easy         # run one task
    python baseline.py --model gpt-4o           # use a different model
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from openai import OpenAI
from server.environment import DepVulnEnvironment
from server.tasks import TASKS
from models import DepVulnAction


SYSTEM_PROMPT = """You are a Python security engineer performing dependency vulnerability triage.

You will receive a JSON observation containing:
- "requirements": current package versions (dict)
- "active_cves": list of CVEs still present, each with package, id, description, fix_version
- "available_versions": suggested safe versions for each vulnerable package
- "last_action_feedback": feedback from your last action
- "resolved_cves": CVE IDs already fixed

Your job: propose ONE package version upgrade per turn to resolve CVEs.

Respond ONLY with a valid JSON action object:
{
  "task_id": "<task_id>",
  "package": "<package_name>",
  "version": "<target_version>",
  "done": false
}

Rules:
1. Only upgrade packages that have active CVEs or transitive conflicts
2. Use the "fix_version" or higher from active_cves
3. Watch for compatibility conflicts in "introduced_errors" — fix transitive deps too
4. Set "done": true when you believe all CVEs are resolved
5. Return ONLY the JSON, no explanation
"""


def run_baseline_on_task(
    task_id: str,
    model: str = "gpt-4o-mini",
    api_key: str = None,
    verbose: bool = False,
) -> tuple[float, int, dict]:
    """
    Run the baseline agent on a single task.
    Returns: (score, steps_taken, details_dict)
    """
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set")

    client = OpenAI(api_key=api_key)
    env = DepVulnEnvironment()
    obs = env.reset(task_id=task_id)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Task: {task_id}")
        print(f"Initial CVEs: {len(obs.active_cves)}")
        print(f"Initial requirements: {obs.requirements}")

    conversation = []
    max_steps = TASKS[task_id]["max_steps"]
    done = False
    steps = 0
    last_obs = obs

    while not done and steps < max_steps:
        # Build user message from current observation
        obs_payload = {
            "requirements": last_obs.requirements,
            "active_cves": [
                {
                    "id": c.id,
                    "package": c.package,
                    "description": c.description,
                    "severity": c.severity,
                    "fix_version": c.fix_version,
                }
                for c in last_obs.active_cves
            ],
            "available_versions": last_obs.available_versions,
            "last_action_feedback": last_obs.last_action_feedback,
            "resolved_cves": last_obs.resolved_cves,
            "introduced_errors": last_obs.introduced_errors,
        }

        conversation.append({
            "role": "user",
            "content": json.dumps(obs_payload, indent=2),
        })

        # Call the LLM
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation,
                temperature=0.0,
                max_tokens=256,
            )
            raw_reply = response.choices[0].message.content.strip()
        except Exception as e:
            if verbose:
                print(f"API error: {e}")
            break

        conversation.append({"role": "assistant", "content": raw_reply})

        # Parse action
        try:
            # Strip markdown fences if present
            clean = raw_reply.replace("```json", "").replace("```", "").strip()
            action_dict = json.loads(clean)
            action_dict["task_id"] = task_id  # ensure correct task
            action = DepVulnAction(**action_dict)
        except Exception as e:
            if verbose:
                print(f"Failed to parse action: {raw_reply!r} — {e}")
            # Send a penalty step
            action = DepVulnAction(task_id=task_id, done=True)

        # Step environment
        try:
            obs_result, reward, done, info = env.step(action)
            last_obs = obs_result
            steps += 1

            if verbose:
                print(f"Step {steps}: {action.package}=={action.version} | "
                      f"reward={reward:.3f} | CVEs left={len(obs_result.active_cves)}")
                if obs_result.introduced_errors:
                    print(f"  Conflicts: {obs_result.introduced_errors}")

        except RuntimeError as e:
            if verbose:
                print(f"Env error: {e}")
            break

    # Grade the final state
    result = env.grade()
    if verbose:
        print(f"\nFinal score: {result.score:.4f}")
        print(f"CVEs resolved: {result.cves_resolved}/{result.total_cves}")
        print(f"Compatibility errors: {result.compatibility_errors}")
        print(f"Steps taken: {result.steps_taken}")
        print(f"Passed: {result.passed}")

    return result.score, steps, result.model_dump()


def main():
    parser = argparse.ArgumentParser(
        description="Run baseline agent against the Dep Vuln Triage environment"
    )
    parser.add_argument(
        "--task",
        choices=["task_easy", "task_medium", "task_hard", "all"],
        default="all",
        help="Which task(s) to run",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model to use",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print step-by-step details",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    task_ids = (
        ["task_easy", "task_medium", "task_hard"]
        if args.task == "all"
        else [args.task]
    )

    print(f"\nRunning baseline with model: {args.model}")
    print("=" * 60)

    all_results = {}
    for task_id in task_ids:
        score, steps, details = run_baseline_on_task(
            task_id=task_id,
            model=args.model,
            api_key=api_key,
            verbose=args.verbose,
        )
        all_results[task_id] = {"score": score, "steps": steps, "details": details}
        print(f"{task_id:15s} | score={score:.4f} | steps={steps:2d} | "
              f"passed={details['passed']}")

    print("=" * 60)
    avg = sum(r["score"] for r in all_results.values()) / len(all_results)
    print(f"Average score: {avg:.4f}")

    # Write results to file for reproducibility
    with open("baseline_results.json", "w") as f:
        json.dump({"model": args.model, "results": all_results, "average": avg}, f, indent=2)
    print(f"\nResults saved to baseline_results.json")

    return all_results


if __name__ == "__main__":
    main()
