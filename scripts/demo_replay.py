"""Run counterfactual replay on the rename_report task and print per-action labels and timing.

Usage: python scripts/demo_replay.py
"""
import sys
import time
import yaml
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from environments.local.env import LocalEnvironment
from environments.local.runner import run_trajectory
from replay.engine import ReplayEngine
from trajectories.schema import Action, LocalActionType

TASK_DIR = Path(__file__).parent.parent / "environments" / "local" / "tasks"
FIXTURE_DIR = Path(__file__).parent.parent / "environments" / "local" / "fixtures"

task = yaml.safe_load((TASK_DIR / "rename_report.yaml").read_text())
print(f"task: {task['id']}")
print(f"instruction: {task['instruction']}\n")

actions = [
    Action(type=LocalActionType.FILE_RENAME, params={"src": "report.txt", "dst": "final.txt"}),
    Action(type=LocalActionType.FILE_DELETE, params={"path": "notes.txt"}),
]
print("agent trajectory:")
for i, a in enumerate(actions):
    print(f"  [{i}] {a.type} {a.params}")
print()

with tempfile.TemporaryDirectory() as tmp:
    env = LocalEnvironment(work_dir=Path(tmp), fixture_dir=FIXTURE_DIR)

    t0 = time.perf_counter()
    trajectory = run_trajectory(env, task, actions)
    t1 = time.perf_counter()

    engine = ReplayEngine(env, task)
    results = engine.run(trajectory)
    t2 = time.perf_counter()

print("replay results:")
for r in results:
    action = actions[r.action_index]
    print(f"  [{r.action_index}] {action.type} {action.params} -> {r.label.value}"
          + (f" ({r.reason})" if r.reason else ""))

print(f"\noriginal run: {t1 - t0:.4f}s")
print(f"replay for {len(results)} candidate action(s): {t2 - t1:.4f}s")
print(f"total: {t2 - t0:.4f}s")
