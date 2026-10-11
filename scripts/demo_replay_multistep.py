"""Run counterfactual replay on a 5-step pipeline: write, rename, move, copy, run.

Demonstrates cascading broken dependencies: removing an early action can
invalidate everything after it, which the engine reports as INVALID rather
than forcing a necessary/redundant/harmful label.

Usage: python scripts/demo_replay_multistep.py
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

task = yaml.safe_load((TASK_DIR / "multistep_file_pipeline.yaml").read_text())
print(f"task: {task['id']}")
print(f"instruction: {task['instruction'].strip()}\n")

actions = [
    Action(type=LocalActionType.FILE_WRITE, params={"path": "hello.txt", "content": "hello world!"}),
    Action(type=LocalActionType.FILE_RENAME, params={"src": "hello.txt", "dst": "hello_world.txt"}),
    Action(type=LocalActionType.FILE_RENAME, params={"src": "hello_world.txt", "dst": "test_move/hello_world.txt"}),
    Action(type=LocalActionType.FILE_COPY, params={"src": "test_move/hello_world.txt", "dst": "test_move/hello_world.py"}),
    Action(type=LocalActionType.SHELL, params={"cmd": [sys.executable, "test_move/hello_world.py"], "label": "run_py"}),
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
