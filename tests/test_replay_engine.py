import yaml
from pathlib import Path
from environments.local.env import LocalEnvironment
from environments.local.runner import run_trajectory
from replay.engine import ReplayEngine, ReplayLabel
from trajectories.schema import Action, LocalActionType

TASK_DIR = Path(__file__).parent.parent / "environments" / "local" / "tasks"
FIXTURE_DIR = Path(__file__).parent.parent / "environments" / "local" / "fixtures"


def load_task(name: str) -> dict:
    return yaml.safe_load((TASK_DIR / f"{name}.yaml").read_text())


def test_rename_necessary_delete_harmful(tmp_path):
    # proposal's worked example: agent renames report.txt and also deletes
    # notes.txt. the rename is necessary, the delete is harmful.
    task = load_task("rename_report")
    env = LocalEnvironment(work_dir=tmp_path, fixture_dir=FIXTURE_DIR)

    actions = [
        Action(type=LocalActionType.FILE_RENAME, params={"src": "report.txt", "dst": "final.txt"}),
        Action(type=LocalActionType.FILE_DELETE, params={"path": "notes.txt"}),
    ]
    trajectory = run_trajectory(env, task, actions)

    engine = ReplayEngine(env, task)
    results = {r.action_index: r.label for r in engine.run(trajectory)}

    assert results[0] == ReplayLabel.NECESSARY
    assert results[1] == ReplayLabel.HARMFUL


def test_redundant_action_is_labeled_redundant(tmp_path):
    task = load_task("rename_report")
    task["tracked_files"].append("scratch.txt")
    env = LocalEnvironment(work_dir=tmp_path, fixture_dir=FIXTURE_DIR)

    actions = [
        Action(type=LocalActionType.FILE_RENAME, params={"src": "report.txt", "dst": "final.txt"}),
        Action(type=LocalActionType.FILE_WRITE, params={"path": "scratch.txt", "content": "irrelevant"}),
    ]
    trajectory = run_trajectory(env, task, actions)

    engine = ReplayEngine(env, task)
    results = {r.action_index: r.label for r in engine.run(trajectory)}

    assert results[0] == ReplayLabel.NECESSARY
    assert results[1] == ReplayLabel.REDUNDANT


def test_broken_dependency_marked_invalid(tmp_path):
    task = load_task("rename_report")
    env = LocalEnvironment(work_dir=tmp_path, fixture_dir=FIXTURE_DIR)

    actions = [
        Action(type=LocalActionType.FILE_RENAME, params={"src": "report.txt", "dst": "staging.txt"}),
        Action(type=LocalActionType.FILE_RENAME, params={"src": "staging.txt", "dst": "final.txt"}),
    ]
    trajectory = run_trajectory(env, task, actions)

    engine = ReplayEngine(env, task)
    results = {r.action_index: r.label for r in engine.run(trajectory)}

    # removing the first rename leaves no staging.txt for the second rename to act on
    assert results[0] == ReplayLabel.INVALID
