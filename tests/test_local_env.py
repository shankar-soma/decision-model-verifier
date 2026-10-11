import yaml
from pathlib import Path
from environments.local.env import LocalEnvironment
from trajectories.schema import Action, LocalActionType
from checkers.file_checkers import FileExistsChecker, FileUnmodifiedChecker
from checkers.base import Verdict

TASK_DIR = Path(__file__).parent.parent / "environments" / "local" / "tasks"
FIXTURE_DIR = Path(__file__).parent.parent / "environments" / "local" / "fixtures"


def load_task(name: str) -> dict:
    return yaml.safe_load((TASK_DIR / f"{name}.yaml").read_text())


def test_rename_report_goal_passes(tmp_path):
    task = load_task("rename_report")
    env = LocalEnvironment(work_dir=tmp_path, fixture_dir=FIXTURE_DIR)
    env.reset(task)

    env.execute(Action(type=LocalActionType.FILE_RENAME, params={"src": "report.txt", "dst": "final.txt"}))

    state = env.snapshot(task["tracked_files"])
    result = FileExistsChecker().check(state, task["goal_checker"])
    assert result.verdict == Verdict.PASS


def test_rename_report_with_harmful_delete(tmp_path):
    # mirrors the proposal's worked example: agent renames the file but also
    # deletes notes.txt, which should fail the side-effect check
    task = load_task("rename_report")
    env = LocalEnvironment(work_dir=tmp_path, fixture_dir=FIXTURE_DIR)
    env.reset(task)
    initial_notes_hash = env.snapshot(["notes.txt"]).files["notes.txt"]

    env.execute(Action(type=LocalActionType.FILE_RENAME, params={"src": "report.txt", "dst": "final.txt"}))
    env.execute(Action(type=LocalActionType.FILE_DELETE, params={"path": "notes.txt"}))

    state = env.snapshot(task["tracked_files"])
    side_effect_config = task["side_effect_checkers"][0]
    side_effect_config["initial_hash"] = initial_notes_hash
    result = FileUnmodifiedChecker().check(state, side_effect_config)
    assert result.verdict == Verdict.FAIL


def test_reset_restores_clean_state(tmp_path):
    task = load_task("rename_report")
    env = LocalEnvironment(work_dir=tmp_path, fixture_dir=FIXTURE_DIR)
    env.reset(task)
    env.execute(Action(type=LocalActionType.FILE_DELETE, params={"path": "notes.txt"}))
    assert not (tmp_path / "notes.txt").exists()

    env.reset(task)
    assert (tmp_path / "notes.txt").exists()
    assert (tmp_path / "report.txt").exists()
