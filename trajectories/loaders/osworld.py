"""Load trajectories from OSWorld / OSWorld-V2 traj.jsonl files."""
import json
from pathlib import Path
from trajectories.schema import Action, StateSnapshot, Step, Trajectory


def load(traj_dir: Path, task_id: str, source: str = "osworld") -> Trajectory:
    traj_file = Path(traj_dir) / "traj.jsonl"
    steps = []
    with open(traj_file) as f:
        for i, line in enumerate(f):
            record = json.loads(line)
            action_raw = record.get("action", {})
            # action can be a dict or a pyautogui-style string
            if isinstance(action_raw, dict):
                atype = action_raw.pop("action_type", "UNKNOWN")
                params = action_raw
            else:
                atype = str(action_raw)
                params = {}
            action = Action(type=atype, params=params, index=i, source=source,
                            raw_response=record.get("response", ""))
            screenshot = record.get("screenshot_file", "")
            state = StateSnapshot(screenshot_path=str(Path(traj_dir) / screenshot) if screenshot else "")
            # state_before is unknown without re-running; use empty snapshot
            steps.append(Step(action=action, state_before=StateSnapshot(),
                              state_after=state, reward=float(record.get("reward", 0.0))))

    return Trajectory(
        task_id=task_id,
        instruction="",  # caller should set from task config
        source=source,
        steps=steps,
        metadata={"traj_dir": str(traj_dir)},
    )
