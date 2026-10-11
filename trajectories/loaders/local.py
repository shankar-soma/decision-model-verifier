"""Load/save trajectories recorded by the local controlled environment."""
import json
from pathlib import Path
from dataclasses import asdict
from trajectories.schema import Action, StateSnapshot, Step, Trajectory


def save(trajectory: Trajectory, out_path: Path) -> None:
    Path(out_path).write_text(json.dumps(asdict(trajectory), indent=2))


def load(json_path: Path) -> Trajectory:
    data = json.loads(Path(json_path).read_text())
    steps = []
    for s in data["steps"]:
        action = Action(**s["action"])
        steps.append(Step(
            action=action,
            state_before=StateSnapshot(**s["state_before"]),
            state_after=StateSnapshot(**s["state_after"]),
            reward=s.get("reward", 0.0),
        ))
    return Trajectory(
        task_id=data["task_id"],
        instruction=data["instruction"],
        source=data["source"],
        initial_state=StateSnapshot(**data["initial_state"]),
        steps=steps,
        final_state=StateSnapshot(**data["final_state"]),
        metadata=data.get("metadata", {}),
    )
