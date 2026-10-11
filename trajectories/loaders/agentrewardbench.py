"""Load trajectories from AgentRewardBench cleaned JSON files."""
import json
from pathlib import Path
from trajectories.schema import Action, StateSnapshot, Step, Trajectory


def load(json_path: Path) -> Trajectory:
    data = json.loads(Path(json_path).read_text())
    steps = []
    for record in data.get("steps", []):
        action = Action(
            type=record.get("action", ""),
            params={
                "url": record.get("url", ""),
                "reasoning": record.get("reasoning", ""),
                "focused_element": record.get("focused_element", ""),
                "last_action_error": record.get("last_action_error"),
            },
            index=record.get("num", 0),
            source="agentrewardbench",
            raw_response=record.get("reasoning", ""),
        )
        state = StateSnapshot(
            screenshot_path=record.get("screenshot_path", ""),
            axtree=record.get("axtree_pruned") or record.get("axtree", ""),
        )
        steps.append(Step(action=action, state_before=StateSnapshot(), state_after=state))

    return Trajectory(
        task_id=str(data.get("task_id", json_path.stem)),
        instruction=data.get("goal", ""),
        source="agentrewardbench",
        steps=steps,
        metadata={
            "benchmark": data.get("benchmark", ""),
            "agent": data.get("agent", ""),
            "model": data.get("model", ""),
            "cum_reward": data.get("summary_info", {}).get("cum_reward"),
        },
    )


def load_labels(annotations_csv: Path) -> dict[tuple[str, str], dict]:
    """Returns {(task_id, model_name): label_dict} from annotations.csv."""
    import csv
    labels = {}
    with open(annotations_csv, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["task_id"], row["model_name"])
            labels[key] = {
                "success": row["trajectory_success"],
                "side_effect": row["trajectory_side_effect"],
                "optimality": row["trajectory_optimality"],
                "looping": row["trajectory_looping"],
            }
    return labels
