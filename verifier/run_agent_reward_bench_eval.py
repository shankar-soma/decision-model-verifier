"""Runs our web judge on real AgentRewardBench trajectories and scores it the
same way score_judgments.py does, so the result is directly comparable to
data/baselines/agent_reward_bench/metrics_test.csv.

Paths differ between local Windows (C:/arb_data, sibling repo clone) and Colab
(Drive-mounted paths), so both are passed in rather than hardcoded.
"""
import csv
import sys
from pathlib import Path

from trajectories.loaders.agentrewardbench import load as load_trajectory
from verifier.web_judge import CascadeWebJudge

BENCHMARK = "assistantbench"

DEFAULT_ARB_REPO = Path(__file__).parent.parent.parent / "agent-reward-bench"
DEFAULT_ARB_DATA = Path("C:/arb_data")


def load_annotations(arb_repo: Path):
    path = arb_repo / "agent_reward_bench" / "data" / "annotations.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["benchmark"] == BENCHMARK]


def trajectory_path(row: dict, arb_data: Path) -> Path:
    return (
        arb_data / "cleaned" / row["benchmark"] / row["model_name"]
        / row["exp_name"] / f"{row['task_id']}.json"
    )


def run(
    judge,
    models: list[str] | None = None,
    limit: int | None = None,
    arb_repo: Path = DEFAULT_ARB_REPO,
    arb_data: Path = DEFAULT_ARB_DATA,
) -> dict:
    arb_repo, arb_data = Path(arb_repo), Path(arb_data)
    if str(arb_repo) not in sys.path:
        sys.path.insert(0, str(arb_repo))
    from agent_reward_bench.eval.metrics import accuracy, precision, recall, f1, numerize

    rows = load_annotations(arb_repo)
    if models:
        rows = [r for r in rows if r["model_name"] in models]
    if limit:
        rows = rows[:limit]

    web_judge = CascadeWebJudge(judge)
    results = []
    llm_calls = 0
    for row in rows:
        path = trajectory_path(row, arb_data)
        if not path.exists():
            continue
        trajectory = load_trajectory(path)
        predicted, used_llm = web_judge.verify(trajectory)
        llm_calls += int(used_llm)
        results.append({
            "task_id": row["task_id"],
            "model_name": row["model_name"],
            "human_label": row["trajectory_success"],
            "predicted_label": predicted,
            "used_llm": used_llm,
        })

    y_true = [numerize(r["human_label"]) for r in results]
    y_pred = [numerize(r["predicted_label"]) for r in results]

    metrics = {
        "accuracy": accuracy(y_true, y_pred, percentage=True),
        "precision": precision(y_true, y_pred, percentage=True),
        "recall": recall(y_true, y_pred, percentage=True),
        "f1": f1(y_true, y_pred, percentage=True),
        "total": len(results),
        "llm_calls": llm_calls,
        "llm_call_rate": round(llm_calls / len(results), 4) if results else 0,
    }
    return {"results": results, "metrics": metrics}
