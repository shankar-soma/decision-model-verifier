"""Calibration of every success judge on test: Brier score and expected calibration error (ECE). Free: saved answers only.

The midterm plan promised calibration next to AUROC and F1. A judge is calibrated when its probabilities match how often
it is right: of the runs given 0.8, about 80% succeed. Brier is the mean squared error of the probability (lower is
better; always saying the success rate scores the "base rate" line). ECE splits the probabilities into 10 equal-width
bins and averages |mean probability - success rate| over the bins, weighted by their size. 95% intervals resample whole
tasks (`verifier.metrics.task_samples`), as everywhere else.

Usage (from the repository root):
  python scripts/calibration.py [--qwen-graph DIR]   # DIR: the qwen_graph --out folder, for Qwen on the graph text
Writes results/calibration.json and .txt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.combiner import VARIANTS, score_variant  # noqa: E402
from verifier.data import official, read_jsonl  # noqa: E402
from verifier.metrics import auroc, interval, task_samples  # noqa: E402
from verifier.pipeline import single_judges  # noqa: E402
from verifier.runner import Runner  # noqa: E402

BINS = 10


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray) -> float:
    which = np.minimum((p * BINS).astype(int), BINS - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).sum()
                     for b in range(BINS) if (which == b).any()) / len(p))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qwen-graph", type=Path, help="qwen_graph --out folder (holds test_responses.jsonl)")
    args = parser.parse_args()

    labels = official("test")
    keys = list(labels)
    y = np.array([labels[k] for k in keys], dtype=float)
    out = ROOT / "results" / "main"
    config = json.loads((out / "config.json").read_text())
    runner = Runner(SimpleNamespace(out=out, cleaned=None, llm_model=config["llm_model"], offline=True, mock=False))
    data = runner.collect_all(keys, config["prompts"])
    features = {k: runner.inputs.rows[k]["features"] for k in keys}

    names = {"LLM judge, raw (baseline)": "Qwen, raw", "LLM judge, record": "Qwen, record"}
    systems = {names.get(n, n): np.array([s[k] for k in keys]) for n, s in single_judges(data)}
    systems["Ours (full system)"] = score_variant(VARIANTS["Ours (full)"], config["variants"]["Ours (full)"], keys, data, features)[0]
    graph = json.loads((ROOT / "outputs" / "graph" / "answers_test.json").read_text())
    systems["Jev, graph (whole-run, wording 1)"] = np.array([graph["|".join(k)]["wordings"][0]["success"] for k in keys])
    if args.qwen_graph:
        saved = {tuple(r["key"]): r["p"] for r in read_jsonl(args.qwen_graph / "test_responses.jsonl")}
        systems["Qwen, graph"] = np.array([saved[k] for k in keys])

    samples = task_samples(keys, 2000)
    base = np.full_like(y, y.mean())
    result = {"note": "test split; Brier and ECE (10 equal-width bins) with task-bootstrap 95% intervals; saved answers only",
              "runs": len(y), "success_rate": float(y.mean()), "base_rate_brier": brier(base, y), "systems": {}}
    lines = [f"test: {len(y)} runs, success rate {y.mean():.3f}; always answering the rate gives Brier {brier(base, y):.3f}",
             f"{'judge':38s}{'AUROC':>7s}{'Brier':>8s}{'95% CI':>17s}{'ECE':>8s}{'95% CI':>17s}{'mean p':>8s}"]
    for name, p in systems.items():
        assert p.min() >= 0 and p.max() <= 1, name
        row = {"auroc": auroc(list(zip(p.tolist(), y.tolist()))), "brier": brier(p, y), "ece": ece(p, y),
               "brier_95": interval([brier(p[i], y[i]) for i in samples]), "ece_95": interval([ece(p[i], y[i]) for i in samples]),
               "mean_p": float(p.mean())}
        result["systems"][name] = row
        lines.append(f"{name:38s}{row['auroc']:7.3f}{row['brier']:8.3f}  [{row['brier_95'][0]:.3f}, {row['brier_95'][1]:.3f}]"
                     f"{row['ece']:8.3f}  [{row['ece_95'][0]:.3f}, {row['ece_95'][1]:.3f}]{row['mean_p']:8.3f}")
    print("\n".join(lines))
    (ROOT / "results" / "calibration.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (ROOT / "results" / "calibration.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote results/calibration.json and .txt")


if __name__ == "__main__":
    main()
