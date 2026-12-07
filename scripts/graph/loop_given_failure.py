"""Looping AUROC on unsuccessful test runs only (free: saved scores, no model calls).

93% of looping runs fail, so part of any looping AUROC can come from telling failures from successes. Scoring only the
runs that failed asks whether a score finds loops rather than failure. Added after the methods audit; exploratory
(another use of test).

Usage (from the repository root): python scripts/graph/loop_given_failure.py
Writes results/graph/loop_given_failure.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verifier.data import official, read_jsonl  # noqa: E402
from verifier.metrics import auroc  # noqa: E402

PROMPT = "neutral_reasoned"


def main() -> None:
    success, loop = official("test"), official("test", "trajectory_looping")
    answers = json.loads((ROOT / "results" / "graph" / "answers_test.json").read_text(encoding="utf-8"))
    runs = {tuple(r["key"]): r for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl")}
    record = {r["id"]: r["values"]["success"] for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl")}

    def frozen(a: dict) -> float:  # the frozen looping variant: Jev-confirmed segments, wording 1; else the whole-run question
        return max(s["values"][0] for s in a["loop_segments"]) if a["loop_segments"] else a["wordings"][0]["loop_run"]

    keys = list(loop)
    scores = {
        "frozen graph, wording 1": [frozen(answers["|".join(k)]) for k in keys],
        "midterm rule: repeated three-action sequences (count)": [float(np.expm1(runs[k]["features"]["repeated_ngrams"])) for k in keys],
        "detector (a), no model (0/1)": [float(bool(answers["|".join(k)]["detectors"]["a"])) for k in keys],
        "1 - success (record)": [1 - record[runs[k]["ids"][f"jev|record|main|{PROMPT}"]] for k in keys],
    }
    failed = [i for i, k in enumerate(keys) if not success[k]]
    result = {"note": "exploratory: test already used; saved scores only", "runs": len(keys), "looping": sum(loop.values()),
              "failed_runs": len(failed), "looping_among_failed": sum(loop[keys[i]] for i in failed), "auroc": {}}
    for name, s in scores.items():
        result["auroc"][name] = {"all": auroc([(s[i], loop[k]) for i, k in enumerate(keys)]),
                                 "failed_only": auroc([(s[i], loop[keys[i]]) for i in failed])}
        print(f"{name:56s} all {result['auroc'][name]['all']:.3f}   failed runs only {result['auroc'][name]['failed_only']:.3f}")
    out = ROOT / "results" / "graph" / "loop_given_failure.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{result['failed_runs']} failed runs, {result['looping_among_failed']} of them looping. Wrote {out}")


if __name__ == "__main__":
    main()
