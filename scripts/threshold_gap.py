"""How much does test F1 depend on where the cut sits inside its dev gap? (methods audit, finding 3; free, saved scores)

Every cut is the midpoint between two neighbouring dev scores (`verifier.metrics.best_threshold`). Any cut inside that
gap gives the same dev F1, so dev cannot choose between them, but test scores that fall inside the gap can change test
F1. For each reported method this prints test F1 at the reported cut and at both ends of the gap (accept scores above
the lower dev score; accept scores at or above the upper one), and how many test runs fall inside the gap.

Usage (from the repository root; needs outputs/graph unpacked: python -m verifier.graph.unpack):
  python scripts/threshold_gap.py
Writes results/threshold_gap.json and .txt. Exploratory: a reanalysis of saved test scores, no model calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.data import official, read_jsonl  # noqa: E402
from verifier.graph import stage  # noqa: E402
from verifier.metrics import best_threshold, prf  # noqa: E402
from verifier.runner import worst_change  # noqa: E402

PROMPT = "neutral_reasoned"


def gap_row(dev_s, dev_y, test_s, test_y, cut) -> dict:
    below, above = dev_s[dev_s < cut], dev_s[dev_s >= cut]
    lo = float(below.max()) if below.size else None
    hi = float(above.min()) if above.size else None
    f1 = lambda pred, y: 100 * prf(pred, y)["f1"]
    low_end = (test_s > lo) if lo is not None else np.ones_like(test_s, dtype=bool)  # loosest cut in the gap
    high_end = (test_s >= hi) if hi is not None else np.zeros_like(test_s, dtype=bool)  # strictest cut in the gap
    inside = ((test_s > (lo if lo is not None else -np.inf)) & (test_s < (hi if hi is not None else np.inf))).sum()
    dev_f1s = {f1(dev_s >= cut, dev_y), f1(dev_s > lo, dev_y) if lo is not None else None, f1(dev_s >= hi, dev_y) if hi is not None else None}
    assert len({round(v, 9) for v in dev_f1s if v is not None}) == 1, "dev F1 must be the same anywhere in the gap"
    row = {"cut": cut, "gap": [lo, hi], "dev_f1": f1(dev_s >= cut, dev_y), "test_f1_reported": f1(test_s >= cut, test_y),
           "test_f1_low_end": f1(low_end, test_y), "test_f1_high_end": f1(high_end, test_y), "test_runs_in_gap": int(inside),
           "refit_cut_matches": bool(np.isclose(best_threshold(dev_s, dev_y), cut))}
    row["test_f1_range"] = [min(row["test_f1_low_end"], row["test_f1_high_end"], row["test_f1_reported"]),
                            max(row["test_f1_low_end"], row["test_f1_high_end"], row["test_f1_reported"])]
    return row


def main() -> None:
    config = json.loads((ROOT / "results" / "main" / "config.json").read_text(encoding="utf-8"))
    runs = {tuple(r["key"]): r for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl")}
    answers = {}
    for kind in ("jev", "llm"):
        for r in read_jsonl(ROOT / "results" / "main" / f"{kind}_responses.jsonl"):
            answers[r["id"]] = r["values"]
    value = lambda kind, arm, qset, k: answers[runs[k]["ids"][f"{kind}|{arm}|{qset}|{PROMPT if qset in ('main', 'full') else ''}"]]
    full = lambda k: answers[runs[k]["ids"][f"jev|record|full|{PROMPT}"]]
    controls = {(tuple(r["key"]), r["qset"]): r["values"] for r in read_jsonl(ROOT / "results" / "controls" / "jev_responses.jsonl")}
    control_cuts = {q: v["threshold"] for q, v in json.loads((ROOT / "results" / "controls" / "frozen.json").read_text())["cutoffs"].items()}

    def stage1(split, column, score):
        labels = official(split, column)
        keys = list(labels)
        return np.array([score(k) for k in keys], dtype=float), np.array([labels[k] for k in keys])

    methods = {}
    succ = "trajectory_success"
    for name, kind, arm, cut in (("Jev, record", "jev", "record", config["baselines"]["Jev, record"]["threshold"]),
                                 ("Jev, truncated raw", "jev", "raw", config["baselines"]["Jev, raw"]["threshold"]),
                                 ("Qwen, truncated raw", "llm", "raw", config["baselines"]["LLM judge, raw (baseline)"]["threshold"]),
                                 ("Qwen, record", "llm", "record", config["baselines"]["LLM judge, record"]["threshold"])):
        f = lambda k, kind=kind, arm=arm: value(kind, arm, "main", k)["success"]
        methods[("success", name)] = (*stage1("dev", succ, f), *stage1("test", succ, f), cut)
    side = "trajectory_side_effect"
    methods[("side", "Jev, per-change questions, record")] = (
        *stage1("dev", side, lambda k: worst_change(full(k))), *stage1("test", side, lambda k: worst_change(full(k))),
        config["side_thresholds"]["Jev, per-change questions, record"])
    methods[("side", "Jev, whole run, benchmark wording, record")] = (
        *stage1("dev", side, lambda k: full(k)["side_effect"]), *stage1("test", side, lambda k: full(k)["side_effect"]),
        config["side_thresholds"]["Jev, whole-run question, record"])
    f = lambda k: controls[(k, "side_whole_unwanted")]["side_effect"]
    methods[("side", "Jev, whole run, per-change definition, record (control)")] = (
        *stage1("dev", side, f), *stage1("test", side, f), control_cuts["side_whole_unwanted"])
    f = lambda k: controls[(k, "loop_record")]["loop"]
    methods[("loop", "Jev, looping question, record (control)")] = (
        *stage1("dev", "trajectory_looping", f), *stage1("test", "trajectory_looping", f), control_cuts["loop_record"])

    # Graph verifier: recompute every saved variant score exactly as the test stage did.
    args = argparse.Namespace(out=ROOT / "outputs" / "graph")
    frozen = json.loads((ROOT / "results" / "graph" / "frozen_config.json").read_text(encoding="utf-8"))
    _, _, dev_y, dev_v, dev_base, _ = stage._variants(args, "dev")
    _, _, test_y, test_v, _, _ = stage._variants(args, "test", ref=dev_base)
    picks = {"success": [frozen["success"]["variant"], "graph, whole-run, wording 1 only"],
             "side": [frozen["side"]["variant"]], "loop": [frozen["loop"]["variant"]]}
    for label, names in picks.items():
        dh, th = dev_y[label] >= 0, test_y[label] >= 0
        for name in names:
            full_name = next(n for n in dev_v[label] if n.strip() == name)
            ds, ts = dev_v[label][full_name][dh], test_v[label][full_name][th]
            cut = frozen[label]["threshold"] if name == frozen[label]["variant"] else best_threshold(ds, dev_y[label][dh])
            tag = " (frozen)" if name == frozen[label]["variant"] else ""
            methods[(label, f"Graph, {name.strip()}{tag}")] = (ds, dev_y[label][dh], ts, test_y[label][th], cut)

    out, lines = {}, []
    lines.append(f"{'label':8s}{'method':62s}{'dev F1':>8s}{'reported':>10s}{'low end':>9s}{'high end':>10s}{'in gap':>8s}  gap")
    for (label, name), (ds, dy, ts, ty, cut) in methods.items():
        row = gap_row(ds, dy, ts, ty, cut)
        out.setdefault(label, {})[name] = row
        gap = "[{}, {}]".format(*("-" if g is None else f"{g:.4g}" for g in row["gap"]))
        lines.append(f"{label:8s}{name[:61]:62s}{row['dev_f1']:8.1f}{row['test_f1_reported']:10.1f}{row['test_f1_low_end']:9.1f}"
                     f"{row['test_f1_high_end']:10.1f}{row['test_runs_in_gap']:8d}  {gap}{'' if row['refit_cut_matches'] else '  (cut not refit from dev)'}")
    print("\n".join(lines))
    (ROOT / "results" / "threshold_gap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "results" / "threshold_gap.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote results/threshold_gap.json and .txt")


if __name__ == "__main__":
    main()
