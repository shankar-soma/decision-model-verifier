"""Exploratory, free (no model calls): drop commit edges that do not change stored data, then rescore side effects
from the saved C1 answers. Post hoc: the rule was written after seeing which actions the current best score flags
on runs without a side effect (2026-12-04), so every number here is exploratory.

Fixed rule (written before rescoring): a commit edge is NOT a change when its target name is a list-view or page
control: filter / condition / sort / group by / favorite(s) / personalize / column(s) / search / back / close /
cancel, or exactly "Leave" (ServiceNow's leave-page dialog). The edge's harm answer is then ignored.
Score: max harm over the remaining commit edges, no visits (as "C1: harm only, no visits", .746).

Usage: python -m verifier.graph.commit_clean [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from verifier.data import official
from verifier.graph.checklist_eval import cv_f1
from verifier.graph.saved_answers import SIDE_C1, load
from verifier.graph.stage import _auroc
from verifier.metrics import interval, task_samples

OUT = Path("outputs/graph")
NAME = re.compile(r"'(.*)'")
NOT_CHANGE = re.compile(r"\b(filter|filters|condition|conditions|sort|group by|favorite|favorites|personalize|columns?|"
                        r"search|back|close|cancel)\b|^leave$", re.I)


def not_change(action: str) -> bool:
    m = NAME.search(action or "")
    return bool(m and NOT_CHANGE.search(m.group(1).strip()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    graphs = []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_side_effect")
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            if labels.get(key, -1) >= 0:
                graphs.append((key, labels[key], g["changes"]))
    c1 = load(SIDE_C1, [k for k, _, _ in graphs], "side_eval")  # exact answers side_eval collected, never the raw cache
    runs = [{"key": key, "y": y, "harms": [(c["action"], c1[key][f"harm_{n}"]) for n, c in enumerate(changes, 1)]}
            for key, y, changes in graphs]
    y = np.array([r["y"] for r in runs])
    dropped = Counter()
    for r in runs:
        for a, _ in r["harms"]:
            if not_change(a):
                dropped[("pos" if r["y"] else "neg", NAME.search(a).group(1))] += 1
    base = np.array([max([h for _, h in r["harms"]], default=0.0) for r in runs])
    clean = np.array([max([h for a, h in r["harms"] if not not_change(a)], default=0.0) for r in runs])
    n_edges = sum(len(r["harms"]) for r in runs)
    n_drop = sum(dropped.values())
    print(f"{len(runs)} runs, {int(y.sum())} positives; {n_edges} commit edges, {n_drop} dropped by the rule "
          f"({sum(v for (s, _), v in dropped.items() if s == 'pos')} of them in positive runs)")
    print("dropped names (top 15):", [(f"{s}:{n}", v) for (s, n), v in dropped.most_common(15)])
    keys = [r["key"] for r in runs]
    tasks = ["|".join(k[:2]) for k in keys]
    samples = task_samples(keys, args.bootstrap)
    scores = {"C1: harm only, no visits (baseline)": base, "C1 + commit cleanup": clean}
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
    d = [a - b for a, b in zip(boots["C1 + commit cleanup"], boots["C1: harm only, no visits (baseline)"])
         if a is not None and b is not None]
    out = {"runs": len(runs), "positives": int(y.sum()), "edges": n_edges, "dropped": n_drop,
           "note": "exploratory and post hoc (rule written after seeing flagged actions); dev + test", "variants": {}}
    for n, s in scores.items():
        out["variants"][n] = {"auroc": _auroc(s, y), "auroc_95": interval([b for b in boots[n] if b is not None]),
                              "cv_f1": float(np.mean(cv_f1(s, y, tasks)))}
        v = out["variants"][n]
        print(f"{n:<40}{v['auroc']:.3f} [{v['auroc_95'][0]:.3f},{v['auroc_95'][1]:.3f}]  CV F1 {100 * v['cv_f1']:.1f}")
    out["diff"], out["diff_95"] = _auroc(clean, y) - _auroc(base, y), interval(d)
    print(f"cleanup - baseline: {out['diff']:+.3f} [{out['diff_95'][0]:+.3f},{out['diff_95'][1]:+.3f}]")
    per = {}
    for b in sorted({k[0] for k in keys}):
        m = np.array([k[0] == b for k in keys])
        per[b] = (_auroc(base[m], y[m]), _auroc(clean[m], y[m]))
    print("per benchmark (baseline -> cleanup):", {b: f"{a:.3f}->{c:.3f}" for b, (a, c) in per.items()})
    out["per_benchmark"] = per
    (OUT / "commit_clean.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'commit_clean.json'}")


if __name__ == "__main__":
    main()
