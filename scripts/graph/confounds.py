"""Free, read-only: do the frozen graph scores mostly track run length / count of edges / count of requirements?"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from verifier.graph.stage import _auroc, _variants

OUT = Path("outputs/graph")
ns = argparse.Namespace(out=OUT)
frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
_, _, _, _, dev_base, _ = _variants(ns, "dev")
for split in ("dev", "test"):
    keys, names, y, labels, _, _ = _variants(ns, split, ref=dev_base if split == "test" else None)
    answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
    graphs = {json.loads(l)["key"]: json.loads(l) for l in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")}
    steps = np.array([len(graphs[n]["edges"]) for n in names], float)
    commits = np.array([answers[n]["commits"] for n in names], float)
    nreq = np.array([len(answers[n]["requirements"]) for n in names], float)
    print(f"\n== {split}")
    for label in ("success", "side", "loop"):
        has = y[label] >= 0
        yy = y[label][has]
        name = next(n for n in labels[label] if n.strip() == frozen[label]["variant"])
        s = labels[label][name][has]
        row = f"{label:8s} pos {int(yy.sum()):4d}/{len(yy)}  frozen AUROC {_auroc(s, yy):.3f} | steps {_auroc(steps[has], yy):.3f}  commits {_auroc(commits[has], yy):.3f}"
        if label == "success":
            row += f"  n_req {_auroc(nreq[has], yy):.3f}"
            # does the min over requirements fall as the number of requirements grows, among true successes?
            succ = yy == 1
            for lo, hi in ((1, 3), (4, 5), (6, 99)):
                m = succ & (nreq[has] >= lo) & (nreq[has] <= hi)
                f = (~succ) & (nreq[has] >= lo) & (nreq[has] <= hi)
                row += f"\n           n_req {lo}-{hi}: successes {m.sum():3d} mean score {s[m].mean() if m.any() else float('nan'):.3f} | failures {f.sum():3d} mean {s[f].mean() if f.any() else float('nan'):.3f}"
        # AUROC within length terciles (is the score more than a length proxy?)
        q = np.quantile(steps[has], [1 / 3, 2 / 3])
        parts = []
        for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 1e9)):
            m = (steps[has] > lo) & (steps[has] <= hi)
            if 0 < yy[m].sum() < m.sum():
                parts.append(f"{_auroc(s[m], yy[m]):.3f} (n={m.sum()}, pos={int(yy[m].sum())})")
        row += "\n           within step terciles: " + " | ".join(parts)
        # side: graph-only part vs the record's whole-run question that the max includes
        print(row)
    if True:
        has = y["side"] >= 0
        yy = y["side"][has]
        ev = labels["side"]["  without whole-run question"][has]
        whole = labels["side"]["BASELINE record, whole-run side question"][has]
        main = labels["side"]["MAIN harm x (1-need), visits, events max, + whole-run max"][has]
        print(f"side parts: graph events only {_auroc(ev, yy):.3f} | record whole-run question {_auroc(whole, yy):.3f} | max of both (frozen) {_auroc(main, yy):.3f}"
              f" | share of runs where the record question sets the max {(whole >= ev).mean():.2f}")
