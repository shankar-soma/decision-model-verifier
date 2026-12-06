"""v2 text-only vs v2 + visual lines (same questions), on the runs answered in both. Free (saved answers only).

    python scripts/graph/v2vis_compare.py dev

Also reports the image-input-task slice and the runs whose renders actually gained visual lines.
"""
import json
import re
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from verifier.graph.stage import _auroc, _variants
from verifier.metrics import best_threshold, interval, prf, task_samples

OUT = Path("outputs/graph")
split = sys.argv[1]


def load(path):
    vals = defaultdict(lambda: defaultdict(list))
    for l in path.open(encoding="utf-8"):
        r = json.loads(l)
        for q, v in r["values"].items():
            vals[r["key"]][q].append(v)
    return {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in vals.items()}


A, B = load(OUT / "jev_responses_v2.jsonl"), load(OUT / "jev_responses_v2vis.jsonl")
keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split)
K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
both = np.array([k in A and k in B for k in K])
print(f"runs answered in both: {both.sum()} of {len(K)}")
goals = {json.loads(l)["key"]: json.loads(l)["goal"] for l in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")}
image_task = np.array([bool(re.search(r"url: '([^']+)'", goals.get(k, ""))) for k in K])


def feats(m):
    req = [v for q, v in m.items() if q.startswith("req_")]
    mn = min(req) if req else m["success"]
    return {"success: per-req min": mn, "success: whole-run": m["success"], "success: mean(whole,min)": (mn + m["success"]) / 2,
            "side: max harm over writes": max([v for q, v in m.items() if q.startswith("harm_W")], default=0.0)}


FA = [feats(A[k]) if k in A else None for k in K]
FB = [feats(B[k]) if k in B else None for k in K]
samples = task_samples(keys, 2000)
for name in FA[0]:
    lab = "success" if name.startswith("success") else "side"
    has = (y[lab] >= 0) & both
    yy = y[lab][has]
    pos = np.cumsum(has) - 1
    ls = [pos[i[has[i]]] for i in samples]
    a = np.array([f[name] if f else 0 for f in FA])[has]
    b = np.array([f[name] if f else 0 for f in FB])[has]
    d = [x - z for x, z in ((_auroc(b[i], yy[i]), _auroc(a[i], yy[i])) for i in ls) if x is not None and z is not None]
    lo, hi = interval(d)
    print(f"{name:28s} v2 {_auroc(a, yy):.3f} | v2+vision {_auroc(b, yy):.3f} | diff {_auroc(b, yy) - _auroc(a, yy):+.3f} "
          f"[{lo:+.3f},{hi:+.3f}] P>0 {np.mean([x > 0 for x in d]):.2f} | F1 {100 * prf(a >= best_threshold(a, yy), yy)['f1']:.1f} "
          f"-> {100 * prf(b >= best_threshold(b, yy), yy)['f1']:.1f}")
    m = image_task[has]
    if 0 < yy[m].sum() < m.sum():
        print(f"     image-input tasks n={m.sum()} pos={int(yy[m].sum())}: {_auroc(a[m], yy[m]):.3f} -> {_auroc(b[m], yy[m]):.3f}")
    elif m.sum():
        print(f"     image-input tasks n={m.sum()} pos={int(yy[m].sum())}: AUROC undefined (one class)")
pairs = [(A[k][q], B[k][q]) for k in K if k in A and k in B for q in A[k] if q in B[k]]
diff = np.abs(np.array([x - z for x, z in pairs]))
print(f"paired answers {len(pairs)}: mean |diff| {diff.mean():.3f} (identical repeats: .019), corr {np.corrcoef(*zip(*pairs))[0, 1]:.3f}")
