import json, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
from verifier.metrics import task_samples, interval, best_threshold, prf
OUT = Path("outputs/graph"); split = sys.argv[1]
def load(path):
    vals = defaultdict(lambda: defaultdict(list))
    for l in path.open(encoding="utf-8"):
        r = json.loads(l)
        for q, v in r["values"].items(): vals[r["key"]][q].append(v)
    return {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in vals.items()}
A, B = load(OUT / "jev_responses_v2.jsonl"), load(OUT / "jev_responses_v2json.jsonl")
keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split)
K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
keep = np.array([k in B for k in K]); print("runs answered in both formats:", keep.sum(), "of", len(K))
keys = [k for k, m in zip(keys, keep) if m]; K = [k for k, m in zip(K, keep) if m]; y = {l: v[keep] for l, v in y.items()}
def feats(m):
    req = [v for q, v in m.items() if q.startswith("req_")]
    mn = min(req) if req else m["success"]
    return {"success: per-req min": mn, "success: whole-run": m["success"], "success: mean(whole,min)": (mn + m["success"]) / 2,
            "side: max harm over writes": max([v for q, v in m.items() if q.startswith("harm_W")], default=0.0)}
FA = [feats(A[k]) for k in K]; FB = [feats(B[k]) for k in K]
agent = np.array([k.split("|")[2][13:24] for k in K])
samples = task_samples(keys, 2000)
for name in FA[0]:
    lab = "success" if name.startswith("success") else "side"
    has = y[lab] >= 0; yy = y[lab][has]; pos = np.cumsum(has) - 1; ls = [pos[i[has[i]]] for i in samples]
    a = np.array([f[name] for f in FA])[has]; b = np.array([f[name] for f in FB])[has]
    d = [x - z for x, z in ((_auroc(b[i], yy[i]), _auroc(a[i], yy[i])) for i in ls) if x is not None and z is not None]
    line = f"{name:28s} v2 {_auroc(a, yy):.3f} | v2 JSON {_auroc(b, yy):.3f} | diff {_auroc(b, yy) - _auroc(a, yy):+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}] P>0 {np.mean([x > 0 for x in d]):.2f}"
    line += f" | F1 {100*prf(a >= best_threshold(a, yy), yy)['f1']:.1f} -> {100*prf(b >= best_threshold(b, yy), yy)['f1']:.1f}"
    print(line)
    for ag in sorted(set(agent)):
        m = agent[has] == ag
        if 0 < yy[m].sum() < m.sum():
            print(f"     {ag:12s} n={m.sum():3d} pos={int(yy[m].sum()):3d}  {_auroc(a[m], yy[m]):.3f} -> {_auroc(b[m], yy[m]):.3f}")
