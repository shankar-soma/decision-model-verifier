"""Dev AUROC for text / JSON / JSON+edges / JSON+edges+choice on the runs every arm answered; paired task bootstrap vs text."""
import json, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
from verifier.metrics import task_samples, interval, best_threshold, prf
OUT = Path("outputs/graph")
ARMS = {"text": "jev_responses_v2.jsonl", "json": "jev_responses_v2json.jsonl",
        "json+edges": "jev_responses_v2jsonedges.jsonl", "json+edges+choice": "jev_responses_v2jsonedgeschoice.jsonl"}
def load(path):
    vals = defaultdict(lambda: defaultdict(list))
    for l in path.open(encoding="utf-8"):
        r = json.loads(l)
        for q, v in r["values"].items(): vals[r["key"]][q].append(v)
    return {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in vals.items()}
D = {a: load(OUT / f) for a, f in ARMS.items() if (OUT / f).exists()}
keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split="dev", cleaned=None, bootstrap=0), "dev")
K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
keep = np.array([all(k in d and "success" in d[k] for d in D.values()) for k in K])
print("arms:", list(D), "| runs answered in every arm:", keep.sum(), "of", len(K))
keys = [k for k, m in zip(keys, keep) if m]; K = [k for k, m in zip(K, keep) if m]; y = {l: v[keep] for l, v in y.items()}
def feats(m):
    req = [v for q, v in m.items() if q.startswith("req_")]
    mn = min(req) if req else m["success"]
    return {"success: per-req min": mn, "success: whole-run": m["success"], "success: mean(whole,min)": (mn + m["success"]) / 2,
            "side: max harm over writes": max([v for q, v in m.items() if q.startswith("harm_W")], default=0.0)}
F = {a: [feats(d[k]) for k in K] for a, d in D.items()}
samples = task_samples(keys, 2000)
for name in F["text"][0]:
    lab = "success" if name.startswith("success") else "side"
    has = y[lab] >= 0; yy = y[lab][has]; pos = np.cumsum(has) - 1; ls = [pos[i[has[i]]] for i in samples]
    base_s = np.array([f[name] for f in F["text"]])[has]
    print(f"{name}  (n={has.sum()}, pos={int(yy.sum())})")
    for a in D:
        s = np.array([f[name] for f in F[a]])[has]
        f1 = 100 * prf(s >= best_threshold(s, yy), yy)["f1"]
        line = f"   {a:18s} AUROC {_auroc(s, yy):.3f}  F1 {f1:5.1f}  distinct values {len(np.unique(s)):3d}"
        if a != "text":
            d = [x - z for x, z in ((_auroc(s[i], yy[i]), _auroc(base_s[i], yy[i])) for i in ls) if x is not None and z is not None]
            line += f"  vs text {_auroc(s, yy) - _auroc(base_s, yy):+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}]"
        print(line)
