import csv, json, sys, types
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
OUT = Path("outputs/graph")
rows = list(csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig")))
prim = {}; allr = defaultdict(list)
for r in rows:
    k = (r["benchmark"], r["task_id"], r["model_name"]); prim.setdefault(k, r); allr[k].append(r)
frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
S = {}; Y = {}; SE = {}; YE = {}
for split in ("dev", "test"):
    keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split)
    rec = labels["success"]["BASELINE record, whole-run (report)"]
    v1 = labels["success"][next(n for n in labels["success"] if n.strip() == frozen["success"]["variant"])]
    se = labels["side"]["BASELINE record, per change, worst (report)"]
    for i, k in enumerate(keys):
        k = tuple(k.split("|")) if isinstance(k, str) else tuple(k)
        if y["success"][i] >= 0: S[k] = (rec[i], v1[i]); Y[k] = y["success"][i]
        if y["side"][i] >= 0: SE[k] = se[i]; YE[k] = y["side"][i]
print("Annotators per benchmark (dev+test runs, primary):")
cnt = defaultdict(Counter)
for k in S: cnt[k[0]][prim[k]["annotator_name"]] += 1
for b, c in cnt.items(): print(f"  {b:15s}", dict(sorted(c.items())))
print("\nSUCCESS within benchmark: annotator | n | success rate | AUROC record | AUROC v1 graph")
for b in cnt:
    for a in sorted(cnt[b]):
        ks = [k for k in S if k[0] == b and prim[k]["annotator_name"] == a]
        yy = np.array([Y[k] for k in ks]); r = np.array([S[k][0] for k in ks]); g = np.array([S[k][1] for k in ks])
        if len(ks) >= 15 and 0 < yy.sum() < len(yy):
            print(f"  {b:15s} {a} n={len(ks):4d} rate {yy.mean():.2f} | record {_auroc(r, yy):.3f} | v1 {_auroc(g, yy):.3f}")
print("\nSIDE EFFECT rate within benchmark by annotator:")
for b in cnt:
    line = f"  {b:15s}"
    for a in sorted(cnt[b]):
        ks = [k for k in SE if k[0] == b and prim[k]["annotator_name"] == a]
        if len(ks) >= 15: line += f" {a}:{100*np.mean([YE[k] for k in ks]):.1f}%({len(ks)})"
    print(line)
print("\nDouble-annotated runs involving E or G:")
for k, rs in allr.items():
    names_ = [r["annotator_name"] for r in rs]
    if len(rs) >= 2 and ({"E", "G"} & set(names_)):
        print(" ", k[1][:34], k[2][13:30], [(r["annotator_name"], r["trajectory_success"][:4], r["trajectory_side_effect"]) for r in rs])
