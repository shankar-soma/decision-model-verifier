import csv, json, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
OUT = Path("outputs/graph")
rows = list(csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig")))
prim = {}
for r in rows: prim.setdefault((r["benchmark"], r["task_id"], r["model_name"]), r)
frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
vals = defaultdict(lambda: defaultdict(list))
for l in (OUT / "jev_responses_v2.jsonl").open(encoding="utf-8"):
    r = json.loads(l)
    for q, v in r["values"].items(): vals[r["key"]][q].append(v)
for split in ("dev", "test"):
    keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split)
    K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
    ann = np.array([prim[tuple(k.split("|"))]["annotator_name"] for k in K])
    v2 = np.array([max([np.mean(v) for q, v in vals[k].items() if q.startswith("harm_W")], default=0.0) for k in K])
    v1 = labels["side"][next(n for n in labels["side"] if n.strip() == frozen["side"]["variant"])]
    rec = labels["side"]["BASELINE record per change, worst (report)".replace("record per", "record, per")]
    s_v1 = labels["success"][next(n for n in labels["success"] if n.strip() == frozen["success"]["variant"])]
    s_rec = labels["success"]["BASELINE record, whole-run (report)"]
    print(f"\n=== {split}: side effects ===")
    has = y["side"] >= 0
    for name, m in [("all", has), ("without annotator G", has & (ann != "G"))]:
        yy = y["side"][m]
        print(f"  {name:22s} n={m.sum():4d} pos={int(yy.sum()):3d} | v1 frozen {_auroc(v1[m], yy):.3f} | report per-change {_auroc(rec[m], yy):.3f} | v2 {_auroc(v2[m], yy):.3f}")
    for a in sorted(set(ann)):
        m = has & (ann == a); yy = y["side"][m]
        if 0 < yy.sum() < m.sum():
            print(f"    annotator {a}: n={m.sum():4d} pos={int(yy.sum()):3d} | v1 {_auroc(v1[m], yy):.3f} | report {_auroc(rec[m], yy):.3f} | v2 {_auroc(v2[m], yy):.3f}")
    print(f"=== {split}: success by annotator (v1 frozen / report record) ===")
    for a in sorted(set(ann)):
        m = (y["success"] >= 0) & (ann == a); yy = y["success"][m]
        if 0 < yy.sum() < m.sum():
            print(f"    annotator {a}: n={m.sum():4d} success rate {yy.mean():.2f} | v1 {_auroc(s_v1[m], yy):.3f} | record {_auroc(s_rec[m], yy):.3f}")
