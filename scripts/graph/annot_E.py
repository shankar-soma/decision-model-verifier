import csv, json, sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants
OUT = Path("outputs/graph")
rows = list(csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig")))
prim = {}
for r in rows: prim.setdefault((r["benchmark"], r["task_id"], r["model_name"]), r)
graphs = {}
for sp in ("dev", "test"):
    for l in open(f"outputs/graph/graphs_{sp}.jsonl", encoding="utf-8"):
        g = json.loads(l); graphs[tuple(g["key"].split("|"))] = g
out = []
for split in ("dev", "test"):
    keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split)
    rec = labels["success"]["BASELINE record, whole-run (report)"]
    for i, k in enumerate(keys):
        k = tuple(k.split("|")) if isinstance(k, str) else tuple(k)
        if prim[k]["annotator_name"] == "E" and y["success"][i] >= 0:
            out.append((k, int(y["success"][i]), float(rec[i])))
out.sort(key=lambda t: t[0][1])
for k, yv, s in out:
    g = graphs[k]; bad = (yv == 1 and s < 0.3) or (yv == 0 and s > 0.7)
    print(("!! " if bad else "   ") + f"{k[1]:26s} {k[2][13:24]:11s} label={'S' if yv else 'F'} judge={s:.2f} steps={len(g['edges'])} answer={str(g['answer'])[:110]!r}")
    if bad: print("      task:", g["goal"][:230].replace("\n", " "))
