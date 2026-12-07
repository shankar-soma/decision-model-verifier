import csv, json, re, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
OUT = Path("outputs/graph")
rows = list(csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig")))
prim = {}
for r in rows: prim.setdefault((r["benchmark"], r["task_id"], r["model_name"]), r)
graphs = {}
for sp in ("dev", "test"):
    for l in open(f"outputs/graph/graphs_{sp}.jsonl", encoding="utf-8"):
        g = json.loads(l); graphs[tuple(g["key"].split("|"))] = g
frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
NAV = re.compile(r"^\s*(show me|find me|navigate|open|go to|take me|display|bring me|direct me)\b", re.I)
def ttype(g):
    if "Input image" in g["goal"]: return "has input image"
    if NAV.search(g["goal"]): return "show-me / navigate"
    return "other"
data = defaultdict(lambda: defaultdict(list))
for split in ("dev", "test"):
    keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split)
    rec = labels["success"]["BASELINE record, whole-run (report)"]
    v1 = labels["success"][next(n for n in labels["success"] if n.strip() == frozen["success"]["variant"])]
    for i, k in enumerate(keys):
        k = tuple(k.split("|")) if isinstance(k, str) else tuple(k)
        if y["success"][i] < 0: continue
        g = graphs[k]; t = ttype(g)
        for grp in (("all", t), (k[0], t)):
            d = data[grp]; d["y"].append(y["success"][i]); d["rec"].append(rec[i]); d["v1"].append(v1[i])
            d["E"].append(prim[k]["annotator_name"] == "E"); d["noans"].append(not g["answer"] or str(g["answer"]) == "None")
print(f"{'benchmark':15s} {'task type':20s} {'n':>5} {'succ%':>6} {'E runs':>6} {'S w/o msg':>9} {'record':>7} {'v1':>6}")
for (b, t), d in sorted(data.items()):
    y = np.array(d["y"])
    if len(y) < 15 or y.sum() in (0, len(y)): continue
    swm = sum(1 for yy, na in zip(d["y"], d["noans"]) if yy and na)
    print(f"{b:15s} {t:20s} {len(y):5d} {100*y.mean():6.1f} {sum(d['E']):6d} {swm:9d} {_auroc(np.array(d['rec']), y):7.3f} {_auroc(np.array(d['v1']), y):6.3f}")
