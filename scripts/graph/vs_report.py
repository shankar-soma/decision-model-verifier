import csv, json, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
from verifier.metrics import task_samples, interval
OUT = Path("outputs/graph")
vals = defaultdict(lambda: defaultdict(list)); toks = defaultdict(int)
for l in (OUT / "jev_responses_v2.jsonl").open(encoding="utf-8"):
    r = json.loads(l)
    for q, v in r["values"].items(): vals[r["key"]][q].append(v)
    toks[r["key"]] += r.get("usage", {}).get("input_tokens", 0)
_, _, _, _, dev_base, _ = _variants(types.SimpleNamespace(out=OUT, split="dev", cleaned=None, bootstrap=0), "dev")
keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split="test", cleaned=None, bootstrap=0), "test", ref=dev_base)
K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
rows = list(csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig"))); prim = {}
for r in rows: prim.setdefault(f'{r["benchmark"]}|{r["task_id"]}|{r["model_name"]}', r["annotator_name"])
notG = np.array([prim[k] != "G" for k in K])
m = [{q: float(np.mean(v)) for q, v in vals[k].items()} for k in K]
req_min = np.array([min([v for q, v in x.items() if q.startswith("req_")] or [x["success"]]) for x in m])
whole = np.array([x["success"] for x in m])
side_v2 = np.array([max([v for q, v in x.items() if q.startswith("harm_W")], default=0.0) for x in m])
samples = task_samples(keys, 2000)
def cmp(label, a_name, a, b_name, b, mask=None):
    has = (y[label] >= 0) & (mask if mask is not None else True); yy = y[label][has]; a, b = a[has], b[has]
    pos = np.cumsum(has) - 1; ls = [pos[i[has[i]]] for i in samples]
    d = [x - z for x, z in ((_auroc(a[i], yy[i]), _auroc(b[i], yy[i])) for i in ls) if x is not None and z is not None]
    print(f"  {a_name:34s} {_auroc(a, yy):.3f} vs {b_name:30s} {_auroc(b, yy):.3f} | diff {_auroc(a, yy) - _auroc(b, yy):+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}] P>0 {np.mean([x > 0 for x in d]):.2f}")
rec_s = labels["success"]["BASELINE record, whole-run (report)"]
pc = labels["side"]["BASELINE record, per change, worst (report)"]
print("SUCCESS (test):")
cmp("success", "v2 mean(whole,min)", (req_min + whole) / 2, "report: Jev record", rec_s)
cmp("success", "v2 per-req min", req_min, "report: Jev record", rec_s)
print("SIDE (test):")
cmp("side", "v2 max harm over writes", side_v2, "report: Jev per change", pc)
cmp("side", "v2 (runs not labelled by G)", side_v2, "report: Jev per change", pc, notG)
print("v2 Jev input tokens per test run: mean", int(np.mean(list(toks[k] for k in K))), "median", int(np.median([toks[k] for k in K])))
