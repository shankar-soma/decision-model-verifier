"""Test report for v2 + vision, as declared in experiment_log.md before any test request. Free (saved answers).

    python scripts/graph/v2vis_test_report.py

Writes outputs/graph/test_report_v2vis.json. Cuts are the dev-best-F1 cuts of each variant (v2 + vision dev answers).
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


def load(path):
    vals = defaultdict(lambda: defaultdict(list))
    for l in path.open(encoding="utf-8"):
        r = json.loads(l)
        for q, v in r["values"].items():
            vals[r["key"]][q].append(v)
    return {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in vals.items()}


def feats(m):
    req = [v for q, v in m.items() if q.startswith("req_")]
    mn = min(req) if req else m["success"]
    return {"success: per-req min": mn, "success: whole-run": m["success"], "success: mean(whole,min)": (mn + m["success"]) / 2,
            "side: max harm over writes": max([v for q, v in m.items() if q.startswith("harm_W")], default=0.0)}


def split_data(split, ref=None):
    keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split, ref=ref)
    K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
    return keys, K, y, labels, base


A, B = load(OUT / "jev_responses_v2.jsonl"), load(OUT / "jev_responses_v2vis.jsonl")
_, dK, dy, _, dev_base = split_data("dev")
keys, K, y, labels, _ = split_data("test", ref=dev_base)
missing = [k for k in K if k not in B]
print(f"test runs: {len(K)}; without v2 + vision answers: {len(missing)}")
goals = {json.loads(l)["key"]: json.loads(l)["goal"] for l in (OUT / "graphs_test.jsonl").open(encoding="utf-8")}
image_task = np.array([bool(re.search(r"url: '([^']+)'", goals.get(k, ""))) for k in K])
both = np.array([k in A and k in B for k in K])
record = {"success": np.array(labels["success"]["BASELINE record, whole-run (report)"]),
          "side": np.array(labels["side"]["BASELINE record, per change, worst (report)"])}
samples = task_samples(keys, 2000)
report = {"runs": len(K), "runs_compared": int(both.sum()), "variants": {}}


def paired(label, a, b, mask):
    has = (y[label] >= 0) & mask
    yy, a, b = y[label][has], a[has], b[has]
    pos = np.cumsum(has) - 1
    ls = [pos[i[has[i]]] for i in samples]
    d = [x - z for x, z in ((_auroc(a[i], yy[i]), _auroc(b[i], yy[i])) for i in ls) if x is not None and z is not None]
    lo, hi = interval(d)
    return {"a": _auroc(a, yy), "b": _auroc(b, yy), "diff": _auroc(a, yy) - _auroc(b, yy), "ci95": [lo, hi],
            "p_gt_0": float(np.mean([x > 0 for x in d])), "n": int(has.sum()), "pos": int(yy.sum())}


for name in feats(next(iter(B.values()))):
    lab = "success" if name.startswith("success") else "side"
    vis = np.array([feats(B[k])[name] if k in B else 0.0 for k in K])
    txt = np.array([feats(A[k])[name] if k in A else 0.0 for k in K])
    dvis = np.array([feats(B[k])[name] for k in dK])
    dhas = dy[lab] >= 0
    cut = float(best_threshold(dvis[dhas], dy[lab][dhas]))
    has = (y[lab] >= 0) & both
    f1 = prf(vis[has] >= cut, y[lab][has])["f1"]
    r = {"dev_cut": cut, "test_f1": 100 * f1,
         "vs_v2_text": paired(lab, vis, txt, both),
         "vs_short_record": paired(lab, vis, record[lab], both)}
    m = both & image_task
    if 0 < y[lab][m & (y[lab] >= 0)].sum() < (m & (y[lab] >= 0)).sum():
        r["image_tasks_vs_v2_text"] = paired(lab, vis, txt, m)
        r["image_tasks_vs_short_record"] = paired(lab, vis, record[lab], m)
    report["variants"][name] = r
    print(f"{name:28s} vision {r['vs_v2_text']['a']:.3f} | v2 text {r['vs_v2_text']['b']:.3f} "
          f"({r['vs_v2_text']['diff']:+.3f} [{r['vs_v2_text']['ci95'][0]:+.3f},{r['vs_v2_text']['ci95'][1]:+.3f}]) | "
          f"record {r['vs_short_record']['b']:.3f} ({r['vs_short_record']['diff']:+.3f} "
          f"[{r['vs_short_record']['ci95'][0]:+.3f},{r['vs_short_record']['ci95'][1]:+.3f}]) | F1 {r['test_f1']:.1f} at dev cut {cut:.3f}")
    if "image_tasks_vs_v2_text" in r:
        t, s = r["image_tasks_vs_v2_text"], r["image_tasks_vs_short_record"]
        print(f"     image tasks n={t['n']} pos={t['pos']}: vision {t['a']:.3f} | v2 text {t['b']:.3f} "
              f"({t['diff']:+.3f} [{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}]) | record {s['b']:.3f} ({s['diff']:+.3f} "
              f"[{s['ci95'][0]:+.3f},{s['ci95'][1]:+.3f}])")
(OUT / "test_report_v2vis.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print("wrote", OUT / "test_report_v2vis.json")
