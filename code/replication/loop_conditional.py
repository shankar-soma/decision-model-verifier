"""Auditor robustness check: looping AUROC among UNSUCCESSFUL test runs only.
93% of looping runs fail, so part of any looping AUROC can come from separating failures from successes.
Restricting to failed runs asks whether a score finds loops rather than failure. Independent of verifier/ code."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
import importlib.util
spec = importlib.util.spec_from_file_location("rep", ROOT / "code" / "replication" / "replicate_headline.py")
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
succ, loop = rep.labels("test", "trajectory_success"), rep.labels("test", "trajectory_looping")
ans = json.loads((ROOT / "results" / "graph" / "answers_test.json").read_text(encoding="utf-8"))
feats = {tuple(json.loads(l)["key"]): json.loads(l)["features"] for l in (ROOT / "results" / "main" / "runs.jsonl").read_text(encoding="utf-8").splitlines()}
s1 = rep.stage1()
def frozen(r):
    return max(s["values"][0] for s in r["loop_segments"]) if r["loop_segments"] else r["wordings"][0]["loop_run"]
keys = list(loop.index)
scores = {"frozen graph (w1)": [frozen(ans["|".join(k)]) for k in keys],
          "midterm n-gram count": [np.expm1(feats[k]["repeated_ngrams"]) for k in keys],
          "detector (a) binary": [float(bool(ans["|".join(k)]["detectors"]["a"])) for k in keys],
          "1 - success (record)": [1 - s1["jev|record|main"][k]["success"] for k in keys]}
fail = np.array([succ[k] == 0 for k in keys]); y = loop.values
rows = []
for n, s in scores.items():
    s = np.array(s, float)
    rows.append({"score": n, "AUROC all": roc_auc_score(y, s), "AUROC failed runs only": roc_auc_score(y[fail], s[fail]),
                 "n failed": int(fail.sum()), "loop pos among failed": int(y[fail].sum())})
print(pd.DataFrame(rows).round(3).to_string(index=False))
