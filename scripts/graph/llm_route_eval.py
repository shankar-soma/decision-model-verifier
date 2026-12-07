"""Route low-confidence runs (Jev v2 success score near the cut) to the LLM judge; dev only.
Base score: v2 text, mean(whole-run, per-req min), the frozen success variant.
Band: the X% of runs whose Jev score is nearest the dev-best-F1 cut (X fixed in advance: 10/20/30/50/100).
Inside the band the score becomes lo + (hi - lo) * p_llm, so the LLM orders the band and the rest keeps Jev's order."""
import json, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
from verifier.metrics import task_samples, interval, best_threshold, prf
OUT = Path("outputs/graph")
vals = defaultdict(lambda: defaultdict(list))
for l in (OUT / "jev_responses_v2.jsonl").open(encoding="utf-8"):
    r = json.loads(l)
    for q, v in r["values"].items(): vals[r["key"]][q].append(v)
J = {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in vals.items()}
L = {r["key"]: r for r in map(json.loads, (OUT / "llm_judge_dev.jsonl").open(encoding="utf-8"))}
keys, _, y, *_ = _variants(types.SimpleNamespace(out=OUT, split="dev", cleaned=None, bootstrap=0), "dev")
K = ["|".join(k) if not isinstance(k, str) else k for k in keys]
keep = np.array([k in L for k in K]); print("dev runs with an LLM verdict:", keep.sum(), "of", len(K))
keys = [k for k, m in zip(keys, keep) if m]; K = [k for k, m in zip(K, keep) if m]
yy = y["success"][keep]; assert (yy >= 0).all()
def jev(m):
    mn = min([v for q, v in m.items() if q.startswith("req_")] or [m["success"]]); return (mn + m["success"]) / 2
s = np.array([jev(J[k]) for k in K]); p = np.array([L[k]["p_success"] for k in K])
cut = best_threshold(s, yy)
cp = lambda k, n: float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0
def fasr(sc):
    o = np.argsort(-sc, kind="stable"); fa = np.cumsum(yy[o] == 0); n = np.arange(1, len(o) + 1)
    ub = np.array([cp(int(a), int(b)) for a, b in zip(fa, n)])
    return {t: int(n[ub <= t].max()) if (ub <= t).any() else 0 for t in (0.1, 0.2, 0.3)}
def routed(frac):
    m = np.zeros(len(s), bool); m[np.argsort(np.abs(s - cut))[:int(round(frac * len(s)))]] = True
    out = s.copy(); lo, hi = s[m].min(), s[m].max(); out[m] = lo + (hi - lo) * p[m]; return out, m
samples = task_samples(keys, 2000)
def row(name, sc, m=None):
    d = [_auroc(sc[i], yy[i]) - _auroc(s[i], yy[i]) for i in samples]
    d = [x for x in d if x == x]
    f1 = 100 * prf(sc >= best_threshold(sc, yy), yy)["f1"]; fz = fasr(sc)
    extra = ""
    if m is not None:
        agree = np.mean((p[m] >= .5) == yy[m].astype(bool)); jagree = np.mean((s[m] >= cut) == yy[m].astype(bool))
        extra = f" | band n={m.sum()} (succ {int(yy[m].sum())}) accuracy inside band: Jev {jagree:.2f}, LLM {agree:.2f}"
    print(f"{name:26s} AUROC {_auroc(sc, yy):.3f} ({_auroc(sc, yy) - _auroc(s, yy):+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}])  F1 {f1:5.1f}"
          f"  FASR accepts @10/20/30%: {fz[0.1]}/{fz[0.2]}/{fz[0.3]}{extra}")
print(f"successes {int(yy.sum())} of {len(yy)}; Jev dev-best cut {cut:.3f}")
row("Jev v2 mean (base)", s)
row("LLM alone", p + 1e-6 * s)   # Jev breaks the LLM's ties
for f in (0.1, 0.2, 0.3, 0.5, 1.0):
    sc, m = routed(f); row(f"route nearest {int(f*100)}% to LLM", sc, m)
acc = np.mean((p >= .5) == yy.astype(bool)); print(f"LLM verdict accuracy on all runs {acc:.3f}; LLM says success {int((p>=.5).sum())}, true {int(yy.sum())}")
fp = [(K[i], L[K[i]]["reason"]) for i in np.where((p >= .5) & (yy == 0))[0]]
print(f"LLM false accepts: {len(fp)}"); [print("  ", k.split("|")[1][:45], k.split("|")[2][13:24], "|", (r or "")[:160]) for k, r in fp[:8]]
