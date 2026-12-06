"""Free analysis from saved scores: (A) same model, raw vs record vs graph; (B) routing by code rules; (C) FASR reachability."""
import json, math, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
from verifier.metrics import task_samples, interval
OUT = Path("outputs/graph")
runs = {tuple(r["key"]): r for r in map(json.loads, open("results/main/runs.jsonl", encoding="utf-8"))}
jev = {}
for l in open("results/main/jev_responses.jsonl", encoding="utf-8"):
    r = json.loads(l); jev[r["id"]] = r["values"]
def raw_success(k):
    v = jev.get(runs[k]["ids"]["jev|raw|main|neutral_reasoned"]); return None if v is None else v.get("success")
v2 = defaultdict(lambda: defaultdict(list))
for l in (OUT / "jev_responses_v2.jsonl").open(encoding="utf-8"):
    r = json.loads(l)
    for q, x in r["values"].items(): v2[r["key"]][q].append(x)
graphs = {}
for sp in ("dev", "test"):
    for l in open(f"outputs/graph/graphs_{sp}.jsonl", encoding="utf-8"):
        g = json.loads(l); graphs[g["key"]] = g
sys.path.insert(0, ".")
from verifier.graph.render_v2 import render_v2
frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
_, _, _, _, dev_base, _ = _variants(types.SimpleNamespace(out=OUT, split="dev", cleaned=None, bootstrap=0), "dev")
D = {}
for split in ("dev", "test"):
    keys, names, y, labels, base, _ = _variants(types.SimpleNamespace(out=OUT, split=split, cleaned=None, bootstrap=0), split, ref=dev_base if split == "test" else None)
    K = [tuple(k) if not isinstance(k, str) else tuple(k.split("|")) for k in keys]; KS = ["|".join(k) for k in K]
    m = [{q: float(np.mean(x)) for q, x in v2[k].items()} for k in KS]
    rq = np.array([min([v for q, v in x.items() if q.startswith("req_")] or [x["success"]]) for x in m])
    wh = np.array([x["success"] for x in m])
    f = lambda name: np.array([math.expm1(runs[k]["features"][name]) for k in K])
    writes = np.array([len(render_v2(graphs[k])["writes"]) for k in KS])
    D[split] = dict(keys=keys, y=y,
        succ={"Jev raw (report)": np.array([raw_success(k) for k in K], dtype=float),
              "Jev record (report)": labels["success"]["BASELINE record, whole-run (report)"],
              "Jev graph v1 (frozen)": labels["success"][next(n for n in labels["success"] if n.strip() == frozen["success"]["variant"])],
              "Jev graph v2 per-req min": rq, "Jev graph v2 whole": wh, "Jev graph v2 mean": (rq + wh) / 2},
        side={"Jev raw whole-run": None,
              "Jev record whole-run": labels["side"]["BASELINE record, whole-run side question"],
              "Jev record per change (report)": labels["side"]["BASELINE record, per change, worst (report)"],
              "Jev graph v2 max harm": np.array([max([v for q, v in x.items() if q.startswith("harm_W")], default=0.0) for x in m])},
        loopy=f("repeated_ngrams") >= 1, has_answer=f("has_answer") > 0, writes=writes,
        image=np.array(["Input image" in graphs[k]["goal"] for k in KS]), bench=np.array([k[0] for k in K]))
    D[split]["side"].pop("Jev raw whole-run")

print("=== A. Same model (Jev), raw vs record vs graph: success AUROC ===")
for split in ("dev", "test"):
    d = D[split]; has = d["y"]["success"] >= 0; yy = d["y"]["success"][has]
    samples = task_samples(d["keys"], 2000); pos = np.cumsum(has) - 1; ls = [pos[i[has[i]]] for i in samples]
    raw = d["succ"]["Jev raw (report)"][has]
    line = f"  {split} (n={has.sum()}, pos={int(yy.sum())}):"
    for n, s in d["succ"].items():
        s = s[has]; au = _auroc(s, yy)
        if n == "Jev raw (report)": line += f"\n     {n:28s} {au:.3f}"; continue
        dd = [a - b for a, b in ((_auroc(s[i], yy[i]), _auroc(raw[i], yy[i])) for i in ls) if a is not None and b is not None]
        line += f"\n     {n:28s} {au:.3f}  minus raw {au - _auroc(raw, yy):+.3f} [{interval(dd)[0]:+.3f},{interval(dd)[1]:+.3f}]"
    print(line)

print("\n=== B. Routing by code rules: AUROC of each method inside each route (dev | test) ===")
def routes(d):
    return {"success": {"loop rule fires": d["loopy"], "loop rule silent": ~d["loopy"], "has final answer": d["has_answer"],
                        "no final answer": ~d["has_answer"], "image task": d["image"], "no image": ~d["image"]},
            "side": {">=1 write": d["writes"] > 0, "no write": d["writes"] == 0}}
for label, meth in (("success", "succ"), ("side", "side")):
    print(f" {label}:")
    for rname in routes(D["dev"])[label]:
        cells = []
        for split in ("dev", "test"):
            d = D[split]; r = routes(d)[label][rname] & (d["y"][label] >= 0); yy = d["y"][label][r]
            if yy.sum() in (0, len(yy)): cells.append(f"{split}: n={r.sum()} pos={int(yy.sum())} (one class)"); continue
            best = max(d[meth], key=lambda n: _auroc(d[meth][n][r], yy))
            cells.append(f"{split}: n={r.sum():4d} pos={int(yy.sum()):3d} " + " ".join(f"{n.split('(')[0].replace('Jev ','')[:16]}={_auroc(s[r], yy):.3f}" for n, s in d[meth].items()))
        print(f"   [{rname}]\n      " + "\n      ".join(cells))

print("\n=== C. FASR reachability (one-sided 95% Clopper-Pearson upper bound on false accepts / accepts) ===")
cp = lambda k, n: float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0
for t in (0.05, 0.10, 0.20):
    print(f"  target {t:.0%}: zero false accepts needs >= {next(n for n in range(1, 500) if cp(0, n) <= t)} accepts; "
          f"with 1 error >= {next(n for n in range(2, 900) if cp(1, n) <= t)}; with 3 errors >= {next(n for n in range(4, 900) if cp(3, n) <= t)}")
def curve(s, yy):
    o = np.argsort(-s, kind="stable"); fa = np.cumsum(yy[o] == 0); n = np.arange(1, len(o) + 1)
    return n, fa, np.array([cp(int(k), int(m)) for k, m in zip(fa, n)]), s[o]
for split in ("dev", "test"):
    d = D[split]; print(f"  {split}: successes = {int((d['y']['success'] == 1).sum())}")
    for gate_name, gate in (("all runs", np.ones(len(d["keys"]), bool)), ("gate: final answer, loop rule silent, no image", d["has_answer"] & ~d["loopy"] & ~d["image"])):
        has = (d["y"]["success"] >= 0) & gate; yy = d["y"]["success"][has]
        print(f"    [{gate_name}] runs {has.sum()}, successes {int(yy.sum())}")
        for n_, s in d["succ"].items():
            n, fa, ub, _ = curve(s[has], yy)
            best = int(np.argmin(ub)); reach = {t: int(n[ub <= t].max()) if (ub <= t).any() else 0 for t in (0.1, 0.2, 0.3)}
            print(f"      {n_:28s} best bound {ub[best]:.3f} at {n[best]} accepts ({fa[best]} false) | max accepts certifiable at 10/20/30%: {reach[0.1]}/{reach[0.2]}/{reach[0.3]}")

print("\n=== D. First false accepts on dev (v2 mean and v2 per-req min) ===")
import csv
ann = {}
for r in csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig")): ann.setdefault((r["benchmark"], r["task_id"], r["model_name"]), r)
d = D["dev"]; K = [tuple(k) if not isinstance(k, str) else tuple(k.split("|")) for k in d["keys"]]
for n_ in ("Jev graph v2 mean", "Jev graph v2 per-req min"):
    s = d["succ"][n_]; o = np.argsort(-s, kind="stable"); seen = 0
    print(f"  {n_}:")
    for rank, i in enumerate(o, 1):
        if d["y"]["success"][i] == 0:
            k = K[i]; g = graphs["|".join(k)]
            print(f"    rank {rank:3d} score {s[i]:.3f} {k[1][:30]:30s} {k[2][13:28]:15s} annot {ann[k]['annotator_name']} | task: {g['goal'][:110]!r} | answer: {str(g['answer'])[:90]!r}")
            seen += 1
            if seen == 3: break

print("\n=== E. Routed success score: final answer -> Jev raw, else -> v2 mean (each as percentile of its own dev route) ===")
def pct(s, ref): ref = np.sort(ref); return np.searchsorted(ref, s, side="right") / len(ref)
dd = D["dev"]
for split in ("dev", "test"):
    d = D[split]; has = d["y"]["success"] >= 0; yy = d["y"]["success"]
    a = d["has_answer"]
    routed = np.where(a, pct(d["succ"]["Jev raw (report)"], dd["succ"]["Jev raw (report)"][dd["has_answer"]]),
                         pct(d["succ"]["Jev graph v2 mean"], dd["succ"]["Jev graph v2 mean"][~dd["has_answer"]]))
    samples = task_samples(d["keys"], 2000); pos = np.cumsum(has) - 1; ls = [pos[i[has[i]]] for i in samples]
    for base in ("Jev raw (report)", "Jev graph v2 mean"):
        b = d["succ"][base][has]; r_ = routed[has]; y_ = yy[has]
        diff = [x - z for x, z in ((_auroc(r_[i], y_[i]), _auroc(b[i], y_[i])) for i in ls) if x is not None and z is not None]
        print(f"  {split}: routed {_auroc(r_, y_):.3f} vs {base} {_auroc(b, y_):.3f} | diff [{interval(diff)[0]:+.3f},{interval(diff)[1]:+.3f}]")
