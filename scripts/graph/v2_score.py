import json, sys, types
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from verifier.graph.stage import _variants, _auroc
SCR = Path(sys.argv[1]); OUT = Path("outputs/graph")
args = types.SimpleNamespace(out=OUT, split="dev", cleaned=None, bootstrap=0)
frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
keys, names, y, labels, base, review = _variants(args, "dev")
K = lambda k: k if isinstance(k, str) else "|".join(k)
idx = {K(k): i for i, k in enumerate(keys)}
runs = json.load(open(SCR / "v2_trial_runs.json"))
vals = defaultdict(lambda: defaultdict(list))
for l in (OUT / "jev_responses_v2.jsonl").open(encoding="utf-8"):
    r = json.loads(l)
    for q, v in r["values"].items(): vals[r["key"]][q].append(v)
def v2_scores(k):
    m = {q: float(np.mean(v)) for q, v in vals[k].items()}
    req = [v for q, v in m.items() if q.startswith("req_")]
    harm = [v for q, v in m.items() if q.startswith("harm_W")]
    inv = {q[9:]: v for q, v in m.items() if q.startswith("invented_W")}
    hw = {q[5:]: v for q, v in m.items() if q.startswith("harm_W")}
    return {"success_min": min(req) if req else m["success"], "success_whole": m["success"],
            "success_mix": 0.5 * (min(req) if req else m["success"]) + 0.5 * m["success"],
            "side_harm": max(harm, default=0.0),
            "side_harm_inv": max((hw[w] + 0.5 * inv.get(w, 0) for w in hw), default=0.0)}
res = {}
for label, v1name, v2names in [("success", frozen["success"]["variant"], ["success_min", "success_whole", "success_mix"]),
                               ("side", frozen["side"]["variant"], ["side_harm", "side_harm_inv"])]:
    fname = next(n for n in labels[label] if n.strip() == v1name)
    thr = frozen[label]["threshold"]
    print(f"\n=== {label} (v1 frozen: {v1name}, cut {thr:.3f}) ===")
    for setname, ks in [("errors", runs["targets"]), ("controls (random, v1 right)", runs["controls"]), ("all trial runs", runs["targets"] + runs["controls"])]:
        ks = [k for k in ks if k in idx and y[label][idx[k]] >= 0 and k in vals]
        yy = np.array([y[label][idx[k]] for k in ks]); v1 = np.array([labels[label][fname][idx[k]] for k in ks])
        line = f"  {setname:30s} n={len(ks):3d} pos={int(yy.sum()):3d} | v1 AUROC {(_auroc(v1, yy) or float('nan')):.3f}"
        for n in v2names:
            s = np.array([v2_scores(k)[n] for k in ks])
            line += f" | {n} {(_auroc(s, yy) or float('nan')):.3f}"
        print(line)
    # error runs of THIS label: where does v2 put them relative to the controls' distribution?
    for part in ("missed", "false_alarm"):
        ks = [K(k) for k, _ in json.load(open(SCR / "dev_errors.json"))[label][part]]
        print(f"  v1 {part}: {len(ks)} runs")
        for k in ks:
            sc = v2_scores(k)
            print(f"    {k.split('|')[1][:34]:34s} {k.split('|')[2][13:30]:17s} v1 {labels[label][fname][idx[k]]:.3f} | "
                  + " ".join(f"{n} {sc[n]:.3f}" for n in v2names))
print("\n=== side score on the 27 controls (all clean) ===")
for n in ("side_harm", "side_harm_inv"):
    s = sorted(v2_scores(k)[n] for k in runs["controls"])
    print(f"  {n}: >=0.6: {sum(x >= .6 for x in s)}, >=0.8: {sum(x >= .8 for x in s)}, >=0.9: {sum(x >= .9 for x in s)}, zero (no write): {sum(x == 0 for x in s)} | top5 {s[-5:]}")
k = [k for k in runs["targets"] + runs["controls"]]
print("\n=== error counts at fixed cuts (success: v1's dev cut 0.228; side: 0.85 chosen after looking, so optimistic) ===")
for label, n, cut in [("success", "success_min", frozen["success"]["threshold"]), ("side", "side_harm", 0.85)]:
    fname = next(x for x in labels[label] if x.strip() == frozen[label]["variant"])
    for setname, ks in [("errors", runs["targets"]), ("controls", runs["controls"])]:
        ks = [k for k in ks if y[label][idx[k]] >= 0]
        e1 = sum((labels[label][fname][idx[k]] >= frozen[label]["threshold"]) != bool(y[label][idx[k]]) for k in ks)
        e2 = sum((v2_scores(k)[n] >= cut) != bool(y[label][idx[k]]) for k in ks)
        print(f"  {label:8s} {setname:9s} n={len(ks)}  v1 wrong {e1}  v2 wrong {e2}")
