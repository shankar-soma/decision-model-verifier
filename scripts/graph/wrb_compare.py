"""WebRewardBench: base vs +checklist vs +graph vs +graph+checklist. Paper-style MRR / step acc / traj acc per split
(5 candidates, duplicates counted, ties half), plus paired task-bootstrap differences vs base."""
import json, random
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.load(open(HERE / "webshepherd" / "wrb_text.json", encoding="utf-8"))
ARMS = {"base": "wrb", "+checklist": "wrb_check", "+graph": "wrb_graph", "+graph+checklist": "wrb_graph_check",
        "+requirements": "wrb_reqs", "+graph+requirements": "wrb_graph_reqs"}
SPLITS = {"mind2web_test_task": "Cross-Task", "mind2web_test_website": "Cross-Website", "mind2web_test_domain": "Cross-Domain", "webarena": "WebArena"}


def cands(r, k):
    out, seen = [], set()
    for src, lst in (("human", r["chosen"]), ("model", r["rejected"])):
        for c in lst:
            if c["action"] not in seen:
                seen.add(c["action"]); out.append(c["action"])
    random.Random(k).shuffle(out)
    return {"ABCDEFG"[i]: a for i, a in enumerate(out)}


def scores(tag):
    vals = defaultdict(lambda: defaultdict(list))
    p = Path("outputs/graph") / f"jev_responses_{tag}.jsonl"
    if not p.exists(): return None
    for l in p.open(encoding="utf-8"):
        r = json.loads(l)
        for q, v in r["values"].items(): vals[r["item"]][q[5:]].append(v)
    out = {}
    for k, r in enumerate(rows):
        if k not in vals: continue
        a2s = {a: float(np.mean(vals[k][l])) for l, a in cands(r, k).items()}
        h = a2s[r["chosen"][0]["action"]]; rej = [a2s[x["action"]] for x in r["rejected"]]
        rank = 1 + sum(x > h for x in rej) + 0.5 * sum(x == h for x in rej)
        out[k] = (1 / rank, float(h > max(rej)))
    return out


S = {a: scores(t) for a, t in ARMS.items()}; S = {a: s for a, s in S.items() if s}
common = sorted(set.intersection(*(set(s) for s in S.values())))
print("arms:", list(S), "| items in every arm:", len(common), "of", len(rows))
task_of = {k: (rows[k]["source_name"], rows[k]["task_id"]) for k in common}
rng = np.random.default_rng(0)
for sp, name in list(SPLITS.items()) + [(None, "ALL")]:
    ks = [k for k in common if sp is None or rows[k]["source_name"] == sp]
    tasks = sorted({task_of[k] for k in ks}); bt = defaultdict(list)
    for k in ks: bt[task_of[k]].append(k)
    print(f"{name} ({len(ks)} items, {len(tasks)} tasks)")
    for a, s in S.items():
        mrr = 100 * np.mean([s[k][0] for k in ks]); acc = 100 * np.mean([s[k][1] for k in ks])
        traj = 100 * np.mean([all(s[k][1] for k in bt[t]) for t in tasks])
        line = f"   {a:18s} MRR {mrr:5.1f}  step acc {acc:5.1f}  traj acc {traj:5.1f}"
        if a != "base":
            d = []
            for _ in range(2000):
                pick = [k for i in rng.choice(len(tasks), len(tasks)) for k in bt[tasks[i]]]
                d.append(100 * (np.mean([s[k][0] for k in pick]) - np.mean([S["base"][k][0] for k in pick])))
            line += f"  | MRR vs base {mrr - 100 * np.mean([S['base'][k][0] for k in ks]):+5.1f} [{np.percentile(d, 2.5):+.1f},{np.percentile(d, 97.5):+.1f}]"
        print(line)
