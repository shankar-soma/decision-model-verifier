"""Score Jev on WebRewardBench: does the human next action get the top 'correct next action' score?
Accuracy (human strictly top; ties share credit), pairwise win rate vs each model action (ties 0.5), MRR.
Bootstrap over tasks (items of one task resampled together)."""
import json, random
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.load(open(HERE / "webshepherd" / "wrb_text.json", encoding="utf-8"))
vals = defaultdict(lambda: defaultdict(list))
for l in open("outputs/graph/jev_responses_wrb.jsonl", encoding="utf-8"):
    r = json.loads(l)
    for q, v in r["values"].items(): vals[r["item"]][q[5:]].append(v)


def cands(r, k):  # same order and labels as wrb_run.build
    out, seen = [], set()
    for src, lst in (("human", r["chosen"]), ("model", r["rejected"])):
        for c in lst:
            if c["action"] not in seen:
                seen.add(c["action"]); out.append((src, c["action"], c["response_source"]))
    random.Random(k).shuffle(out)
    return {"ABCDEFG"[i]: c for i, c in enumerate(out)}


items = []
for k, r in enumerate(rows):
    if k not in vals: continue
    cs = cands(r, k); s = {l: float(np.mean(v)) for l, v in vals[k].items()}
    h = next(l for l, c in cs.items() if c[0] == "human"); others = [l for l in cs if l != h]
    top = max(s.values()); tied = [l for l in cs if s[l] == top]
    acc = (1 / len(tied)) if s[h] == top else 0.0
    pw = [(1.0 if s[h] > s[o] else 0.5 if s[h] == s[o] else 0.0, cs[o][2]) for o in others]
    rank = 1 + sum(s[o] > s[h] for o in others) + 0.5 * sum(s[o] == s[h] for o in others)
    items.append({"k": k, "task": (r["source_name"], r["task_id"]), "src": r["source_name"], "acc": acc,
                  "pw": pw, "rr": 1 / rank, "n": len(cs), "chance": 1 / len(cs)})
print(f"items scored: {len(items)} of {len(rows)}")
tasks = sorted({i["task"] for i in items}); by_t = defaultdict(list)
for i in items: by_t[i["task"]].append(i)
rng = np.random.default_rng(0)
def stat(sel, f):
    pts = [i for i in items if sel(i)]
    m = f(pts); bs = []
    ts = sorted({i["task"] for i in pts})
    for _ in range(2000):
        pick = [x for t in rng.choice(len(ts), len(ts)) for x in by_t[ts[t]] if sel(x)]
        bs.append(f(pick))
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(pts)
ACC = lambda p: np.mean([i["acc"] for i in p]); MRR = lambda p: np.mean([i["rr"] for i in p])
PW = lambda p: np.mean([x for i in p for x, _ in i["pw"]]); CH = lambda p: np.mean([i["chance"] for i in p])
for name, sel in (("all", lambda i: True), ("webarena", lambda i: i["src"] == "webarena"),
                  ("mind2web (all 3 test splits)", lambda i: i["src"] != "webarena")):
    a, p, m = stat(sel, ACC), stat(sel, PW), stat(sel, MRR)
    print(f"{name:28s} n={a[3]:3d}  top-1 acc {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}] (chance {CH([i for i in items if sel(i)]):.3f})"
          f"  pairwise {p[0]:.3f} [{p[1]:.3f},{p[2]:.3f}]  MRR {m[0]:.3f} [{m[1]:.3f},{m[2]:.3f}]")
by = defaultdict(list)
for i in items:
    for x, s in i["pw"]: by[s].append(x)
print("pairwise win rate of the human action vs each rejected source:")
for s, xs in sorted(by.items(), key=lambda t: -len(t[1])): print(f"   {s:28s} n={len(xs):4d}  {np.mean(xs):.3f}")
