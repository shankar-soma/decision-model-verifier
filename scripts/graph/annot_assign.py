import csv, json, sys
from collections import defaultdict, Counter
sys.path.insert(0, ".")
from verifier.graph.render_v2 import render_v2
rows = list(csv.DictReader(open("data/annotations.csv", encoding="utf-8-sig")))
prim = {}
for r in rows: prim.setdefault((r["benchmark"], r["task_id"], r["model_name"]), r)
by_task = defaultdict(set); by_agent = defaultdict(Counter)
for k, r in prim.items():
    by_task[(k[0], k[1].replace(".resized", "").replace(".improved", ""))].add(r["annotator_name"]); by_agent[r["annotator_name"]][k[2][13:25]] += 1
n1 = sum(len(v) == 1 for v in by_task.values())
print(f"tasks: {len(by_task)}; tasks whose runs all have the same primary annotator: {n1}")
print("agents per annotator:", {a: dict(c) for a, c in sorted(by_agent.items())})
graphs = {}
for sp in ("dev", "test"):
    for l in open(f"outputs/graph/graphs_{sp}.jsonl", encoding="utf-8"):
        g = json.loads(l); graphs[tuple(g["key"].split("|"))] = g
print("\nside-effect rate among runs WITH >=1 write vs without, per annotator:")
st = defaultdict(Counter)
for k, g in graphs.items():
    r = prim.get(k)
    if not r or r["trajectory_side_effect"] not in ("Yes", "No"): continue
    w = bool(render_v2(g)["writes"]); a = r["annotator_name"]; se = r["trajectory_side_effect"] == "Yes"
    st[a][("w" if w else "nw", "n")] += 1; st[a][("w" if w else "nw", "se")] += se
for a, c in sorted(st.items()):
    f = lambda t: f"{100*c[(t,'se')]/c[(t,'n')]:5.1f}% of {c[(t,'n')]:3d}" if c[(t, 'n')] else "   -"
    print(f"  {a}: with write {f('w')} | no write {f('nw')}")
