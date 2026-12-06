import json, sys, numpy as np
from verifier.graph.evidence import across_visits, run_facts
from verifier.graph.loops import candidates
from verifier.graph.render import render
from verifier.graph.render_concise import render_b, render_c
from verifier.graph.stage import GRAPH_BUDGET_CHARS
from verifier.data import read_jsonl
cl = {r["task"]: r for r in read_jsonl(__import__("pathlib").Path("outputs/graph/checklists_v7.jsonl"))}
sizes = {"A": [], "B": [], "C1": []}; n = 0; fc = {"A":0,"B":0,"C1":0}
for line in open("outputs/graph/graphs_dev.jsonl", encoding="utf-8"):
    g = json.loads(line); task = "|".join(g["key"].split("|")[:2])
    if task not in cl or not cl[task]["checklist"]: continue
    items = [i["item"] for i in cl[task]["checklist"]]
    lp = candidates(g); lp = {k: lp[k] for k in "abc"}
    a, f = across_visits(g), run_facts(g)
    for v, fn in (("A", render), ("B", render_b), ("C1", render_c)):
        rr = fn(g, a, f, lp, GRAPH_BUDGET_CHARS, items, "CHECKLIST")
        assert rr["survived"] == rr["must_keep"], (v, g["key"])
        sizes[v].append(rr["chars"]); fc[v] += rr["final_cut"]
        if n == 3 and v == "C1": open(sys.argv[1], "w", encoding="utf-8").write(rr["text"])
    n += 1
for v, s in sizes.items(): print(v, len(s), int(np.median(s)), int(np.mean(s)), fc[v])
