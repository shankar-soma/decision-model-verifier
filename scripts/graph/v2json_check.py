import json, os, sys, re
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from v2_json import to_json
from verifier.data import read_jsonl
from verifier.graph.render_v2 import render_v2
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.stage import GRAPH_BUDGET_CHARS, SHRINK
reqs = by_goal(read_jsonl(Path("outputs/graph/requirements.jsonl")))
W = lambda s: Counter(w.lower() for w in re.findall(r"[A-Za-z0-9]+", s))
lost_all = Counter(); worst = []; ratio = []
for l in open("outputs/graph/graphs_dev.jsonl", encoding="utf-8"):
    g = json.loads(l); rq = reqs[run_goal(g)]["requirements"]
    t = render_v2(g, rq, int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0)))["text"]
    o = to_json(t); j = json.dumps(o, ensure_ascii=False)
    lost = W(t) - W(j.replace("_", " "))
    lost_all.update(lost); worst.append((sum(lost.values()), g["key"], dict(lost.most_common(8)))); ratio.append(len(j)/len(t))
print(len(worst), "runs; most-lost:", lost_all.most_common(25))
for w in sorted(worst, key=lambda x: x[0])[-3:]: print(w)
ratio.sort(); print("json/text chars median %.2f max %.2f" % (ratio[len(ratio)//2], ratio[-1]))
