"""Exploratory: run render_v2 + questions_v2 through Jev on dev runs the frozen config got wrong (success, side),
plus a random control sample of runs it got right. Hard stop at the $5.02 graph Jev cap. Real data only."""
import json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, ".")
from verifier.models import JEV_USD_PER_M, digest, jev_request, load_env
from verifier.data import read_jsonl
from verifier.graph.render_v2 import render_v2, questions_v2, V2_WORDINGS
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.stage import GRAPH_BUDGET_CHARS, SHRINK

CAP, MARGIN, PER_REQ = 5.02, 0.004, 26
OUT = Path("outputs/graph")
V1_CACHE, V2_CACHE = OUT / "jev_responses.jsonl", OUT / "jev_responses_v2.jsonl"
SCR = Path(sys.argv[1]); DRY = "--dry" in sys.argv

def tokens(path):
    return sum(json.loads(l).get("usage", {}).get("input_tokens", 0) for l in path.open(encoding="utf-8")) if path.exists() else 0

errs = json.load(open(SCR / "dev_errors.json"))
K = lambda k: k if isinstance(k, str) else "|".join(k)
targets = sorted({K(k) for lab in ("success", "side") for part in ("missed", "false_alarm") for k, _ in errs[lab][part]})
reqs = by_goal(read_jsonl(OUT / "requirements.jsonl"))
graphs = {g["key"]: g for g in map(json.loads, (OUT / "graphs_dev.jsonl").open(encoding="utf-8"))}

def jobs_for(key):
    g = graphs[key]; rq = reqs[run_goal(g)]["requirements"]
    r = render_v2(g, rq, int(GRAPH_BUDGET_CHARS * SHRINK.get(key, 1.0)))
    out = []
    for w in range(V2_WORDINGS):
        q = list(questions_v2(w, len(rq), r["writes"]).items())
        for c in range(0, len(q), PER_REQ):
            qs = dict(q[c:c + PER_REQ])
            est = 0.3221 * len(r["text"]) + 154 + 70 * len(qs)
            out.append({"id": digest("v2", r["text"], json.dumps(qs, sort_keys=True)), "key": key, "w": w,
                        "text": r["text"], "questions": qs, "est": est, "writes": len(r["writes"])})
    return out

done = {json.loads(l)["id"] for l in V2_CACHE.open(encoding="utf-8")} if V2_CACHE.exists() else set()
spent = (tokens(V1_CACHE) + tokens(V2_CACHE)) * JEV_USD_PER_M / 1e6
room = CAP - MARGIN - spent
plan = [j for k in targets for j in jobs_for(k)]
cost_t = sum(j["est"] for j in plan if j["id"] not in done) * JEV_USD_PER_M / 1e6
others = sorted(set(graphs) - set(targets)); random.Random(0).shuffle(others)
controls = []
left = room - cost_t
for k in others:
    js = jobs_for(k); c = sum(j["est"] for j in js if j["id"] not in done) * JEV_USD_PER_M / 1e6
    if c <= left:
        controls.append(k); plan += js; left -= c
print(f"spent ${spent:.4f} of ${CAP}; error runs {len(targets)} (est ${cost_t:.4f}); controls {len(controls)}; "
      f"est total ${room - left:.4f}; left after ~${CAP - spent - (room - left):.4f}")
json.dump({"targets": targets, "controls": controls}, open(SCR / "v2_trial_runs.json", "w"), indent=1)
if DRY: sys.exit()

load_env()
todo = [j for j in plan if j["id"] not in done]
print(f"sending {len(todo)} requests", flush=True)
def send(j):
    return j, jev_request(j["text"], j["questions"])
used = tokens(V1_CACHE) + tokens(V2_CACHE)
with ThreadPoolExecutor(6) as pool, V2_CACHE.open("a", encoding="utf-8") as f:
    for b in range(0, len(todo), 6):
        batch = todo[b:b + 6]
        if (used + sum(j["est"] * 1.15 for j in batch)) * JEV_USD_PER_M / 1e6 > CAP:
            print(f"stopping before batch {b // 6}: would pass the cap"); break
        for j, res in pool.map(send, batch):
            used += res.get("usage", {}).get("input_tokens", 0)
            f.write(json.dumps({"id": j["id"], "key": j["key"], "w": j["w"], **res}) + chr(10)); f.flush()
print(f"done; graph Jev spend now ${(tokens(V1_CACHE) + tokens(V2_CACHE)) * JEV_USD_PER_M / 1e6:.4f}")
