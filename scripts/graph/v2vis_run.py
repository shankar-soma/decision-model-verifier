"""Send the v2 render WITH visual lines (verifier.graph.vision) + the unchanged v2 questions to Jev.

    python scripts/graph/v2vis_run.py dev 10.02 --dry
    python scripts/graph/v2vis_run.py dev 10.02

Cache: outputs/graph/jev_responses_v2vis.jsonl. The cap is checked against Jev input tokens summed over EVERY
outputs/graph/jev_responses*.jsonl (the older v2_run.py counted only three caches).
"""
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, ".")
from verifier.data import read_jsonl
from verifier.graph.render_v2 import V2_WORDINGS, questions_v2, render_v2
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.stage import GRAPH_BUDGET_CHARS, SHRINK
from verifier.graph.vision import load as load_visual
from verifier.models import JEV_USD_PER_M, digest, jev_request, load_env

split, CAP = sys.argv[1], float(sys.argv[2])
DRY = "--dry" in sys.argv
PER_REQ = 26
SHRINK2 = {"webarena|webarena.471|GenericAgent-meta-llama_Llama-3.3-70B-Instruct": 0.8}
OUT = Path("outputs/graph")
CACHE = OUT / "jev_responses_v2vis.jsonl"


def total_tokens() -> int:
    return sum(json.loads(l).get("usage", {}).get("input_tokens", 0)
               for p in glob.glob(str(OUT / "jev_responses*.jsonl")) for l in open(p, encoding="utf-8") if l.strip())


visual, task_images = load_visual(split)
reqs = by_goal(read_jsonl(OUT / "requirements.jsonl"))
plan, missing = [], 0
for g in map(json.loads, (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")):
    rq = reqs[run_goal(g)]["requirements"]
    vis = visual.get(g["key"], {})
    missing += sum(1 for s in g["states"] if int(s["i"]) not in vis)
    budget = int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0) * SHRINK2.get(g["key"], 1.0))
    r = render_v2(g, rq, budget, visual=vis, task_images=task_images)
    for w in range(V2_WORDINGS):
        q = list(questions_v2(w, len(rq), r["writes"]).items())
        for c in range(0, len(q), PER_REQ):
            qs = dict(q[c:c + PER_REQ])
            plan.append({"id": digest("v2vis", r["text"], json.dumps(qs, sort_keys=True)), "key": g["key"], "w": w,
                         "text": r["text"], "questions": qs, "est": 0.3221 * len(r["text"]) + 154 + 70 * len(qs)})
print(f"states without a visual description: {missing}")
rows = [json.loads(l) for l in CACHE.open(encoding="utf-8")] if CACHE.exists() else []
by_id = {r["id"]: r for r in rows}
have = {(r["id"], r["key"]) for r in rows}
copies = [{**by_id[j["id"]], "key": j["key"], "w": j["w"], "usage": {}, "copied": True}
          for j in plan if j["id"] in by_id and (j["id"], j["key"]) not in have]
if copies and not DRY:
    with CACHE.open("a", encoding="utf-8") as f:
        for c in copies:
            f.write(json.dumps(c) + "\n")
todo = [j for j in plan if j["id"] not in by_id]
used = total_tokens()
est = sum(j["est"] for j in todo)
print(f"{split}: {len(plan)} requests, {len(todo)} to send; graph Jev spent ${used * JEV_USD_PER_M / 1e6:.4f}; "
      f"est ${est * JEV_USD_PER_M / 1e6:.4f}; cap ${CAP}", flush=True)
if DRY or not todo:
    sys.exit()
load_env()
fails = 0


def send(j):
    try:
        return j, jev_request(j["text"], j["questions"])
    except Exception as e:  # noqa: BLE001
        return j, e


with ThreadPoolExecutor(6) as pool, CACHE.open("a", encoding="utf-8") as f:
    for b in range(0, len(todo), 6):
        batch = todo[b:b + 6]
        if (used + 1.15 * sum(j["est"] for j in batch)) * JEV_USD_PER_M / 1e6 > CAP:
            print("stopping: would pass the cap")
            break
        for j, res in pool.map(send, batch):
            if isinstance(res, Exception):
                fails += 1
                print("fail", j["key"], repr(res)[:120])
                continue
            used += res.get("usage", {}).get("input_tokens", 0)
            f.write(json.dumps({"id": j["id"], "key": j["key"], "w": j["w"], **res}) + "\n")
            f.flush()
print(f"done; failures {fails}; graph Jev spend ${total_tokens() * JEV_USD_PER_M / 1e6:.4f}")
