"""Send render_v2 + questions_v2 for every run of a split to Jev. Cached by request id; hard cap on total graph spend."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, ".")
from verifier.models import JEV_USD_PER_M, digest, jev_request, load_env
from verifier.data import read_jsonl
from verifier.graph.render_v2 import render_v2, questions_v2, V2_WORDINGS
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.stage import GRAPH_BUDGET_CHARS, SHRINK

split, CAP = sys.argv[1], float(sys.argv[2]); DRY = "--dry" in sys.argv
PER_REQ = 26
SHRINK2 = {"webarena|webarena.471|GenericAgent-meta-llama_Llama-3.3-70B-Instruct": 0.8}  # Jev HTTP 400 at full size (2026-12-06)
OUT = Path("outputs/graph"); V1 = OUT / "jev_responses.jsonl"
REASON = "--reasoning" in sys.argv
V2 = OUT / ("jev_responses_v2r.jsonl" if REASON else "jev_responses_v2.jsonl")
OTHER = OUT / ("jev_responses_v2.jsonl" if REASON else "jev_responses_v2r.jsonl")
RS = {r["key"]: r["reasoning"] for r in map(json.loads, (OUT / f"reasoning_{split}.jsonl").open(encoding="utf-8"))} if REASON else {}
tok = lambda p: sum(json.loads(l).get("usage", {}).get("input_tokens", 0) for l in p.open(encoding="utf-8")) if p.exists() else 0
reqs = by_goal(read_jsonl(OUT / "requirements.jsonl"))
done = {json.loads(l)["id"] for l in V2.open(encoding="utf-8")} if V2.exists() else set()
plan = []
for g in map(json.loads, (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")):
    rq = reqs[run_goal(g)]["requirements"]
    if REASON and g["key"] not in RS: sys.exit(f"no reasoning for {g['key']}")
    r = render_v2(g, rq, int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0) * SHRINK2.get(g["key"], 1.0)), RS.get(g["key"]) if REASON else None)
    for w in range(V2_WORDINGS):
        q = list(questions_v2(w, len(rq), r["writes"]).items())
        for c in range(0, len(q), PER_REQ):
            qs = dict(q[c:c + PER_REQ])
            plan.append({"id": digest("v2", r["text"], json.dumps(qs, sort_keys=True)), "key": g["key"], "w": w,
                         "text": r["text"], "questions": qs, "est": 0.3221 * len(r["text"]) + 154 + 70 * len(qs)})
rows = [json.loads(l) for l in V2.open(encoding="utf-8")] if V2.exists() else []
by_id = {r["id"]: r for r in rows}; have = {(r["id"], r["key"]) for r in rows}
copies = [{**by_id[j["id"]], "key": j["key"], "w": j["w"], "usage": {}, "copied": True}
          for j in plan if j["id"] in by_id and (j["id"], j["key"]) not in have]
if copies and not DRY:
    with V2.open("a", encoding="utf-8") as f:
        for c in copies: f.write(json.dumps(c) + chr(10))
print(f"identical renders reused (no cost): {len(copies)}")
todo = [j for j in plan if j["id"] not in done]
used = tok(V1) + tok(V2) + tok(OTHER)
est = sum(j["est"] for j in todo)
print(f"{split}: {len(plan)} requests, {len(todo)} to send; spent ${used * JEV_USD_PER_M / 1e6:.4f}; "
      f"est ${est * JEV_USD_PER_M / 1e6:.4f}; cap ${CAP}", flush=True)
if DRY or not todo: sys.exit()
load_env()
fails = 0
def send(j):
    try: return j, jev_request(j["text"], j["questions"])
    except Exception as e: return j, e
with ThreadPoolExecutor(6) as pool, V2.open("a", encoding="utf-8") as f:
    for b in range(0, len(todo), 6):
        batch = todo[b:b + 6]
        if (used + 1.15 * sum(j["est"] for j in batch)) * JEV_USD_PER_M / 1e6 > CAP:
            print("stopping: would pass the cap"); break
        for j, res in pool.map(send, batch):
            if isinstance(res, Exception): fails += 1; print("fail", j["key"], repr(res)[:120]); continue
            used += res.get("usage", {}).get("input_tokens", 0)
            f.write(json.dumps({"id": j["id"], "key": j["key"], "w": j["w"], **res}) + chr(10)); f.flush()
        if b % 120 == 0: print(f"  {b + len(batch)}/{len(todo)} sent, spend ${used * JEV_USD_PER_M / 1e6:.4f}", flush=True)
used = tok(V1) + tok(V2) + tok(OTHER)
print(f"done; failures {fails}; graph Jev spend ${used * JEV_USD_PER_M / 1e6:.4f}")
