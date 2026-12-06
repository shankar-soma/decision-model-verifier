"""Same content and questions as the v2 text run, but sent to Jev as a structured JSON `state`.
Args: split cap [--dry] [--one] [--flat] [--edges] [--choice]
  --edges : add CAUSAL_EDGES (code-derived) to the state
  --choice: choice questions (score = P(positive option)) instead of noul
  --one : send a single request (format check) and print the answer
  --flat: top-level state keys with JSON-string values (fallback if nested objects are refused)
Cache: outputs/graph/jev_responses_v2json.jsonl. Hard cap counts every graph Jev cache."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_json import to_json
from v2_edges import add_edges, questions_choice, positive_prob
from verifier.models import JEV_MODEL, JEV_USD_PER_M, digest, load_env, post_json
from verifier.data import read_jsonl
from verifier.graph.render_v2 import render_v2, questions_v2, V2_WORDINGS
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.stage import GRAPH_BUDGET_CHARS, SHRINK

split, CAP = sys.argv[1], float(sys.argv[2])
DRY, ONE, FLAT = "--dry" in sys.argv, "--one" in sys.argv, "--flat" in sys.argv
EDGES, CHOICE = "--edges" in sys.argv, "--choice" in sys.argv
TAG = "v2json" + ("edges" if EDGES else "") + ("choice" if CHOICE else "")
PER_REQ = 26
SHRINK2 = {"webarena|webarena.471|GenericAgent-meta-llama_Llama-3.3-70B-Instruct": 0.8}  # as in the v2 text run
OUT = Path("outputs/graph"); CACHE = OUT / f"jev_responses_{TAG}.jsonl"
ALL = sorted(set(OUT.glob("jev_responses*.jsonl")) | {CACHE})
tok = lambda p: sum(json.loads(l).get("usage", {}).get("input_tokens", 0) for l in p.open(encoding="utf-8")) if p.exists() else 0


def state_of(obj):
    return {k: json.dumps(v, ensure_ascii=False) for k, v in obj.items()} if FLAT else obj


def ask(state, questions):
    body = {"model": JEV_MODEL, "state": state,
            "questions": {n: (q if isinstance(q, dict) else {"type": "noul", "instructions": q}) for n, q in questions.items()}}
    t0 = time.perf_counter()
    out = post_json("https://api.typesafe.ai/v1/systemone", body, os.environ["JEV_API"])
    if CHOICE:
        probs = {n: out["answers"][n]["probabilities"] for n in questions}
        return {"values": {n: positive_prob(n, p) for n, p in probs.items()}, "probabilities": probs,
                "usage": out.get("usage") or {}, "seconds": time.perf_counter() - t0}
    return {"values": {n: float(out["answers"][n]["noul"]) for n in questions},
            "usage": out.get("usage") or {}, "seconds": time.perf_counter() - t0}


reqs = by_goal(read_jsonl(OUT / "requirements.jsonl"))
plan = []
for g in map(json.loads, (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")):
    rq = reqs[run_goal(g)]["requirements"]
    r = render_v2(g, rq, int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0) * SHRINK2.get(g["key"], 1.0)))
    st = state_of(add_edges(to_json(r["text"])) if EDGES else to_json(r["text"]))
    sj = json.dumps(st, ensure_ascii=False, sort_keys=True)
    for w in range(V2_WORDINGS):
        q = list((questions_choice if CHOICE else questions_v2)(w, len(rq), r["writes"]).items())
        for c in range(0, len(q), PER_REQ):
            qs = dict(q[c:c + PER_REQ])
            plan.append({"id": digest(TAG + ("flat" if FLAT else ""), sj, json.dumps(qs, sort_keys=True)),
                         "key": g["key"], "w": w, "state": st, "questions": qs,
                         "est": 0.3221 * len(sj) + 154 + (0.3221 * len(json.dumps(qs)) / len(qs) + 20 if CHOICE else 70) * len(qs)})
rows = [json.loads(l) for l in CACHE.open(encoding="utf-8")] if CACHE.exists() else []
by_id = {r["id"]: r for r in rows}; have = {(r["id"], r["key"]) for r in rows}
copies = [{**by_id[j["id"]], "key": j["key"], "w": j["w"], "usage": {}, "copied": True}
          for j in plan if j["id"] in by_id and (j["id"], j["key"]) not in have]
if copies and not DRY:
    with CACHE.open("a", encoding="utf-8") as f:
        for c in copies: f.write(json.dumps(c) + chr(10))
todo = [j for j in plan if j["id"] not in by_id]
used = sum(map(tok, ALL)); est = sum(j["est"] for j in todo)
print(f"{split}: {len(plan)} requests, {len(todo)} to send; graph spend so far ${used * JEV_USD_PER_M / 1e6:.4f}; "
      f"est ${est * JEV_USD_PER_M / 1e6:.4f}; cap ${CAP}", flush=True)
if DRY or not todo: sys.exit()
load_env()
if ONE:
    j = min(todo, key=lambda j: j["est"])
    res = ask(j["state"], j["questions"])
    print(j["key"], "| input tokens", res["usage"].get("input_tokens"), "| est", round(j["est"]))
    print(json.dumps(res["values"], indent=1)[:800])
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": j["id"], "key": j["key"], "w": j["w"], **res}) + chr(10))
    sys.exit()
fails = 0
def send(j):
    try: return j, ask(j["state"], j["questions"])
    except Exception as e: return j, e
with ThreadPoolExecutor(6) as pool, CACHE.open("a", encoding="utf-8") as f:
    for b in range(0, len(todo), 6):
        batch = todo[b:b + 6]
        if (used + 1.15 * sum(j["est"] for j in batch)) * JEV_USD_PER_M / 1e6 > CAP:
            print("stopping: would pass the cap"); break
        for j, res in pool.map(send, batch):
            if isinstance(res, Exception): fails += 1; print("fail", j["key"], repr(res)[:120]); continue
            used += res.get("usage", {}).get("input_tokens", 0)
            f.write(json.dumps({"id": j["id"], "key": j["key"], "w": j["w"], **res}) + chr(10)); f.flush()
        if b % 120 == 0: print(f"  {b + len(batch)}/{len(todo)} sent, spend ${used * JEV_USD_PER_M / 1e6:.4f}", flush=True)
print(f"done; failures {fails}; graph Jev spend ${sum(map(tok, ALL)) * JEV_USD_PER_M / 1e6:.4f}")
