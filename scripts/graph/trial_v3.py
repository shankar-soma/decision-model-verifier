import json, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from verifier.models import load_env
from verifier.data import read_jsonl
from verifier.graph.requirements import extract_checklist, check_checklist, MAX_CHECK_WORDS_V2
load_env()
v2 = read_jsonl(Path("outputs/graph/checklist_trial_v2.jsonl"))
# the two v2 failures under the fixed checker
for r in v2:
    if not r["ok"]:
        print("v2 failure rechecked:", r["task"].split("|")[1][:60], check_checklist(r["task_text"], r["checklist"], MAX_CHECK_WORDS_V2, loose=True)["ok"])
seen = {r["task"] for r in v2}
pool = sorted(r["task"] for r in read_jsonl(Path("outputs/graph/requirements.jsonl")) if r["task"] not in seen)
texts = {r["task"]: r["task_text"] for r in read_jsonl(Path("outputs/graph/requirements.jsonl"))}
fresh = random.Random(0).sample(pool, 30)
jobs = [(t, texts[t], "trial") for t in sorted(seen)] + [(t, texts[t], "fresh") for t in fresh]
def run(j):
    t, text, group = j
    out = {"task": t, "task_text": text, "group": group, "v3": extract_checklist(text, "gpt-6-luna", version=3)}
    if group == "fresh":
        out["v2"] = extract_checklist(text, "gpt-6-luna", version=2)
    else:
        out["v2"] = next({"checklist": r["checklist"], "ok": r["ok"]} for r in v2 if r["task"] == t)
    return out
with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(run, jobs))
with open("outputs/graph/checklist_trial_v3.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for g in ("trial", "fresh"):
    rs = [r for r in rows if r["group"] == g]
    for v in ("v2", "v3"):
        print(g, v, "ok", sum(r[v]["ok"] for r in rs), "/", len(rs), "items", sum(len(r[v]["checklist"]) for r in rs),
              "single", sum(len(r[v]["checklist"]) == 1 for r in rs))
