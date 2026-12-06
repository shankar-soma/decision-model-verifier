import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from verifier.models import load_env
from verifier.data import read_jsonl
from verifier.graph.requirements import extract_checklist_v4, flatten
load_env()
v3 = read_jsonl(Path("outputs/graph/checklist_trial_v3.jsonl"))
def run(r):
    return {"task": r["task"], "task_text": r["task_text"], "group": r["group"], "v3": r["v3"]["checklist"],
            "v4": extract_checklist_v4(r["task_text"], "gpt-6-luna")}
with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(run, v3))
with open("outputs/graph/checklist_trial_v4.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for g in ("trial", "fresh"):
    rs = [r for r in rows if r["group"] == g]
    n = [len(flatten(r["v4"]["checklist"])) for r in rs]
    w3 = [len(i["check"].split()) for r in rs for i in r["v3"]]
    w4 = [len(e["item"].split()) for r in rs for e in flatten(r["v4"]["checklist"])]
    print(g, "ok", sum(r["v4"]["ok"] for r in rs), "/", len(rs), "retries", sum(r["v4"]["attempts"] > 1 for r in rs),
          "| items v3", len(w3), "v4", sum(n), "| mean words v3 %.1f v4 %.1f" % (sum(w3)/len(w3), sum(w4)/len(w4)))
for r in rows:
    if not r["v4"]["ok"]:
        print("FAILED", r["task"].split("|")[1], {k: r["v4"][k] for k in ("not_spans", "too_long", "missing_words")})
