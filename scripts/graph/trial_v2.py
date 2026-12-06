import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from verifier.models import load_env
from verifier.data import read_jsonl
from verifier.graph.requirements import extract_checklist
load_env()
v1 = read_jsonl(Path("outputs/graph/checklist_trial.jsonl"))
def run(r):
    return {"task": r["task"], "task_text": r["task_text"], "v1": r["checklist"], **extract_checklist(r["task_text"], "gpt-6-luna", version=2)}
with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(run, v1))
with open("outputs/graph/checklist_trial_v2.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("ok", sum(r["ok"] for r in rows), "/", len(rows), "retries", sum(r["attempts"] > 1 for r in rows),
      "items v1", sum(len(r["v1"]) for r in rows), "v2", sum(len(r["checklist"]) for r in rows),
      "single-item v2", sum(len(r["checklist"]) == 1 for r in rows))
for r in rows:
    print("\n##", r["task"].split("|")[1], "" if r["ok"] else "FAILED " + json.dumps({k: r[k] for k in ("not_spans","too_long","missing_words")}))
    for i in r["checklist"]:
        print("  -", i["check"])
