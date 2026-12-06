import csv, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from verifier.models import load_env
from verifier.data import read_jsonl
from verifier.graph.requirements import extract_checklist_v5, flatten
load_env()
v4 = read_jsonl(Path("outputs/graph/checklist_trial_v4.jsonl"))
def run(r):
    return {"task": r["task"], "task_text": r["task_text"], "group": r["group"], "v4": r["v4"]["checklist"],
            "v5": extract_checklist_v5(r["task_text"], "gpt-6-luna")}
with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(run, v4))
with open("outputs/graph/checklist_trial_v5.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("outputs/graph/labels/checklist_v5_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["task_n", "group", "task", "task_text", "item", "checklist_item", "question_sent_to_jev", "from_task_words", "verdict", "notes"])
    for t, r in enumerate(rows, 1):
        name = r["task"].split("|")[1]
        for k, (i, q) in enumerate(zip(r["v5"]["checklist"], r["v5"]["questions"]), 1):
            w.writerow([t, r["group"], name, r["task_text"] if k == 1 else "", k, i["item"], q, " | ".join(i["from"]), "", ""])
        w.writerow([t, r["group"], name, "", "MISSING", "(write any requirement the checklist left out; blank if none)", "", "", "", ""])
for g in ("trial", "fresh"):
    rs = [r for r in rows if r["group"] == g]
    n4 = sum(len(flatten(r["v4"])) for r in rs); n5 = sum(len(r["v5"]["checklist"]) for r in rs)
    words = [len(i["item"].replace("—", " ").split()) for r in rs for i in r["v5"]["checklist"]]
    print(g, "ok", sum(r["v5"]["ok"] for r in rs), "/30 retries", sum(r["v5"]["attempts"] > 1 for r in rs),
          "| items v4", n4, "v5", n5, "| single", sum(len(r["v5"]["checklist"]) == 1 for r in rs),
          "| mean words %.1f" % (sum(words) / len(words)))
for r in rows:
    print("\n##", r["group"], r["task"].split("|")[1][:70], "" if r["v5"]["ok"] else "FAILED " + json.dumps({k: r["v5"][k] for k in ("not_spans", "too_long", "missing_words")}, ensure_ascii=False))
    for i in r["v5"]["checklist"]: print("  -", i["item"])
