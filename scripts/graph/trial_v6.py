import csv, json, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from verifier.models import load_env
from verifier.data import read_jsonl
from verifier.graph.requirements import extract_checklist_v6
load_env()
v5 = read_jsonl(Path("outputs/graph/checklist_trial_v5.jsonl"))
reqs = read_jsonl(Path("outputs/graph/requirements.jsonl"))
seen = {r["task"] for r in v5}
unseen = random.Random(1).sample(sorted(r["task"] for r in reqs if r["task"] not in seen), 30)
texts = {r["task"]: r["task_text"] for r in reqs}
jobs = [{"task": r["task"], "task_text": r["task_text"], "group": r["group"], "v5": r["v5"]["checklist"]} for r in v5]
jobs += [{"task": t, "task_text": texts[t], "group": "unseen", "v5": None} for t in unseen]
def run(j):
    return {**j, "v6": extract_checklist_v6(j["task_text"], "gpt-6-luna")}
with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(run, jobs))
with open("outputs/graph/checklist_trial_v6.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("outputs/graph/labels/checklist_v6_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["task_n", "group", "task", "task_text", "analysis", "item", "checklist_item", "question_sent_to_jev", "from_task_words", "verdict", "notes"])
    for t, r in enumerate(rows, 1):
        name = r["task"].split("|")[1]
        for k, (i, q) in enumerate(zip(r["v6"]["checklist"], r["v6"]["questions"]), 1):
            w.writerow([t, r["group"], name, r["task_text"] if k == 1 else "", r["v6"]["analysis"] if k == 1 else "", k, i["item"], q, " | ".join(i["from"]), "", ""])
        w.writerow([t, r["group"], name, "", "", "MISSING", "(write any requirement the checklist left out; blank if none)", "", "", "", ""])
for g in ("trial", "fresh", "unseen"):
    rs = [r for r in rows if r["group"] == g]
    n = [len(r["v6"]["checklist"]) for r in rs]
    words = [len(i["item"].replace("—", " ").split()) for r in rs for i in r["v6"]["checklist"]]
    v5n = sum(len(r["v5"]) for r in rs) if g != "unseen" else "-"
    print(g, "ok", sum(r["v6"]["ok"] for r in rs), "/30 retries", sum(r["v6"]["attempts"] > 1 for r in rs),
          "| items v5", v5n, "v6", sum(n), "| single", n.count(1), "| max", max(n), "| mean words %.1f" % (sum(words) / len(words)))
for r in rows:
    print("\n##", r["group"], r["task"].split("|")[1][:70], "" if r["v6"]["ok"] else "FAILED " + json.dumps({k: r["v6"][k] for k in ("not_spans", "too_long", "missing_words")}, ensure_ascii=False))
    if r["group"] == "unseen": print("  TASK:", r["task_text"][:300])
    for i in r["v6"]["checklist"]: print("  -", i["item"])
