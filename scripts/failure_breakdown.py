"""Where Jev on the short record goes wrong on test: false accepts and false rejects by agent, benchmark and run features."""
from __future__ import annotations

import collections
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verifier.data import official, read_jsonl
from verifier.metrics import auroc, best_threshold, prf

features = {tuple(r["key"]): r for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl")}
score = {tuple(r["key"]): r["values"]["success"] for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl")
         if r["arm"] == "record" and r["qset"] == "main"}
dev, test = official("dev"), official("test")
cut = best_threshold(np.array([score[k] for k in dev]), np.array(list(dev.values())))
keys = list(test)
y = np.array([test[k] for k in keys])
p = np.array([score[k] for k in keys])
accepted = p >= cut
fa, fr = accepted & (y == 0), ~accepted & (y == 1)
print(f"Jev on the record, test: {len(keys)} runs, {int(y.sum())} successes, cut {cut:.3f} from dev")
print(f"accepted {int(accepted.sum())}: {int(fa.sum())} false accepts (FASR {fa.sum() / accepted.sum():.1%}); "
      f"rejected {int((~accepted).sum())}: {int(fr.sum())} false rejects\n")


def table(title: str, group) -> None:
    rows = collections.defaultdict(lambda: [0, 0, 0, 0])
    for k, yy, a in zip(keys, y, accepted):
        r = rows[group(k)]
        r[0] += 1
        r[1] += int(yy)
        r[2] += int(a and not yy)
        r[3] += int(not a and yy)
    print(title)
    print(f'  {"":34s} runs  success%  false-acc  FASR   false-rej  recall')
    for name, (n, s, f, m) in sorted(rows.items()):
        acc = sum(1 for k, a in zip(keys, accepted) if group(k) == name and a)
        recall = 1 - m / s if s else float("nan")
        print(f"  {str(name)[:34]:34s} {n:4d}  {100 * s / n:7.1f}  {f:9d}  {f / acc if acc else float('nan'):5.1%}  {m:9d}  {recall:6.1%}")
    print()


agent = lambda k: k[2].replace("GenericAgent-", "")
table("by agent", agent)
table("by benchmark", lambda k: k[0])
table("by whether the run ended with a final message", lambda k: "final message" if features[k]["features"]["has_answer"] else "no final message")
table("by whether the agent reported the task infeasible", lambda k: "reported infeasible" if features[k]["features"]["says_infeasible"] else "did not")
table("by number of listed changes", lambda k: "no changes" if features[k]["n_changes"] == 0 else "1-2 changes" if features[k]["n_changes"] <= 2 else "3+ changes")
print("AUROC by agent (success):")
for a in sorted({agent(k) for k in keys}):
    idx = [i for i, k in enumerate(keys) if agent(k) == a]
    print(f"  {a:40s} {auroc([(p[i], y[i]) for i in idx]):.3f}")
