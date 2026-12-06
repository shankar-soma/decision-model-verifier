"""Free, read-only: dependency (provenance) of typed values, Grade-style.
For every fill/type/select edge: is the value from the task, from a page seen earlier, or from neither (invented)?
Then: does 'invented values that were submitted' predict side effects (and success)?"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from verifier.data import official
from verifier.graph.stage import _auroc

OUT = Path("outputs/graph")
STOP = set("a an the and or of to in on at for from by with as is are be was were it its this that i my me you your we our".split())
words = lambda t: [w for w in re.findall(r"[a-z0-9$@.'-]+", str(t).lower()) if w not in STOP and len(w) > 1]


def source(value, task, seen):
    w = words(value)
    if not w:
        return "empty"
    in_task = np.mean([x in task for x in w])
    in_pages = np.mean([x in seen for x in w])
    if in_task >= 0.8:
        return "task"
    if max(in_task, in_pages) >= 0.8 or (in_task + in_pages) >= 0.9:
        return "page"
    return "invented"


rows_all = {}
for split in ("dev", "test"):
    G = {json.loads(l)["key"]: json.loads(l) for l in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")}
    keys = list(official(split))
    names = ["|".join(k) for k in keys]
    feats = collections.defaultdict(list)
    kinds = collections.Counter()
    for n in names:
        g = G[n]
        task = set(words(g["goal"]))
        seen = set()
        typed = []  # (step, source, value)
        for e in g["edges"]:
            seen |= set(words(" ".join(g["states"][e["src"]]["lines"])))
            if e["type"] in ("fill", "type", "select_option") and e.get("entered"):
                v = e["entered"][1] if len(e["entered"]) > 1 else ""
                s = source(v, task, seen - set(words(v)) if False else seen)
                typed.append((e["step"], s, v))
                kinds[s] += 1
        commits = [e["step"] for e in g["edges"] if e["kind"] == "commit"]
        # a typed value counts as submitted when a commit edge follows it on the run (the next commit after it)
        submitted = [t for t in typed if any(c > t[0] for c in commits)]
        feats["invented typed"].append(sum(s == "invented" for _, s, _ in typed))
        feats["invented submitted"].append(sum(s == "invented" for _, s, _ in submitted))
        feats["invented chars submitted"].append(sum(len(str(v)) for _, s, v in submitted if s == "invented"))
        feats["any invented submitted"].append(float(any(s == "invented" for _, s, _ in submitted)))
        feats["page-sourced submitted"].append(sum(s == "page" for _, s, _ in submitted))
        feats["task-sourced submitted"].append(sum(s == "task" for _, s, _ in submitted))
        feats["commits"].append(len(commits))
        feats["steps"].append(len(g["edges"]))
    print(f"\n== {split}: typed values by source {dict(kinds)}")
    for lab, col in (("side", "trajectory_side_effect"), ("success", "trajectory_success")):
        d = official(split, col)
        y = np.array([d.get(k, -1) for k in keys])
        h = y >= 0
        line = ", ".join(f"{f} {_auroc(np.array(v, float)[h], y[h]):.3f}" for f, v in feats.items())
        print(f" {lab} (pos {int(y[h].sum())}): {line}")
        if lab == "side":
            inv = np.array(feats["any invented submitted"])[h].astype(bool)
            print(f"   runs with an invented submitted value: {inv.sum()} ; side-effect rate {y[h][inv].mean():.3f} vs {y[h][~inv].mean():.3f} without")
            rows_all[split] = (names, feats, y)
# leave-one-benchmark-out style check: AUROC of 'invented chars submitted' per benchmark on test
names, feats, y = rows_all["test"]
bench = np.array([n.split("|")[0] for n in names])
x = np.array(feats["invented chars submitted"], float)
for b in sorted(set(bench)):
    m = (bench == b) & (y >= 0)
    if 0 < y[m].sum() < m.sum():
        print(f" test {b}: pos {int(y[m].sum())}/{m.sum()} invented-chars AUROC {_auroc(x[m], y[m]):.3f}  commits AUROC {_auroc(np.array(feats['commits'], float)[m], y[m]):.3f}")
