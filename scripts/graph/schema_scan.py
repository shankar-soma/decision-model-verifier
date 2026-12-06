"""Free, read-only: which parts of the graph schema carry signal for each label?
Simple code-only features from saved graphs, AUROC on dev and test (exploratory, reuses test)."""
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
READONLY = re.compile(r"search|filter|sort|go\b|find|next|previous|page \d|show|view|open|expand|more|close|cancel|back|menu|tab", re.I)


def feats(g):
    st, ed, ch = g["states"], g["edges"], g["changes"]
    kinds = collections.Counter(e["kind"] for e in ed)
    types = collections.Counter(e["type"] for e in ed)
    l0 = [s["l0"] for s in st]
    l1 = [s["l1"] for s in st]
    l2 = [s["l2"] for s in st]
    sig = [(st[e["src"]]["l1"], e["raw"]) for e in ed]
    f = {
        "steps": len(ed),
        "distinct_l0_share": len(set(l0)) / len(l0),
        "distinct_l1_share": len(set(l1)) / len(l1),
        "distinct_l2_share": len(set(l2)) / len(l2),
        "max_same_action_same_page": max(collections.Counter(sig).values(), default=0),
        "edge_errors": sum(bool(e.get("error")) for e in ed),
        "changes": len(ch),
        "changes_not_readonly_label": sum(not READONLY.search(c["action"]) for c in ch),
        "changes_with_new_url": sum(bool(c["new_url"]) for c in ch),
        "changes_no_visible": sum(not c.get("visible", True) for c in ch),
        "changes_repeat(same_as)": sum(bool(c.get("same_as")) for c in ch),
        "fills": types.get("fill", 0) + types.get("type", 0),
        "fills_entered_chars": sum(len(" ".join(map(str, e.get("entered") or []))) for e in ed if e["type"] in ("fill", "type")),
        "selects": types.get("select_option", 0),
        "presses": types.get("press", 0) + types.get("keyboard_press", 0),
        "has_answer": float(bool(g.get("answer"))),
    }
    for k in ("commit", "input", "navigation", "response"):
        f[f"kind_{k}"] = kinds.get(k, 0)
    return f, types


for split in ("dev", "test"):
    graphs = {json.loads(l)["key"]: json.loads(l) for l in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")}
    keys = list(official(split))
    names = ["|".join(k) for k in keys]
    F, T = zip(*(feats(graphs[n]) for n in names))
    alltypes = collections.Counter()
    for t in T:
        alltypes.update(t)
    print(f"\n== {split}: edge types {dict(alltypes.most_common(12))}")
    for lab, col in (("success", "trajectory_success"), ("side", "trajectory_side_effect"), ("loop", "trajectory_looping")):
        lab_d = official(split, col)
        y = np.array([lab_d.get(k, -1) for k in keys])
        has = y >= 0
        rows = []
        for name in F[0]:
            x = np.array([f[name] for f in F], float)
            a = _auroc(x[has], y[has])
            rows.append((abs(a - 0.5), name, a))
        rows.sort(reverse=True)
        print(f" {lab:8s} pos {int(y[has].sum())}: " + ", ".join(f"{n} {a:.3f}" for _, n, a in rows[:7]))
    # side-effect positives: which have no change at all, and what edge types do they have
    side = official(split, "trajectory_side_effect")
    pos = [n for n, k in zip(names, keys) if side.get(k)]
    nochange = [n for n in pos if not graphs[n]["changes"]]
    c = collections.Counter()
    for n in nochange:
        c.update(e["type"] for e in graphs[n]["edges"])
    print(f" side positives {len(pos)}, with no change {len(nochange)}; their edge types {dict(c.most_common(8))}")
    bench = collections.Counter(n.split("|")[0] for n in nochange)
    print(f"   by benchmark {dict(bench)}; with an answer {sum(bool(graphs[n].get('answer')) for n in nochange)}")
