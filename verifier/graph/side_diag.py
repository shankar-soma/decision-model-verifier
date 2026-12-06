"""Free side-effect diagnostic (no model calls; saved graphs and human labels only). Exploratory: uses dev and
test runs, and the test split was already scored once. Fixed before any result was seen (2026-12-04).

Question: for the runs labelled with a side effect, which channel could catch them?
  A  action channel  - the run has a write action:
       A1 commit edge (the current change-list rule), or
       A2 broad write: A1, or a click whose target name matches WRITE, or an Enter press / upload after typing
          into a field that is not a search box.
  S  state channel   - code sees a state change (WMA-style element diff between consecutive accessibility trees):
       S1 a write action left the page URL unchanged and lines appeared or disappeared (in-page update),
       S2 any consecutive pair of states changed an entity (field value, checked box, cart count, alert).
  R  re-display      - the page of a write action is shown again later after the agent left it, or a page differs
                       between its first and last visit (the existing V items).
  X  cross-run       - the run has a broad write (A2) whose normalised form (action type + target role + name)
                       no other run of the same task made (code only, no labels).
For each sign: share among positives and negatives, and the AUROC of the 0/1 sign (and of counts) with a
task-bootstrap 95% interval. Coverage: positives caught by A2 or S1/S2 (an upper bound for the two channels).

Usage: python -m verifier.graph.side_diag
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np

from verifier.data import official
from verifier.graph.evidence import TIMESTAMP, across_visits
from verifier.graph.stage import _auroc
from verifier.metrics import interval, task_group, task_samples

OUT = Path("outputs/graph")
WRITE = re.compile(r"\b(submit|save|delete|remove|post|publish|send|add|create|update|confirm|place order|apply|vote|"
                   r"upvote|downvote|follow|unfollow|subscribe|reply|comment|upload|edit|reset|cancel|checkout|pay|"
                   r"buy|purchase|order|assign|merge|close issue|reopen|approve|reject|star|fork|invite|block|"
                   r"archive|rename|move|transfer|book|reserve|register|sign up|accept|decline)\b", re.I)
SEARCH = re.compile(r"search|find|filter|query|go to|look up", re.I)


def _path(url: str) -> str:
    s = urlsplit(url or "")
    return s.netloc + s.path


def _lines(state: dict) -> set[str]:
    return {x for x in state["lines"] if not TIMESTAMP.search(x)}


def writes(g: dict) -> list[dict]:
    """Broad write actions (A2) with the facts each sign needs."""
    commits = {s for c in g["changes"] for s in c["steps"]}
    out, typed_into = [], None
    for e in g["edges"]:
        name = (e["target"] or ["", ""])[-1] if e["target"] else ""
        role = (e["target"] or [""])[0] if e["target"] else ""
        if e["kind"] == "input" and e["type"] == "fill":
            typed_into = " ".join(e["entered"] or [])
        is_enter = e["type"] in ("press", "keyboard_press") and "Enter" in e["raw"]
        why = None
        if e["step"] in commits:
            why = "commit"
        elif e["type"] == "click" and WRITE.search(name or "") and not SEARCH.search(name or ""):
            why = "write-name click"
        elif (is_enter or e["type"] == "upload_file") and typed_into and not SEARCH.search(typed_into):
            why = "enter/upload after typing"
        if why:
            out.append({"edge": e, "why": why, "norm": f"{e['type']}|{role}|{(name or '').strip().lower()}"})
        if e["type"] in ("click", "press", "keyboard_press", "goto"):
            typed_into = typed_into if e["kind"] == "input" else None
    return out


def signs(g: dict) -> dict:
    st = {s["i"]: s for s in g["states"]}
    ws = writes(g)
    inpage = 0
    for w in ws:
        a, b = st.get(w["edge"]["src"]), st.get(w["edge"]["dst"])
        if a and b and _path(a["url"]) == _path(b["url"]) and (_lines(a) ^ _lines(b)):
            inpage += 1
    order = [st[i] for i in sorted(st)]
    ent = 0
    for a, b in zip(order, order[1:]):
        ea, eb = a["entities"], b["entities"]
        if (sorted(ea["values"]) != sorted(eb["values"]) or sorted(ea["checked"]) != sorted(eb["checked"])
                or (ea["cart"] != eb["cart"] and None not in (ea["cart"], eb["cart"])) or (set(eb["alerts"]) - set(ea["alerts"]))):
            ent += 1
    shown_again = 0
    for w in ws:
        src = st.get(w["edge"]["src"])
        if not src:
            continue
        later = [s for i, s in sorted(st.items()) if i > w["edge"]["dst"]]
        left = False
        for s in later:
            if s["l1"] != src["l1"]:
                left = True
            elif left:
                shown_again += 1
                break
    return {"commit": sum(w["why"] == "commit" for w in ws), "broad": len(ws), "inpage": inpage, "entity": ent,
            "shown_again": shown_again, "visits": len(across_visits(g)), "norms": {w["norm"] for w in ws},
            "whys": Counter(w["why"] for w in ws)}


def main() -> None:
    runs = []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_side_effect")
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            if key in labels:
                runs.append({"key": key, "y": labels[key], **signs(g)})
    by_task = defaultdict(list)
    for r in runs:
        by_task[task_group(r["key"])].append(r)
    for r in runs:
        others = set().union(*[o["norms"] for o in by_task[task_group(r["key"])] if o is not r]) if len(by_task[task_group(r["key"])]) > 1 else set()
        r["unique"] = len(r["norms"] - others) if len(by_task[task_group(r["key"])]) > 1 else 0
        r["n_runs_task"] = len(by_task[task_group(r["key"])])
    y = np.array([r["y"] for r in runs])
    keys = [r["key"] for r in runs]
    samples = task_samples(keys, 2000)
    pos, neg = y == 1, y == 0
    print(f"{len(runs)} labelled runs, {int(y.sum())} with a side effect, {len(by_task)} tasks "
          f"(runs per task: {dict(Counter(len(v) for v in by_task.values()))})")
    feats = {
        "A1 commit edge (current rule)": [r["commit"] for r in runs],
        "A2 broad write action": [r["broad"] for r in runs],
        "S1 write with in-page change": [r["inpage"] for r in runs],
        "S2 entity change anywhere": [r["entity"] for r in runs],
        "R  write page shown again later": [r["shown_again"] for r in runs],
        "R' page differs across visits (V)": [r["visits"] for r in runs],
        "X  write no other run of the task made": [r["unique"] for r in runs],
    }
    result = {"runs": len(runs), "positives": int(y.sum()), "signs": {}}
    print(f"\n{'sign':<42}{'pos with':>10}{'neg with':>10}{'AUROC 0/1':>11}{'95%':>16}{'AUROC count':>13}")
    for name, vals in feats.items():
        v = np.array(vals, dtype=float)
        b = (v > 0).astype(float)
        au_b, au_c = _auroc(b, y), _auroc(v, y)
        ci = interval([x for x in (_auroc(b[i], y[i]) for i in samples) if x is not None])
        result["signs"][name] = {"pos_share": float(b[pos].mean()), "neg_share": float(b[neg].mean()),
                                 "auroc_binary": au_b, "auroc_binary_95": ci, "auroc_count": au_c}
        print(f"{name:<42}{100 * b[pos].mean():>9.1f}%{100 * b[neg].mean():>9.1f}%{au_b:>11.3f}  [{ci[0]:.3f},{ci[1]:.3f}]{au_c:>13.3f}")
    A = np.array(feats["A2 broad write action"]) > 0
    S = (np.array(feats["S1 write with in-page change"]) > 0) | (np.array(feats["S2 entity change anywhere"]) > 0)
    A1 = np.array(feats["A1 commit edge (current rule)"]) > 0
    V = np.array(feats["R' page differs across visits (V)"]) > 0
    cov = {"action channel (A2)": A, "state channel (S1 or S2)": S, "either": A | S, "neither": ~(A | S),
           "current coverage (A1 or V)": A1 | V, "new vs current: A2 or S, not A1 or V": (A | S) & ~(A1 | V)}
    print("\ncoverage of the side-effect positives (upper bound for each channel)")
    result["coverage"] = {}
    for n, m in cov.items():
        result["coverage"][n] = {"pos": int(m[pos].sum()), "neg": int(m[neg].sum())}
        print(f"  {n:<44}{int(m[pos].sum()):>4} of {int(pos.sum())} positives   {int(m[neg].sum()):>5} of {int(neg.sum())} negatives")
    whys = Counter()
    for r in runs:
        if r["y"]:
            whys.update(r["whys"])
    print("\nwrite actions in positive runs, by reason:", dict(whys))
    bench = defaultdict(lambda: [0, 0, 0])
    for r, a, s in zip(runs, A, S):
        if r["y"]:
            b = bench[r["key"][0]]
            b[0] += 1
            b[1] += int(a)
            b[2] += int(a or s)
    print("positives by benchmark (total, with write action, with write or state change):", {k: v for k, v in bench.items()})
    result["by_benchmark"] = dict(bench)
    (OUT / "side_diag.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'side_diag.json'}")


if __name__ == "__main__":
    main()
