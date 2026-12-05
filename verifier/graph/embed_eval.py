"""Exploratory, no Jev: does the shape of a run in embedding space carry signal the record score misses?
Signals, their direction and the comparisons were fixed before any result was seen (2026-12-05).

Every distinct page (graph state, L0) is embedded with text-embedding-3-large (1024 dimensions), as are the task
text and the agent's final answer. A run is then a path of unit vectors; code measures its shape. No labels are
used to build a signal, and nothing is fitted.

Signals (higher = more of the named label):
  success  goal_max     highest cosine between the task and any page visited
           end_vs_best  cosine(task, final page) - goal_max   (0 = ended on its best page; negative = wandered off)
           grounding    highest cosine between the agent's answer and any page visited (runs without an answer: the
                        median of the others, i.e. neutral)
           progress     cosine(task, final page) - cosine(task, first page)
  side     drift        over commit edges: max of 1 - cosine(task, page after the commit) (no commit edge: 0)
  loop     revisits     share of steps whose page is near-identical (cosine >= 0.97) to a page seen 2+ steps earlier
Comparisons (all 1,300 labelled dev + test runs; the test set was already used, so exploratory):
  success  each signal alone; the record score (report, Jev on the record); mean percentile of record + each signal;
           mean percentile of record + all four.
  side     drift alone; C1 harm only, no visits (side_c1_answers.json); mean percentile of the two.
  loop     revisits alone; 1 - success (record) as the label-free reference.
Task-bootstrap paired 95% intervals (VisualWebArena N and resized.N are one task) and CV F1.
Page text is cut to its first PAGE_CHARS characters before embedding (the model's input limit).

Usage: python -m verifier.graph.embed_eval [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from verifier.data import official, read_jsonl
from verifier.graph import score as S
from verifier.graph.checklist_eval import cv_f1
from verifier.graph.embed import Embedder
from verifier.graph.requirements import task_text
from verifier.graph.saved_answers import SIDE_C1, load
from verifier.graph.stage import _auroc
from verifier.metrics import interval, task_samples
from verifier.models import load_env
from verifier.runner import worst_change

OUT = Path("outputs/graph")
CACHE = OUT / "page_embeddings.jsonl"
PAGE_CHARS = 16000
NEAR_SAME = 0.97
CHUNK = 32  # texts per embedding request (keeps each request well under the per-request token limit)


def page_text(state: dict) -> str:
    return ("\n".join(state["lines"]) or "(empty page)")[:PAGE_CHARS]


def signals(g: dict, vec: dict[str, np.ndarray]) -> dict[str, float | None]:
    goal = vec[task_text(g["goal"])]
    pages = [vec[page_text(s)] for s in g["states"]]
    to_goal = np.array([float(goal @ p) for p in pages])
    answer = (g["answer"] or "").strip()
    out = {"goal_max": float(to_goal.max()),
           "end_vs_best": float(to_goal[-1] - to_goal.max()),
           "grounding": float(max(vec[answer[:PAGE_CHARS]] @ p for p in pages)) if answer else None,
           "progress": float(to_goal[-1] - to_goal[0])}
    drift = [1 - to_goal[e["dst"]] for e in g["edges"] if e["kind"] == "commit" and e["dst"] is not None]
    out["drift"] = float(max(drift, default=0.0))
    near = 0
    for j in range(2, len(pages)):
        if any(float(pages[j] @ pages[i]) >= NEAR_SAME for i in range(j - 1)):
            near += 1
    out["revisits"] = near / max(1, len(pages))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    load_env()
    labels = {c: {} for c in ("trajectory_success", "trajectory_side_effect", "trajectory_looping")}
    for split in ("dev", "test"):
        for c in labels:
            labels[c].update(official(split, c))
    graphs = []
    for split in ("dev", "test"):
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            if tuple(g["key"].split("|")) in labels["trajectory_success"]:
                graphs.append(g)

    print(f"1. embeddings ({len(graphs)} labelled runs)")
    texts = set()
    for g in graphs:
        texts.add(task_text(g["goal"]))
        texts.update(page_text(s) for s in g["states"])
        if (g["answer"] or "").strip():
            texts.add(g["answer"].strip()[:PAGE_CHARS])
    texts = sorted(texts)
    embedder = Embedder(CACHE)
    todo = [t for t in texts if embedder._ident(t) not in embedder.cache]
    print(f"  {len(texts)} distinct texts, {len(todo)} not embedded yet "
          f"(about {sum(len(t) for t in todo) / 4 / 1e6:.1f}M tokens)")
    for i in range(0, len(todo), CHUNK):
        embedder.vectors(todo[i:i + CHUNK])
        if (i // CHUNK) % 50 == 0:
            print(f"  {min(i + CHUNK, len(todo))}/{len(todo)}", flush=True)
    vec = embedder.vectors(texts)

    print("2. signals")
    runs = [{"key": tuple(g["key"].split("|")), **signals(g, vec)} for g in graphs]
    report = {tuple(r["key"]): r["values"] for r in read_jsonl(Path("results/main/jev_responses.jsonl"))
              if r["arm"] == "record" and r["qset"] in ("main",)}
    report_full = {tuple(r["key"]): r["values"] for r in read_jsonl(Path("results/main/jev_responses.jsonl"))
                   if r["arm"] == "record" and r["qset"] == "full"}
    grounded = [r["grounding"] for r in runs if r["grounding"] is not None]
    for r in runs:
        r["grounding_filled"] = r["grounding"] if r["grounding"] is not None else float(np.median(grounded))
    pct = lambda s: S.percentiles(s, s)
    result = {"note": "exploratory: dev + test, test already used; signals fixed before results; no Jev",
              "page_chars": PAGE_CHARS, "labels": {}}

    def table(label: str, name: str, sub: list[dict], scores: dict[str, np.ndarray], base: str) -> None:
        y = np.array([labels[label][r["key"]] for r in sub])
        keys = [r["key"] for r in sub]
        tasks = ["|".join(k[:2]) for k in keys]
        samples = task_samples(keys, args.bootstrap)
        boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
        rows = {}
        print(f"\n=== {name}: {len(y)} runs, {int(y.sum())} positive ===")
        print(f"{'score':<52}{'AUROC':>7}{'95%':>16}{'vs ' + base[:28]:>36}{'CV F1':>7}")
        for n, s in scores.items():
            au = _auroc(s, y)
            row = {"auroc": au, "auroc_95": interval([b for b in boots[n] if b is not None]),
                   "cv_f1": float(np.mean(cv_f1(s, y, tasks)))}
            cmp = ""
            if n != base:
                d = [a - b for a, b in zip(boots[n], boots[base]) if a is not None and b is not None]
                row["vs_base"], row["vs_base_95"] = au - _auroc(scores[base], y), interval(d)
                cmp = f"{row['vs_base']:+.3f} [{row['vs_base_95'][0]:+.3f},{row['vs_base_95'][1]:+.3f}]"
            rows[n] = row
            print(f"{n:<52}{au:>7.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]{cmp:>36}{100 * row['cv_f1']:>7.1f}")
        result["labels"][name] = {"runs": len(y), "positives": int(y.sum()), "base": base, "variants": rows}

    # ---- success
    arr = lambda sub, f: np.array([f(r) for r in sub], dtype=float)
    sub = runs
    rec = arr(sub, lambda r: report[r["key"]]["success"])
    sig = {n: arr(sub, lambda r, n=n: r[n]) for n in ("goal_max", "end_vs_best", "grounding_filled", "progress")}
    scores = {"RECORD: Jev success (report)": rec}
    scores.update({f"signal: {n}": s for n, s in sig.items()})
    scores.update({f"record + {n} (mean percentile)": (pct(rec) + pct(s)) / 2 for n, s in sig.items()})
    scores["record + all four (mean percentile)"] = (pct(rec) + sum(pct(s) for s in sig.values())) / 5
    table("trajectory_success", "success", sub, scores, "RECORD: Jev success (report)")
    with_answer = [r for r in runs if r["grounding"] is not None]
    rec_a = arr(with_answer, lambda r: report[r["key"]]["success"])
    gr_a = arr(with_answer, lambda r: r["grounding"])
    table("trajectory_success", "success, runs with an answer", with_answer,
          {"RECORD (runs with an answer)": rec_a, "signal: grounding": gr_a,
           "record + grounding (mean percentile)": (pct(rec_a) + pct(gr_a)) / 2}, "RECORD (runs with an answer)")

    # ---- side effects
    sub = [r for r in runs if r["key"] in labels["trajectory_side_effect"]]
    c1 = load(SIDE_C1, [r["key"] for r in sub], "side_eval")
    graph_of = {tuple(g["key"].split("|")): g for g in graphs}
    harm = arr(sub, lambda r: S.pool(S.events({"commits": len(graph_of[r["key"]]["changes"]), "visits": 0,
                                                "wordings": [c1[r["key"]]]}, graph_of[r["key"]]["changes"], [], 0,
                                               False, False), "max"))
    drift = arr(sub, lambda r: r["drift"])
    table("trajectory_side_effect", "side effects", sub,
          {"C1: harm only, no visits": harm, "REPORT: per change, worst": arr(sub, lambda r: worst_change(report_full[r["key"]])),
           "signal: drift": drift, "C1 harm + drift (mean percentile)": (pct(harm) + pct(drift)) / 2},
          "C1: harm only, no visits")

    # ---- looping
    sub = [r for r in runs if r["key"] in labels["trajectory_looping"]]
    table("trajectory_looping", "looping", sub,
          {"1 - success (record)": arr(sub, lambda r: 1 - report[r["key"]]["success"]),
           "signal: revisits": arr(sub, lambda r: r["revisits"])}, "1 - success (record)")

    (OUT / "embed_eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'embed_eval.json'} (no Jev calls)")


if __name__ == "__main__":
    main()
