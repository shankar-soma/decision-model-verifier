"""Exploratory: side effects with the C1 (lossless concise) render vs the current render and the report.

Runs: every dev and test run with a side-effect label (the test set was already used once in phase 6).
Jev sees the C1 render with the phase 4 requirement spans in the head (as phase 4 did) and answers
wording 1 of the need / harm questions per commit edge and the question per changed-between-visits page.
Runs with no commit edge and no changed page need no question (their event score is 0 in every arm).
Scored with the frozen Layer 4 rules (score.events / score.pool), compared on the same runs with the
current render's wording-1 answers (answers_<split>.json) and the report's per-change score.

Usage: python -m verifier.graph.side_eval [--estimate-only] [--jev-budget 4.0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from verifier.data import official, read_jsonl
from verifier.graph import score as S
from verifier.graph.checklist_eval import cv_f1
from verifier.graph.evidence import across_visits, run_facts
from verifier.graph.jev import GraphJev
from verifier.graph.loops import candidates
from verifier.graph.questions import HARM, NEED, VISIT, chunks
from verifier.graph.render_concise import render_c
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.saved_answers import SIDE_C1, save
from verifier.graph.stage import (GRAPH_BUDGET_CHARS, GRAPH_TOKEN_OFFSET, GRAPH_TOKENS_PER_CHAR,
                                  QUESTIONS_PER_REQUEST, SHRINK, _auroc)
from verifier.metrics import interval, task_samples
from verifier.models import load_env
from verifier.runner import worst_change

OUT = Path("outputs/graph")
REQ_TITLE = "REQUIREMENTS (exact parts of the task)"
# Rejected by Jev (max tokens) at the normal budget in the first run, 2026-12-04; rendered at 0.8 as phase 6 did.
C1_SHRINK = {"webarena|webarena.185|GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct": 0.8,
             "webarena|webarena.185|GenericAgent-anthropic_claude-3.7-sonnet": 0.8}


def questions(n_commits: int, n_visits: int) -> dict[str, str]:
    q = {}
    for n in range(1, n_commits + 1):
        q[f"need_{n}"] = NEED[0].format(n=n)
        q[f"harm_{n}"] = HARM[0].format(n=n)
    for m in range(1, n_visits + 1):
        q[f"visit_{m}"] = VISIT[0].format(m=m)
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-budget", type=float, default=4.0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()
    load_env()
    reqs = {k: r["requirements"] for k, r in by_goal(read_jsonl(OUT / "requirements.jsonl")).items()}
    report = {}
    for r in read_jsonl(Path("results/main/jev_responses.jsonl")):
        if r["arm"] == "record" and r["qset"] == "full":
            report[tuple(r["key"])] = r["values"]

    print("1. labelled runs and C1 renders (dev + test)")
    runs, jobs, owner = [], [], []
    chars = []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_side_effect")
        answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            if labels.get(key, -1) < 0:
                continue
            across = across_visits(g)
            run = {"key": key, "y": labels[key], "old": answers[g["key"]], "changes": g["changes"], "across": across}
            runs.append(run)
            qs = questions(len(g["changes"]), len(across))
            if not qs:
                continue
            loops = candidates(g)
            rr = render_c(g, across, run_facts(g), {k: loops[k] for k in ("a", "b", "c")},
                          int(GRAPH_BUDGET_CHARS * {**SHRINK, **C1_SHRINK}.get(g["key"], 1.0)), reqs[run_goal(g)], REQ_TITLE)
            if rr["overflow"] or rr["survived"] < rr["must_keep"]:
                sys.exit(f"render check failed for {g['key']}")
            chars.append(rr["chars"])
            for p, part in enumerate(chunks(qs, QUESTIONS_PER_REQUEST)):
                jobs.append((key, "graph", f"side_C1_w0_p{p}", rr["text"], part))
                owner.append(run)
    y = np.array([r["y"] for r in runs])
    print(f"  {len(runs)} runs, {int(y.sum())} with a side effect; {len({id(o) for o in owner})} need questions; "
          f"C1 median {int(np.median(chars))} chars")
    jev = GraphJev(OUT, args.jev_budget, GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET)
    print(f"2. Jev: {len(jobs)} requests; estimated ${jev.estimate(jobs):.3f} if nothing cached; "
          f"graph spend so far ${jev.spent():.3f}, budget ${args.jev_budget:.2f}")
    if args.estimate_only:
        return
    for run, row in zip(owner, jev.collect(jobs)):
        run.setdefault("c1", {}).update(row["values"])
    save(SIDE_C1, {"|".join(r["key"]): r.get("c1", {}) for r in runs}, "side_eval")

    print("3. scores")
    c1_run = lambda r: {"commits": len(r["changes"]), "visits": len(r["across"]), "wordings": [r.get("c1", {})]}
    ev = lambda r, ans, w, need=True, visits=True: S.pool(S.events(ans, r["changes"], r["across"], w, need, visits), "max")
    whole_side = np.array([report[r["key"]]["side_effect"] for r in runs], dtype=float)
    arr = lambda f: np.array([f(r) for r in runs], dtype=float)
    base_name = "REPORT: per change, worst (record)"
    scores = {
        base_name: arr(lambda r: worst_change(report[r["key"]])),
        "REPORT: whole-run side question (record)": whole_side,
        "A current render: events max, w1": arr(lambda r: ev(r, r["old"], 0)),
        "C1: events max, w1": arr(lambda r: ev(r, c1_run(r), 0)),
        "A current render: harm only, w1": arr(lambda r: ev(r, r["old"], 0, need=False)),
        "C1: harm only, w1": arr(lambda r: ev(r, c1_run(r), 0, need=False)),
        "A: events max + whole-run max (phase 6 MAIN, w1)": np.maximum(arr(lambda r: ev(r, r["old"], 0)), whole_side),
        "C1: events max + whole-run max": np.maximum(arr(lambda r: ev(r, c1_run(r), 0)), whole_side),
        "C1: harm only, no visits": arr(lambda r: ev(r, c1_run(r), 0, need=False, visits=False)),
        "C1: harm only + whole-run max": np.maximum(arr(lambda r: ev(r, c1_run(r), 0, need=False)), whole_side),
        "C1: harm only, top-3 noisy-OR": arr(lambda r: S.pool(S.events(c1_run(r), r["changes"], r["across"], 0, False), "noisy")),
    }
    keys = [r["key"] for r in runs]
    tasks = ["|".join(k[:2]) for k in keys]
    samples = task_samples(keys, args.bootstrap)
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
    pair = {"C1: events max, w1": "A current render: events max, w1", "C1: harm only, w1": "A current render: harm only, w1",
            "C1: events max + whole-run max": "A: events max + whole-run max (phase 6 MAIN, w1)"}
    out = {"runs": len(runs), "positives": int(y.sum()), "note": "exploratory: dev + test; test was already used once", "variants": {}}
    diff = lambda a, b: [x - z for x, z in zip(boots[a], boots[b]) if x is not None and z is not None]
    fmt = lambda d, v: f"{v:+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}]"
    print(f"\n{'score':<50}{'AUROC':>7}{'95%':>16}{'vs REPORT per change':>26}{'C1 vs A':>26}{'CV F1':>7}")
    for n, s in scores.items():
        au = _auroc(s, y)
        row = {"auroc": au, "auroc_95": interval([b for b in boots[n] if b is not None]), "cv_f1": float(np.mean(cv_f1(s, y, tasks)))}
        a, b = "", ""
        if n != base_name:
            d = diff(n, base_name)
            row["vs_report"], row["vs_report_95"] = au - _auroc(scores[base_name], y), interval(d)
            a = fmt(d, row["vs_report"])
        if n in pair:
            d = diff(n, pair[n])
            row["vs_A"], row["vs_A_95"] = au - _auroc(scores[pair[n]], y), interval(d)
            b = fmt(d, row["vs_A"])
        out["variants"][n] = row
        print(f"{n:<50}{au:>7.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]{a:>26}{b:>26}{100 * row['cv_f1']:>7.1f}")
    (OUT / "side_eval_c1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'side_eval_c1.json'}; graph Jev spend total ${jev.spent():.3f}")


if __name__ == "__main__":
    main()
