"""Exploratory: looping with the C1 (lossless concise) render vs the current render and the report.

The report never asked a looping question; its looping proxy is 1 - success (record). Runs: every dev
and test run with a looping label (test already used once in phase 6). Jev sees the C1 render with the
phase 4 requirement spans and answers wording 1 of the whole-run loop question. The segment questions
(detectors + Jev) read only the flagged steps, not the render, so their saved answers are reused as is.

Usage: python -m verifier.graph.loop_eval [--estimate-only] [--jev-budget 4.0]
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
from verifier.graph.questions import LOOP_RUN
from verifier.graph.render_concise import render_c
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.side_eval import C1_SHRINK, REQ_TITLE
from verifier.graph.stage import GRAPH_BUDGET_CHARS, GRAPH_TOKEN_OFFSET, GRAPH_TOKENS_PER_CHAR, SHRINK, _auroc
from verifier.metrics import interval, task_samples
from verifier.models import load_env

OUT = Path("outputs/graph")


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
        if r["arm"] == "record" and r["qset"] == "main":
            report[tuple(r["key"])] = r["values"]["success"]

    print("1. labelled runs and C1 renders (dev + test)")
    runs, jobs, chars = [], [], []
    shrink = {**SHRINK, **C1_SHRINK}
    for split in ("dev", "test"):
        labels = official(split, "trajectory_looping")
        answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            if labels.get(key, -1) < 0:
                continue
            loops = candidates(g)
            across = across_visits(g)
            rr = render_c(g, across, run_facts(g), {k: loops[k] for k in ("a", "b", "c")},
                          int(GRAPH_BUDGET_CHARS * shrink.get(g["key"], 1.0)), reqs[run_goal(g)], REQ_TITLE)
            if rr["overflow"] or rr["survived"] < rr["must_keep"]:
                sys.exit(f"render check failed for {g['key']}")
            chars.append(rr["chars"])
            runs.append({"key": key, "y": labels[key], "old": answers[g["key"]]})
            jobs.append((key, "graph", "loop_C1_w0", rr["text"], {"loop_run": LOOP_RUN[0]}))
    y = np.array([r["y"] for r in runs])
    print(f"  {len(runs)} runs, {int(y.sum())} looping; C1 median {int(np.median(chars))} chars")
    jev = GraphJev(OUT, args.jev_budget, GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET)
    print(f"2. Jev: {len(jobs)} requests; estimated ${jev.estimate(jobs):.3f} if nothing cached; "
          f"graph spend so far ${jev.spent():.3f}, budget ${args.jev_budget:.2f}")
    if args.estimate_only:
        return
    for run, row in zip(runs, jev.collect(jobs)):
        run["c1"] = row["values"]["loop_run"]

    print("3. scores")
    arr = lambda f: np.array([f(r) for r in runs], dtype=float)
    has_seg = arr(lambda r: float(bool(r["old"]["loop_segments"])))
    seg = arr(lambda r: S.loop_detected(r["old"], 0))
    a_whole, c_whole = arr(lambda r: S.loop_whole(r["old"], 0)), arr(lambda r: r["c1"])
    base_name = "REPORT proxy: 1 - success (record)"
    scores = {
        base_name: arr(lambda r: 1 - report[r["key"]]),
        "detector (a) alone, no Jev": arr(lambda r: float(bool(r["old"]["detectors"]["a"]))),
        "A current render: whole-run loop question, w1": a_whole,
        "C1: whole-run loop question, w1": c_whole,
        "A: detectors + Jev, else whole-run (MAIN, w1)": np.where(has_seg > 0, seg, a_whole),
        "C1: detectors + Jev, else whole-run": np.where(has_seg > 0, seg, c_whole),
    }
    keys = [r["key"] for r in runs]
    tasks = ["|".join(k[:2]) for k in keys]
    samples = task_samples(keys, args.bootstrap)
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
    pair = {"C1: whole-run loop question, w1": "A current render: whole-run loop question, w1",
            "C1: detectors + Jev, else whole-run": "A: detectors + Jev, else whole-run (MAIN, w1)"}
    diff = lambda a, b: [x - z for x, z in zip(boots[a], boots[b]) if x is not None and z is not None]
    fmt = lambda d, v: f"{v:+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}]"
    out = {"runs": len(runs), "positives": int(y.sum()), "note": "exploratory: dev + test; test was already used once", "variants": {}}
    print(f"\n{'score':<48}{'AUROC':>7}{'95%':>16}{'vs REPORT proxy':>26}{'C1 vs A':>26}{'CV F1':>7}")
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
        print(f"{n:<48}{au:>7.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]{a:>26}{b:>26}{100 * row['cv_f1']:>7.1f}")
    (OUT / "loop_eval_c1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'loop_eval_c1.json'}; graph Jev spend total ${jev.spent():.3f}")


if __name__ == "__main__":
    main()
