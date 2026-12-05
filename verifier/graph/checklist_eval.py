"""Exploratory check of v7 checklists as Jev success questions (not part of the frozen phase 1-6 design).

Runs: every labelled dev and test run of the 90 checklist-trial tasks. Test was already used once in
phase 6, so these numbers are exploratory, not a held-out result. Jev sees the same graph render as
phase 4, with the checklist in place of the requirement spans, and answers one wording (wording 1)
of the whole-run question plus one fixed-template question per checklist item.

Usage: python -m verifier.graph.checklist_eval [--jev-budget 3.0]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from verifier.data import official, read_jsonl
from verifier.graph import score as S
from verifier.graph.evidence import across_visits, run_facts
from verifier.graph.jev import GraphJev
from verifier.graph.loops import candidates
from verifier.graph.questions import NOTE, SUCCESS, chunks
from verifier.graph.render import render
from verifier.graph.requirements import as_question_v5, checklists_v7, run_goal
from verifier.graph.stage import (GRAPH_BUDGET_CHARS, GRAPH_TOKEN_OFFSET, GRAPH_TOKENS_PER_CHAR,
                                  QUESTIONS_PER_REQUEST, SHRINK, _auroc)
from verifier.metrics import best_threshold, interval, prf, task_group, task_samples
from verifier.models import load_env

OUT = Path("outputs/graph")
TITLE = "CHECKLIST (what a correct run must do)"


def write_audit(rows: list[dict], groups: dict[str, str], path: Path) -> None:
    """Hand-check sheet. Never overwritten: the user's verdicts in an existing sheet must survive a re-run."""
    if path.exists():
        print(f"  audit sheet already exists, left as is: {path}")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["task_n", "group", "task", "task_text", "analysis", "item", "checklist_item", "question_sent_to_jev",
                    "from_task_words", "flags", "verdict", "notes"])
        for t, r in enumerate(rows, 1):
            name = r["task"].split("|")[1]
            for k, i in enumerate(r["checklist"], 1):
                flags = []
                if i["item"] in r["phantom"]:
                    flags.append("words not in task: " + ", ".join(r["phantom"][i["item"]]))
                flags += [f.rsplit(" (", 1)[1].rstrip(")") for f in r["length_flags"] if f.startswith(i["item"] + " (")]
                w.writerow([t, groups[r["task"]], name, r["task_text"] if k == 1 else "", r["analysis"] if k == 1 else "",
                            k, i["item"], as_question_v5(i["item"]), " | ".join(i["from"]), "; ".join(flags), "", ""])
            w.writerow([t, groups[r["task"]], name, "", "", "MISSING",
                        "(write any requirement the checklist left out; blank if none)", "", "", "", "", ""])
    print(f"  wrote {path}")


def cv_f1(scores: np.ndarray, y: np.ndarray, tasks: list[str], seeds: int = 50, folds: int = 5) -> list[float]:
    """Task-grouped CV: the cut-off is chosen on the other folds, never on the runs it is applied to."""
    tasks = [task_group(t) for t in tasks]
    names = sorted(set(tasks))
    out = []
    for seed in range(seeds):
        order = np.random.default_rng(seed).permutation(len(names))
        fold_of = {names[j]: i % folds for i, j in enumerate(order)}
        f = np.array([fold_of[t] for t in tasks])
        pred = np.zeros(len(y), dtype=bool)
        for k in range(folds):
            pred[f == k] = scores[f == k] >= best_threshold(scores[f != k], y[f != k])
        out.append(prf(pred, y)["f1"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-budget", type=float, default=3.0)
    ap.add_argument("--chat-model", default="gpt-6-luna")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    load_env()

    trial = read_jsonl(OUT / "checklist_trial_v6.jsonl")
    groups = {r["task"]: r["group"] for r in trial}
    texts = {r["task"]: r["task_text"] for r in trial}
    print(f"1. v7 checklists for {len(texts)} tasks (frozen in checklists_v7.jsonl)")
    cl = checklists_v7([(t, x) for t, x in texts.items()], OUT / "checklists_v7.jsonl", args.chat_model)
    rows = [cl[(t, x)] for t, x in texts.items()]
    print(f"  passed checks {sum(r['ok'] for r in rows)}/{len(rows)}; retried {sum(r['attempts'] > 1 for r in rows)}; "
          f"items {sum(len(r['checklist']) for r in rows)}; still with words not in task: "
          f"{sum(len(r['phantom']) for r in rows)} items; length-flagged: {sum(len(r['length_flags']) for r in rows)} items")
    write_audit(rows, groups, OUT / "labels" / "checklist_v7_audit.csv")

    print("2. runs of these tasks with a success label (dev + test)")
    runs = []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_success")
        answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            task = "|".join(key[:2])
            if task in texts and key in labels:
                runs.append({"key": key, "task": task, "goal": run_goal(g), "split": split, "y": labels[key], "graph": g,
                             "old": answers[g["key"]]})
    # each run is judged against the checklist of its own goal (89 WorkArena task ids change the goal per run)
    cl = checklists_v7([r["goal"] for r in runs], OUT / "checklists_v7.jsonl", args.chat_model)
    runs = [r for r in runs if cl[r["goal"]]["checklist"]]
    print(f"  {len(runs)} runs ({sum(r['split'] == 'dev' for r in runs)} dev, {sum(r['split'] == 'test' for r in runs)} test), "
          f"{sum(r['y'] for r in runs)} successes, {len({r['task'] for r in runs})} tasks")

    print("3. Jev: whole-run question (wording 1) + one question per checklist item, on the graph text")
    jobs, parts = [], []
    for r in runs:
        g = r["graph"]
        items = [i["item"] for i in cl[r["goal"]]["checklist"]]
        loops = candidates(g)
        rr = render(g, across_visits(g), run_facts(g), {k: loops[k] for k in ("a", "b", "c")},
                    int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0)), items, TITLE)
        if rr["overflow"] or rr["survived"] < rr["must_keep"]:
            sys.exit(f"render check failed for {g['key']}")
        qs = {"success": SUCCESS[0]} | {f"chk_{k}": as_question_v5(it) + NOTE for k, it in enumerate(items, 1)}
        for p, part in enumerate(chunks(qs, QUESTIONS_PER_REQUEST)):
            jobs.append((r["key"], "graph", f"checklist_v7_p{p}", rr["text"], part))
            parts.append(r)
        r["graph"] = None
    jev = GraphJev(OUT, args.jev_budget, GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET)
    print(f"  {len(jobs)} requests; estimated ${jev.estimate(jobs):.3f} if nothing cached; graph spend so far ${jev.spent():.3f}")
    got = {}
    for r, row in zip(parts, jev.collect(jobs)):
        got.setdefault(r["key"], {}).update(row["values"])

    print("4. scores")
    report = {}
    for line in read_jsonl(Path("results/main/jev_responses.jsonl")):
        if line["arm"] == "record" and line["qset"] == "main":
            report[tuple(line["key"])] = line["values"]["success"]
    y = np.array([r["y"] for r in runs])
    tasks = [r["task"] for r in runs]
    chk = lambda r: [got[r["key"]][f"chk_{k}"] for k in range(1, len(cl[r["goal"]]["checklist"]) + 1)]
    old_req = lambda r, how, w=None: S.success_req(r["old"], how, w)
    scores = {
        "BASELINE record, whole-run (report)": [report[r["key"]] for r in runs],
        "old: graph whole-run, wording 1": [S.success_whole(r["old"], 0) for r in runs],
        "old: graph whole-run, 3 wordings": [S.success_whole(r["old"]) for r in runs],
        "old: span requirements, mean, wording 1": [old_req(r, "mean", 0) for r in runs],
        "old: span requirements, mean, 3 wordings (frozen)": [old_req(r, "mean") for r in runs],
        "new: whole-run, wording 1 (checklist render)": [got[r["key"]]["success"] for r in runs],
        "new: checklist mean": [np.mean(chk(r)) for r in runs],
        "new: checklist min": [np.min(chk(r)) for r in runs],
        "new: mean(whole-run, checklist mean)": [(got[r["key"]]["success"] + np.mean(chk(r))) / 2 for r in runs],
    }
    scores = {k: np.array(v, dtype=float) for k, v in scores.items()}
    keys = [r["key"] for r in runs]
    samples = task_samples(keys, args.bootstrap)
    base_name = "BASELINE record, whole-run (report)"
    ref_name = "old: graph whole-run, wording 1"
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
    out = {"runs": len(runs), "successes": int(y.sum()), "tasks": len(set(tasks)),
           "note": "exploratory: dev + test runs of 90 tasks; test was already used once in phase 6", "variants": {}}
    print(f"\n{'variant':<52}{'AUROC':>7}{'95%':>16}{'vs record [95%]':>23}{'vs old whole w1 [95%]':>25}{'CV F1':>8}")
    for n, s in scores.items():
        au = _auroc(s, y)
        row = {"auroc": au, "auroc_95": interval([b for b in boots[n] if b is not None]),
               "cv_f1_mean": float(np.mean(cv_f1(s, y, tasks)))}
        for other, label in ((base_name, "vs_record"), (ref_name, "vs_old_whole_w1")):
            if n != other:
                d = [a - b for a, b in zip(boots[n], boots[other]) if a is not None and b is not None]
                row[label] = au - _auroc(scores[other], y)
                row[label + "_95"] = interval(d)
                row[label + "_share_higher"] = float(np.mean([x > 0 for x in d]))
        out["variants"][n] = row
        fmt = lambda k: (f"{row[k]:+.3f} [{row[k + '_95'][0]:+.3f},{row[k + '_95'][1]:+.3f}]" if k in row else "")
        print(f"{n:<52}{au:>7.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]{fmt('vs_record'):>23}"
              f"{fmt('vs_old_whole_w1'):>25}{100 * row['cv_f1_mean']:>8.1f}")
    (OUT / "checklist_eval_v7.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'checklist_eval_v7.json'}; graph Jev spend total ${jev.spent():.3f}")


if __name__ == "__main__":
    main()
