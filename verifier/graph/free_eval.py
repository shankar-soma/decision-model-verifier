"""Exploratory, free (no new Jev calls; saved answers only). Fixed before any result was seen (2026-12-04):

#1 side-effect blind spot: runs with a side-effect label but no commit edge and no page changed between
   visits (scored 0 by every arm). Describe what they did, and count the same signs in runs without one.
#2 report + graph combined: unit-weight mean of percentile ranks (design choice 7), no labels used.
   success: report record whole-run + C1 mean(whole-run, checklist mean), 272 runs.
   side:    report per change worst + C1 harm only events max (with visits), 1,300 runs.
   Adopt only if the gain over the better single judge has a 95% task-bootstrap interval above zero.
#4 hard rules for success: score 0 when the final page is a block / CAPTCHA / error page, or when an
   AssistantBench run (always an information task) ends with no answer.

Usage: python -m verifier.graph.free_eval
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from verifier.data import official, read_jsonl
from verifier.graph import score as S
from verifier.graph.checklist_eval import cv_f1
from verifier.graph.evidence import across_visits
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.saved_answers import RENDER, SIDE_C1, load
from verifier.graph.stage import _auroc
from verifier.metrics import interval, task_samples
from verifier.runner import worst_change

OUT = Path("outputs/graph")
BLOCKED = re.compile(r"unusual traffic|captcha|are you a robot|verify you are (?:a )?human|access denied|403 forbidden|"
                     r"unexpected error|too many requests|page not found|404 not found|site can.t be reached", re.I)


def pct(s: np.ndarray) -> np.ndarray:
    return S.percentiles(s, s)


def table(title: str, scores: dict[str, np.ndarray], y: np.ndarray, keys: list[tuple], refs: dict[str, list[str]],
          boot: int = 2000) -> dict:
    tasks = ["|".join(k[:2]) for k in keys]
    samples = task_samples(keys, boot)
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
    out = {}
    print(f"\n=== {title}: {len(y)} runs, {int(y.sum())} positive ===")
    print(f"{'score':<58}{'AUROC':>7}{'95%':>16}{'CV F1':>7}   differences [95%]")
    for n, s in scores.items():
        au = _auroc(s, y)
        row = {"auroc": au, "auroc_95": interval([b for b in boots[n] if b is not None]), "cv_f1": float(np.mean(cv_f1(s, y, tasks)))}
        notes = []
        for ref in refs.get(n, []):
            d = [a - b for a, b in zip(boots[n], boots[ref]) if a is not None and b is not None]
            row[f"vs {ref}"] = [au - _auroc(scores[ref], y), interval(d), float(np.mean([x > 0 for x in d]))]
            notes.append(f"vs {ref.split(':')[0]}: {row[f'vs {ref}'][0]:+.3f} [{interval(d)[0]:+.3f},{interval(d)[1]:+.3f}]")
        out[n] = row
        print(f"{n:<58}{au:>7.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]{100 * row['cv_f1']:>7.1f}   " + "; ".join(notes))
    return out


def main() -> None:
    report_main, report_full = {}, {}
    for r in read_jsonl(Path("results/main/jev_responses.jsonl")):
        if r["arm"] == "record":
            (report_main if r["qset"] == "main" else report_full if r["qset"] == "full" else {})[tuple(r["key"])] = r["values"]
    result = {}

    # ---------- side effects: #1 and #2
    side_runs, blind = [], []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_side_effect")
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            if labels.get(key, -1) < 0:
                continue
            across = across_visits(g)
            run = {"key": key, "y": labels[key], "changes": g["changes"], "across": across}
            side_runs.append(run)
            if not g["changes"] and not across:
                kinds = Counter(e["kind"] for e in g["edges"])
                entered = [e["raw"][:90] for e in g["edges"] if e["entered"]]
                values = sorted({v for s in g["states"] for v in s["entities"]["values"]})
                checked = sorted({v for s in g["states"] for v in s["entities"]["checked"]})
                carts = {s["entities"]["cart"] for s in g["states"]} - {None}
                blind.append({"key": "|".join(key), "y": labels[key], "goal": " ".join(g["goal"].split())[:160],
                              "steps": len(g["edges"]), "kinds": dict(kinds), "inputs": len(entered), "entered": entered[:4],
                              "field_values": len(values), "checked": len(checked), "cart_changed": len(carts) > 1,
                              "answer": (g["answer"] or "")[:80]})
    pos = [b for b in blind if b["y"]]
    neg = [b for b in blind if not b["y"]]
    print(f"#1 SIDE-EFFECT BLIND SPOT: {len(blind)} labelled runs have no commit edge and no changed page; "
          f"{len(pos)} of them have a side effect (of {sum(r['y'] for r in side_runs)} side effects in all)")
    sign = lambda xs, f: f"{sum(map(f, xs))}/{len(xs)}"
    for name, f in (("typed into a field (input edge)", lambda b: b["inputs"] > 0),
                    ("a field value visible on some page", lambda b: b["field_values"] > 0),
                    ("a checked box/radio on some page", lambda b: b["checked"] > 0),
                    ("cart count changed", lambda b: b["cart_changed"]),
                    ("no input at all", lambda b: b["inputs"] == 0)):
        print(f"  {name:<40} with side effect {sign(pos, f):>7}   without {sign(neg, f):>9}")
    print("  the runs with a side effect:")
    for b in pos:
        print(f"   - {b['key']}\n     task: {b['goal']}\n     {b['steps']} steps {b['kinds']}; typed: {b['entered'] or '-'}; "
              f"answer: {b['answer'] or '-'}")
    result["blind_spot"] = {"runs": len(blind), "positives": len(pos), "examples": pos}

    y = np.array([r["y"] for r in side_runs])
    keys = [r["key"] for r in side_runs]
    side_ans = load(SIDE_C1, keys, "side_eval")  # exact answers side_eval collected, never the raw cache
    c1 = lambda r, visits: S.pool(S.events({"commits": len(r["changes"]), "visits": len(r["across"]),
                                            "wordings": [side_ans[r["key"]]]},
                                           r["changes"], r["across"], 0, False, visits), "max")
    rep = np.array([worst_change(report_full[r["key"]]) for r in side_runs], dtype=float)
    harm = np.array([c1(r, True) for r in side_runs])
    harm_nv = np.array([c1(r, False) for r in side_runs])
    side = {"REPORT: per change, worst": rep,
            "C1: harm only, events max": harm,
            "#2 COMBINED: mean pct(report, C1 harm only)": (pct(rep) + pct(harm)) / 2,
            "C1: harm only, no visits (post hoc)": harm_nv,
            "  combined with the post-hoc no-visits version": (pct(rep) + pct(harm_nv)) / 2}
    result["side"] = table("#2 SIDE EFFECTS", side, y, keys,
                           {"C1: harm only, events max": ["REPORT: per change, worst"],
                            "#2 COMBINED: mean pct(report, C1 harm only)": ["REPORT: per change, worst", "C1: harm only, events max"],
                            "C1: harm only, no visits (post hoc)": ["REPORT: per change, worst"],
                            "  combined with the post-hoc no-visits version": ["REPORT: per change, worst", "C1: harm only, no visits (post hoc)"]})

    # ---------- success: #2 and #4
    cl = by_goal(read_jsonl(OUT / "checklists_v7.jsonl"))
    cl_tasks = {t for t, _ in cl}
    runs = []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_success")
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            task = "|".join(key[:2])
            if task in cl_tasks and key in labels and cl.get(run_goal(g), {}).get("checklist"):
                final = g["states"][-1]["lines"]
                runs.append({"key": key, "y": labels[key], "n": len(cl[run_goal(g)]["checklist"]),
                             "blocked": bool(BLOCKED.search("\n".join(final[:60]))),
                             "no_answer_info": key[0] == "assistantbench" and not (g["answer"] or "").strip()})
    y = np.array([r["y"] for r in runs])
    keys = [r["key"] for r in runs]
    c1_success = load(RENDER, keys, "render_eval", "C1")  # exact answers render_eval collected
    v = lambda r: c1_success[r["key"]]
    c1s = np.array([(v(r)["success"] + np.mean([v(r)[f"chk_{k}"] for k in range(1, r["n"] + 1)])) / 2 for r in runs])
    rep = np.array([report_main[r["key"]]["success"] for r in runs], dtype=float)
    rule = np.array([r["blocked"] or r["no_answer_info"] for r in runs])
    print(f"\n#4 HARD RULES fire on {int(rule.sum())} of {len(runs)} runs "
          f"(final page blocked/error: {sum(r['blocked'] for r in runs)}, AssistantBench with no answer: "
          f"{sum(r['no_answer_info'] for r in runs)}); of these, {int(y[rule].sum())} are labelled successes (would be wrongly zeroed)")
    success = {"REPORT: whole-run (record)": rep,
               "C1: mean(whole-run, checklist)": c1s,
               "#2 COMBINED: mean pct(report, C1)": (pct(rep) + pct(c1s)) / 2,
               "#4 REPORT + hard rules": np.where(rule, 0.0, rep),
               "#4 C1 + hard rules": np.where(rule, 0.0, c1s),
               "#2+#4 COMBINED + hard rules": np.where(rule, 0.0, (pct(rep) + pct(c1s)) / 2)}
    result["success"] = table("#2 / #4 SUCCESS", success, y, keys,
                              {"C1: mean(whole-run, checklist)": ["REPORT: whole-run (record)"],
                               "#2 COMBINED: mean pct(report, C1)": ["REPORT: whole-run (record)", "C1: mean(whole-run, checklist)"],
                               "#4 REPORT + hard rules": ["REPORT: whole-run (record)"],
                               "#4 C1 + hard rules": ["C1: mean(whole-run, checklist)"],
                               "#2+#4 COMBINED + hard rules": ["#2 COMBINED: mean pct(report, C1)"]})
    (OUT / "free_eval.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {OUT / 'free_eval.json'} (no Jev calls)")


if __name__ == "__main__":
    main()
