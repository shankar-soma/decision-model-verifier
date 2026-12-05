"""Exploratory comparison of concise graph renders (render_concise.py) on the 272 checklist-test runs.

Variants (fixed before any answer): A current render (answers already cached from checklist_eval),
B AgentRewardBench-style, C1 lossless concise, C2 C1 + checklist-conditioned state selection.
Same questions for every variant: whole-run success (wording 1) + one question per v7 checklist item.

Step 2 (free of Jev) is the recall check: does the evidence survive in each render?
Decision rule, fixed in advance: AUROC of mean(whole-run, checklist mean), task-bootstrap 95% interval of
the difference to A. Adopt a variant only if that interval is above zero; on a tie, prefer the shortest.

Usage: python -m verifier.graph.render_eval [--recall-only] [--jev-budget 4.0]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from verifier.data import official, read_jsonl
from verifier.graph.checklist_eval import TITLE, cv_f1
from verifier.graph.evidence import across_visits, run_facts
from verifier.graph.jev import GraphJev
from verifier.graph.loops import candidates
from verifier.graph.questions import NOTE, SUCCESS, chunks
from verifier.graph.render import render
from verifier.graph.render_concise import render_b, render_c
from verifier.graph.saved_answers import RENDER, save
from verifier.graph.requirements import ACTION_WORDS, FILLER_V6, _chat, as_question_v5, by_goal, content_words, run_goal
from verifier.graph.stage import (GRAPH_BUDGET_CHARS, GRAPH_TOKEN_OFFSET, GRAPH_TOKENS_PER_CHAR,
                                  QUESTIONS_PER_REQUEST, SHRINK, _auroc)
from verifier.metrics import interval, task_samples
from verifier.models import load_env
from verifier.records import short_url

OUT = Path("outputs/graph")
RELEVANCE_PATH = OUT / "relevance_v1.jsonl"
PAGE_CHARS = 8000
RELEVANCE_SYSTEM = (
    "You help check a web agent's run. You see a task, a checklist of what a correct run must do, and ONE page "
    "the agent saw during the run. For each checklist item, rate how useful this page is as evidence for "
    "judging that item: 5 = the page clearly shows what is needed to judge it (the result, the value, the "
    "filled form, the confirmation, or the information to report); 4 = mostly; 3 = partly relevant; "
    "2 = barely; 1 = unrelated. Rate the page as evidence only; do not decide whether the task succeeded. "
    'Answer with JSON only: {"scores": [one integer per checklist item, in order]}'
)
VARIANTS = ("A", "B", "C1", "C2")


def page_text(s: dict) -> str:
    text = "\n".join(s["lines"])
    return f"URL: {short_url(s['url'])}\n" + (text[:PAGE_CHARS] + "\n[...page cut...]" if len(text) > PAGE_CHARS else text)


def relevance_id(model: str, task: str, items: list[str], page: str) -> str:
    return hashlib.sha1(json.dumps([model, RELEVANCE_SYSTEM, task, items, page]).encode()).hexdigest()[:20]


def score_relevance(model: str, task: str, items: list[str], page: str) -> list[int]:
    checklist = "\n".join(f"{k}. {it}" for k, it in enumerate(items, 1))
    messages = [{"role": "system", "content": RELEVANCE_SYSTEM},
                {"role": "user", "content": f"TASK:\n{task}\n\nCHECKLIST:\n{checklist}\n\nPAGE:\n{page}"}]
    for _ in range(3):
        try:
            scores = [int(x) for x in json.loads(_chat(model, messages))["scores"]]
            if len(scores) == len(items) and all(1 <= x <= 5 for x in scores):
                return scores
        except (ValueError, KeyError, TypeError):
            pass
    raise RuntimeError("relevance scorer gave no valid answer in 3 tries")


def relevance_all(runs: list[dict], cl: dict, model: str) -> dict[str, list[int]]:
    cache = {r["id"]: r["scores"] for r in read_jsonl(RELEVANCE_PATH)} if RELEVANCE_PATH.exists() else {}
    todo = {}
    for r in runs:
        items = [i["item"] for i in cl[r["goal"]]["checklist"]]
        task = cl[r["goal"]]["task_text"] if "task_text" in cl[r["goal"]] else r["graph"]["goal"]
        final = r["graph"]["states"][-1]["l0"]
        for s in r["graph"]["states"]:
            if s["l0"] == final:
                continue
            page = page_text(s)
            ident = relevance_id(model, task, items, page)
            r.setdefault("rel_ids", {})[s["l0"]] = ident
            if ident not in cache:
                todo[ident] = (task, items, page)
    print(f"  relevance: {len(todo)} pages to score with {model} ({len(cache)} cached)")
    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool, RELEVANCE_PATH.open("a", encoding="utf-8") as f:
            futures = {pool.submit(score_relevance, model, *args): ident for ident, args in todo.items()}
            for n, fut in enumerate(futures, 1):
                ident = futures[fut]
                cache[ident] = fut.result()
                f.write(json.dumps({"id": ident, "scores": cache[ident]}) + "\n")
                if n % 500 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)
    return cache


def keywords(items: list[str]) -> set[str]:
    return {w for w in content_words(" ".join(items)) if len(w) >= 3 and w not in ACTION_WORDS | FILLER_V6}


def evidence_lines(graph: dict, words: set[str]) -> set[str]:
    out = set()
    for s in graph["states"]:
        for line in s["lines"]:
            if words & set(re.findall(r"[a-z0-9$]+(?:[.'-][a-z0-9]+)*", line.lower())):
                out.add(line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-budget", type=float, default=4.0)
    ap.add_argument("--chat-model", default="gpt-6-luna")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--recall-only", action="store_true", help="stop after the free recall check (no Jev)")
    args = ap.parse_args()
    load_env()

    cl = by_goal(read_jsonl(OUT / "checklists_v7.jsonl"))
    cl_tasks = {t for t, _ in cl}
    print("1. runs of the 90 checklist tasks with a success label (dev + test)")
    runs = []
    for split in ("dev", "test"):
        labels = official(split, "trajectory_success")
        answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            task = "|".join(key[:2])
            if task in cl_tasks and key in labels:
                if run_goal(g) not in cl:
                    sys.exit(f"no checklist for the goal of {g['key']}: run python -m verifier.graph.checklist_eval first")
                if not cl[run_goal(g)]["checklist"]:
                    continue
                runs.append({"key": key, "task": task, "goal": run_goal(g), "split": split, "y": labels[key], "graph": g, "old": answers[g["key"]]})
    print(f"  {len(runs)} runs, {sum(r['y'] for r in runs)} successes, {len({r['task'] for r in runs})} tasks")

    print("2. relevance of each page to the checklist (C2 only; OpenAI)")
    rel = relevance_all(runs, cl, args.chat_model)

    print("3. renders and recall check (free)")
    stats = {v: {"chars": [], "final_cut": 0, "masked_runs": 0, "lost_must_keep": 0, "recall": [], "lines": 0, "found": 0}
             for v in VARIANTS}
    stats["C2"]["hidden"], stats["C2"]["contents"] = 0, 0
    jobs, parts = [], []
    for r in runs:
        g = r["graph"]
        items = [i["item"] for i in cl[r["goal"]]["checklist"]]
        loops = candidates(g)
        loops = {k: loops[k] for k in ("a", "b", "c")}
        across, facts = across_visits(g), run_facts(g)
        budget = int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0))
        rel_l0 = {l0: max(rel[i]) for l0, i in r.get("rel_ids", {}).items()}
        renders = {
            "A": render(g, across, facts, loops, budget, items, TITLE),
            "B": render_b(g, across, facts, loops, budget, items, TITLE),
            "C1": render_c(g, across, facts, loops, budget, items, TITLE),
            "C2": render_c(g, across, facts, loops, budget, items, TITLE, rel_l0),
        }
        ev = evidence_lines(g, keywords(items))
        for v, rr in renders.items():
            if rr["overflow"]:
                sys.exit(f"{v} overflow for {g['key']}")
            st = stats[v]
            st["chars"].append(rr["chars"])
            st["final_cut"] += rr["final_cut"]
            st["masked_runs"] += rr["masked"] > 0
            st["lost_must_keep"] += rr["must_keep"] - rr["survived"]
            found = sum(line in rr["text"] for line in ev)
            st["lines"] += len(ev)
            st["found"] += found
            if ev:
                st["recall"].append(found / len(ev))
            if v == "C2":
                st["hidden"] += rr["hidden"]
                st["contents"] += rr["contents"]
        r["chars"] = {v: rr["chars"] for v, rr in renders.items()}
        qs = {"success": SUCCESS[0]} | {f"chk_{k}": as_question_v5(it) + NOTE for k, it in enumerate(items, 1)}
        for v, rr in renders.items():
            qset = "checklist_v7" if v == "A" else f"concise_{v}"
            for p, part in enumerate(chunks(qs, QUESTIONS_PER_REQUEST)):
                jobs.append((r["key"], "graph", f"{qset}_p{p}", rr["text"], part))
                parts.append((r, v))
        if r is runs[0]:
            (OUT / "render_examples").mkdir(exist_ok=True)
            for v, rr in renders.items():
                (OUT / "render_examples" / f"{v}.txt").write_text(rr["text"], encoding="utf-8")
        r["graph"] = None

    tok = lambda c: GRAPH_TOKEN_OFFSET + GRAPH_TOKENS_PER_CHAR * c
    print(f"\n{'variant':<8}{'median chars':>13}{'mean est. tokens':>18}{'vs A':>7}{'final cut':>10}{'runs masked':>12}"
          f"{'must-keep lost':>15}{'evidence lines kept':>21}{'mean per run':>14}")
    base = np.mean([tok(c) for c in stats["A"]["chars"]])
    for v in VARIANTS:
        st = stats[v]
        t = np.mean([tok(c) for c in st["chars"]])
        print(f"{v:<8}{int(np.median(st['chars'])):>13}{t:>18.0f}{t / base:>7.2f}{st['final_cut']:>10}{st['masked_runs']:>12}"
              f"{st['lost_must_keep']:>15}{st['found'] / st['lines']:>21.3f}{np.mean(st['recall']):>14.3f}")
    print(f"C2: {stats['C2']['hidden']} of {stats['C2']['contents']} non-final page contents rated < 3 and not referenced (title only)")
    print(f"  example renders of {'|'.join(runs[0]['key'])} in {OUT / 'render_examples'}")

    jev = GraphJev(OUT, args.jev_budget, GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET)
    todo = [j for j in jobs if j[2].startswith("concise_")]
    print(f"\n4. Jev: {len(todo)} new requests (B, C1, C2); estimated ${jev.estimate(todo):.3f} if nothing cached; "
          f"graph spend so far ${jev.spent():.3f}, budget ${args.jev_budget:.2f}")
    if args.recall_only:
        return
    got: dict = {}
    for (r, v), row in zip(parts, jev.collect(jobs)):
        got.setdefault((r["key"], v), {}).update(row["values"])
    save(RENDER, {v: {"|".join(r["key"]): got[(r["key"], v)] for r in runs} for v in VARIANTS}, "render_eval")

    print("5. scores")
    y = np.array([r["y"] for r in runs])
    tasks = [r["task"] for r in runs]
    n_items = {r["key"]: len(cl[r["goal"]]["checklist"]) for r in runs}
    scores = {}
    for v in VARIANTS:
        whole = np.array([got[(r["key"], v)]["success"] for r in runs], dtype=float)
        chk = np.array([np.mean([got[(r["key"], v)][f"chk_{k}"] for k in range(1, n_items[r["key"]] + 1)]) for r in runs])
        scores[f"{v}: whole-run"] = whole
        scores[f"{v}: checklist mean"] = chk
        scores[f"{v}: mean(whole, checklist)"] = (whole + chk) / 2
    samples = task_samples([r["key"] for r in runs], args.bootstrap)
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in scores.items()}
    out = {"runs": len(runs), "successes": int(y.sum()), "tasks": len(set(tasks)),
           "note": "exploratory: dev + test runs of 90 tasks; test was already used once in phase 6",
           "sizes": {v: {"median_chars": float(np.median(stats[v]["chars"])), "mean_tokens": float(np.mean([tok(c) for c in stats[v]["chars"]])),
                         "evidence_lines_kept": stats[v]["found"] / stats[v]["lines"], "final_cut": stats[v]["final_cut"]}
                     for v in VARIANTS},
           "variants": {}}
    print(f"\n{'score':<30}{'AUROC':>7}{'95%':>16}{'vs A same score [95%]':>26}{'share >A':>10}{'CV F1':>8}")
    for n, s in scores.items():
        au = _auroc(s, y)
        row = {"auroc": au, "auroc_95": interval([b for b in boots[n] if b is not None]),
               "cv_f1_mean": float(np.mean(cv_f1(s, y, tasks)))}
        ref = "A:" + n.split(":", 1)[1]
        txt = ""
        if n != ref:
            d = [a - b for a, b in zip(boots[n], boots[ref]) if a is not None and b is not None]
            row["vs_A"], row["vs_A_95"] = au - _auroc(scores[ref], y), interval(d)
            row["vs_A_share_higher"] = float(np.mean([x > 0 for x in d]))
            txt = f"{row['vs_A']:+.3f} [{row['vs_A_95'][0]:+.3f},{row['vs_A_95'][1]:+.3f}]"
        out["variants"][n] = row
        share = f"{row['vs_A_share_higher']:.2f}" if "vs_A_share_higher" in row else ""
        print(f"{n:<30}{au:>7.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]{txt:>26}{share:>10}{100 * row['cv_f1_mean']:>8.1f}")
    # The report's own approach (Jev on the flat record, whole-run question), same runs, from saved answers.
    record = {}
    for line in read_jsonl(Path("results/main/jev_responses.jsonl")):
        if line["arm"] == "record" and line["qset"] == "main":
            record[tuple(line["key"])] = line["values"]["success"]
    rec = np.array([record[r["key"]] for r in runs], dtype=float)
    rec_boot = [_auroc(rec[i], y[i]) for i in samples]
    rec_au = _auroc(rec, y)
    out["record"] = {"auroc": rec_au, "auroc_95": interval([b for b in rec_boot if b is not None]),
                     "cv_f1_mean": float(np.mean(cv_f1(rec, y, tasks)))}
    print(f"\nREPORT approach (Jev on the record, whole-run): AUROC {rec_au:.3f} "
          f"[{out['record']['auroc_95'][0]:.3f},{out['record']['auroc_95'][1]:.3f}], CV F1 {100 * out['record']['cv_f1_mean']:.1f}")
    print(f"{'score':<30}{'vs REPORT [95%]':>26}{'share >REPORT':>15}")
    for n, s in scores.items():
        d = [a - b for a, b in zip(boots[n], rec_boot) if a is not None and b is not None]
        row = out["variants"][n]
        row["vs_record"], row["vs_record_95"] = _auroc(s, y) - rec_au, interval(d)
        row["vs_record_share_higher"] = float(np.mean([x > 0 for x in d]))
        print(f"{n:<30}{row['vs_record']:+.3f} [{row['vs_record_95'][0]:+.3f},{row['vs_record_95'][1]:+.3f}]"
              f"{row['vs_record_share_higher']:>12.2f}")
    (OUT / "render_eval_v1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'render_eval_v1.json'}; graph Jev spend total ${jev.spent():.3f}")


if __name__ == "__main__":
    main()
