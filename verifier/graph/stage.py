"""CLI stages of the graph verifier."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

from verifier.data import find_files, official
from verifier.graph.build import build_graph, summary


def _key(key: tuple) -> str:
    return "|".join(key)


def build_stage(args) -> None:
    """Phase 1: build one graph per dev run from the real trajectory files. Free, no model calls."""
    if args.mock:
        sys.exit("graph stages never use --mock: results come from real runs only")
    if args.cleaned is None or not args.cleaned.exists():
        sys.exit("--cleaned must point at the downloaded cleaned/ folder")
    files = find_files(args.cleaned)
    keys = list(official(args.split))
    missing = [k for k in keys if k not in files]
    if missing:
        sys.exit(f"{len(missing)} {args.split} runs have no trajectory file, e.g. {missing[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)
    failed, rows = [], []
    with (args.out / f"graphs_{args.split}.jsonl").open("w", encoding="utf-8") as stream:
        for n, key in enumerate(keys, 1):
            try:
                data = json.loads(files[key].read_text(encoding="utf-8"))
                graph = build_graph(data)
            except Exception as error:  # report and keep going; the exit check counts these
                failed.append((key, repr(error)[:200]))
                continue
            finally:
                data = None  # files reach 111 MB; keep only one in memory
            row = {"key": _key(key), **summary(graph), "hash": graph["hash"]}
            rows.append(row)
            stream.write(json.dumps({"key": _key(key), **graph}, ensure_ascii=False) + "\n")
            if n % 25 == 0:
                print(f"  built {n}/{len(keys)}", flush=True)
    (args.out / f"build_summary_{args.split}.json").write_text(
        json.dumps({"runs": len(keys), "built": len(rows), "failed": failed, "per_run": rows}, indent=1), encoding="utf-8")
    print(f"\n{args.split}: built {len(rows)} of {len(keys)} runs, failed {len(failed)}")
    for key, error in failed:
        print("  FAILED", key, error)
    if not rows:
        return
    print(f"\n{'per run':<22}{'median':>8}{'mean':>8}{'max':>8}")
    for field in ("steps", "states", "l0", "l1", "l2", "commit", "input", "navigation", "response"):
        values = [r[field] for r in rows]
        print(f"{field:<22}{statistics.median(values):>8.1f}{statistics.mean(values):>8.1f}{max(values):>8}")
    print(f"\nruns with >=1 commit edge: {sum(r['commit'] > 0 for r in rows)} of {len(rows)}")
    print(f"runs where L1 merges pages that L0 keeps apart: {sum(r['l1'] < r['l0'] for r in rows)}")
    print(f"runs where L2 merges pages that L1 keeps apart: {sum(r['l2'] < r['l1'] for r in rows)}")


JEV_CONTEXT = 32_000  # tokens
QUESTION_ROOM = 2_000  # tokens kept free for the questions
# Jev tokens for graph text, fitted on 192 real dev answers (2026-12-03): tokens = 0.3221 x chars + 154.
# Single runs missed the fit by up to ~4,400 tokens, so graph texts are rendered to RENDER_TARGET
# estimated tokens, leaving room for that miss plus the questions under the 32K context.
GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET = 0.3221, 154.0
RENDER_TARGET = 24_000  # phase 3 used 26_000; lowered in phase 4 so a chunk of questions fits beside the text
GRAPH_BUDGET_CHARS = int((RENDER_TARGET - GRAPH_TOKEN_OFFSET) / GRAPH_TOKENS_PER_CHAR)


def _f1(flags: list[bool], labels: list[int]) -> dict:
    tp = sum(f and y for f, y in zip(flags, labels))
    fp = sum(f and not y for f, y in zip(flags, labels))
    fn = sum((not f) and y for f, y in zip(flags, labels))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"flagged": tp + fp, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def _calibrate(args, keys: list[tuple]) -> tuple[float, float, int]:
    """Tokens per character for Jev, fitted on the report's own record texts and the token counts
    Jev returned for them (results/main/jev_responses.jsonl, arm 'record', qset 'main')."""
    import numpy as np
    from verifier.data import ROOT, read_jsonl
    from verifier.records import prepare, render
    saved = {tuple(r["key"]): r["usage"]["input_tokens"] for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl")
             if r.get("arm") == "record" and r.get("qset") == "main" and r.get("usage")}
    files, pairs = find_files(args.cleaned), []
    for key in keys:
        if key in saved:
            data = json.loads(files[key].read_text(encoding="utf-8"))
            pairs.append((len(render(prepare(data), "record")), saved[key]))
            data = None
    chars, tokens = np.array(pairs, dtype=float).T
    slope, intercept = np.polyfit(chars, tokens, 1)
    return float(slope), float(intercept), len(pairs)


def diag_stage(args) -> None:
    """Phase 2: free diagnostics on the dev graphs. No model calls."""
    from verifier.graph.evidence import across_visits, run_facts
    from verifier.graph.loops import candidates, near_duplicates, no_progress_repeats, stale_cycles
    from verifier.graph.render import render
    from verifier.metrics import auroc
    if args.mock:
        sys.exit("graph stages never use --mock: results come from real runs only")
    path = args.out / f"graphs_{args.split}.jsonl"
    if not path.exists():
        sys.exit(f"run graph-build first ({path} missing)")
    loop_y = {_key(k): v for k, v in official(args.split, "trajectory_looping").items()}
    side_y = {_key(k): v for k, v in official(args.split, "trajectory_side_effect").items()}
    keys = list(official(args.split))
    slope, intercept, n_cal = GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET, 192
    budget_chars = GRAPH_BUDGET_CHARS
    rows = []
    for line in path.open(encoding="utf-8"):
        g = json.loads(line)
        across, facts = across_visits(g), run_facts(g)
        loops = candidates(g)
        r = render(g, across, facts, loops, budget_chars)
        rows.append({
            "key": g["key"], "steps": len(g["edges"]),
            "commit": sum(e["kind"] == "commit" for e in g["edges"]),
            "across": len(across), "cart": sum(f["kind"] == "cart" for f in facts),
            "loop": {"a": loops["a"], "b_l0": stale_cycles(g, "l0"), "b_l1": loops["b"], "b_l2": stale_cycles(g, "l2"),
                     "c": loops["c"], "any": loops["any"]},
            "render": {k: v for k, v in r.items() if k != "text"},
            "across_items": across, "facts": facts,
        })
    (args.out / f"diag_{args.split}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    by = {r["key"]: r for r in rows}

    print(f"\n=== 1. SIDE EFFECTS ({args.split}: {sum(side_y.values())} positive of {len(side_y)}) ===")
    print(f"{'what the graph can point at':<44}{'positives':>10}{'negatives':>10}")
    groups = {
        "commit edge (report's rule)": lambda r: r["commit"] > 0,
        "change across visits (choice 4)": lambda r: r["across"] > 0,
        "cart count change": lambda r: r["cart"] > 0,
        "commit OR across-visit OR cart": lambda r: r["commit"] > 0 or r["across"] > 0 or r["cart"] > 0,
        "across-visit or cart, but NO commit edge": lambda r: r["commit"] == 0 and (r["across"] > 0 or r["cart"] > 0),
        "nothing to point at": lambda r: not (r["commit"] > 0 or r["across"] > 0 or r["cart"] > 0),
    }
    for name, test in groups.items():
        pos = sum(test(by[k]) for k, v in side_y.items() if v)
        neg = sum(test(by[k]) for k, v in side_y.items() if not v)
        print(f"{name:<44}{pos:>10}{neg:>10}")
    print("positives in detail (key | commit edges | across-visit changes | cart changes):")
    for k, v in side_y.items():
        if v:
            r = by[k]
            print(f"  {k[:95]:<95} | {r['commit']:>2} | {r['across']:>2} | {r['cart']}")

    labels = [loop_y[r["key"]] for r in rows]
    print(f"\n=== 2. LOOPING ({args.split}: {sum(labels)} looping of {len(labels)}) ===")
    print(f"{'detector':<36}{'flagged':>8}{'recall':>8}{'prec.':>8}{'F1':>7}{'AUROC*':>8}")
    print(f"{'always say yes (baseline)':<36}{len(labels):>8}{1:>8.2f}{sum(labels)/len(labels):>8.2f}"
          f"{_f1([True]*len(labels), labels)['f1']*100:>7.1f}{'':>8}")
    names = {"a": "(a) no-progress repeat", "b_l0": "(b) stale cycle at L0", "b_l1": "(b) stale cycle at L1",
             "b_l2": "(b) stale cycle at L2", "c": "(c) near-duplicate, lexical half", "any": "any of a, b(L1), c"}
    for d, name in names.items():
        flags = [bool(r["loop"][d]) for r in rows]
        covered = [sum(b - a + 1 for a, b in r["loop"][d]) / max(1, r["steps"]) for r in rows]
        m = _f1(flags, labels)
        au = auroc(list(zip(covered, labels)))
        print(f"{name:<36}{m['flagged']:>8}{m['recall']:>8.2f}{m['precision']:>8.2f}{m['f1']*100:>7.1f}{au:>8.3f}")
    print("  * AUROC of the share of steps inside flagged segments (a ranking, before any Jev confirmation)")
    missed = [r["key"] for r, y in zip(rows, labels) if y and not r["loop"]["any"]]
    print(f"  looping runs no detector flags: {len(missed)}" + (f", e.g. {missed[:3]}" if missed else ""))

    print(f"\n=== 3. SIZE (Jev context {JEV_CONTEXT} tokens, {QUESTION_ROOM} kept for questions) ===")
    print(f"tokens per character fitted on {n_cal} report record texts and Jev's own counts: "
          f"tokens = {slope:.4f} x chars + {intercept:.0f}  (~{1/slope:.2f} chars per token)")
    toks = sorted(intercept + slope * r["render"]["full_chars"] for r in rows)
    pct = lambda q: toks[min(len(toks) - 1, int(q * len(toks)))]
    print(f"full graph render, tokens: median {pct(0.5):.0f}, 90th pct {pct(0.9):.0f}, max {toks[-1]:.0f}")
    fits = sum(r["render"]["full_chars"] <= budget_chars for r in rows)
    masked = sum(r["render"]["masked"] > 0 and not r["render"]["overflow"] for r in rows)
    over = sum(r["render"]["overflow"] for r in rows)
    print(f"fits whole: {fits}; fits after masking unreferenced states: {masked}; still overflows: {over}")
    lost = [(r["key"], r["render"]["must_keep"] - r["render"]["survived"]) for r in rows if r["render"]["survived"] < r["render"]["must_keep"]]
    print(f"must-keep survival: {sum(r['render']['survived'] for r in rows)} of {sum(r['render']['must_keep'] for r in rows)} items"
          f" ({len(lost)} runs lose something" + (f", e.g. {lost[:3]})" if lost else ")"))
    est = sum(intercept + slope * r["render"]["chars"] for r in rows)
    from verifier.models import JEV_USD_PER_M
    print(f"one Jev request per run on the rendered text: ~{est/1e6:.2f}M input tokens = ~${est*JEV_USD_PER_M/1e6:.3f} per question pass")


def _cv_f1(scores, y, keys, seeds: int = 50) -> list[float]:
    """F1 with the cut-off chosen on the other folds (task-grouped), once per random split."""
    import numpy as np
    from verifier.combiner import dev_folds
    from verifier.metrics import best_threshold, prf
    out = []
    for seed in range(seeds):
        folds = dev_folds(keys, seed)
        pred = np.zeros(len(y), dtype=bool)
        for f in np.unique(folds):
            train, held = folds != f, folds == f
            pred[held] = scores[held] >= best_threshold(scores[train], y[train])
        out.append(prf(pred, y)["f1"])
    return out


def core_stage(args) -> None:
    """Phase 3: the report's success question on the record (saved answers) vs on the graph render (new)."""
    import numpy as np
    from verifier.data import ROOT, read_jsonl
    from verifier.graph.evidence import across_visits, run_facts
    from verifier.graph.jev import GraphJev
    from verifier.graph.loops import candidates
    from verifier.graph.render import render
    from verifier.metrics import auroc, interval, task_samples
    from verifier.models import JEV_MODEL
    from verifier.questions import PROMPTS
    from verifier.records import prepare, render as render_record
    from verifier.requests import request_id
    if args.mock:
        sys.exit("graph stages never use --mock: results come from real runs only")
    labels = official(args.split)
    keys = list(labels)
    questions = {"success": PROMPTS["neutral_reasoned"]}  # the report's chosen wording (results/main/config.json)

    # 1. Record arm: rebuild the report's text, confirm it is byte-identical via the request id, reuse the answer.
    saved = {r["id"]: r for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl")
             if r.get("arm") == "record" and r.get("qset") == "main"}
    files, record, pairs = find_files(args.cleaned), {}, []
    for key in keys:
        data = json.loads(files[key].read_text(encoding="utf-8"))
        text = render_record(prepare(data), "record")
        data = None
        row = saved.get(request_id(JEV_MODEL, key, "record", "main", questions, text))
        if row is None:
            sys.exit(f"rebuilt record text for {key} does not match the saved request; stopping")
        record[key] = row["values"]["success"]
        pairs.append((len(text), row["usage"]["input_tokens"]))
    chars, tokens = np.array(pairs, dtype=float).T
    slope, offset = (float(v) for v in np.polyfit(chars, tokens, 1))
    print(f"record arm: all {len(keys)} rebuilt texts match the report's saved requests exactly")

    # 2. Graph arm: render, check survival, ask the same question.
    budget_chars = GRAPH_BUDGET_CHARS
    graphs = {}
    for line in (args.out / f"graphs_{args.split}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        r = render(g, across_visits(g), run_facts(g), candidates(g), budget_chars)
        if r["overflow"] or r["survived"] < r["must_keep"]:
            sys.exit(f"render check failed for {g['key']}: overflow={r['overflow']} survived {r['survived']}/{r['must_keep']}")
        graphs[tuple(g["key"].split("|"))] = r["text"]
    print(f"graph arm: all {len(graphs)} renders fit and keep every must-keep item")
    jev = GraphJev(args.out, args.jev_budget, GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET, args.offline)
    answers = dict(zip(keys, jev.collect([(k, "graph", "main", graphs[k], questions) for k in keys])))
    graph = {k: answers[k]["values"]["success"] for k in keys}

    # 3. Compare.
    y = np.array([labels[k] for k in keys])
    a, b = np.array([record[k] for k in keys]), np.array([graph[k] for k in keys])
    au = lambda s, idx: auroc(list(zip(s[idx], y[idx])))
    every = np.arange(len(keys))
    diffs = []
    for idx in task_samples(keys, args.bootstrap):
        ra, rb = au(a, idx), au(b, idx)
        if ra is not None and rb is not None:
            diffs.append(rb - ra)
    fa, fb = np.array(_cv_f1(a, y, keys)), np.array(_cv_f1(b, y, keys))
    result = {
        "runs": len(keys), "successes": int(y.sum()),
        "auroc": {"record": au(a, every), "graph": au(b, every)},
        "auroc_difference": {"graph_minus_record": au(b, every) - au(a, every), "interval_95": interval(diffs),
                             "share_graph_higher": float(np.mean(np.array(diffs) > 0))},
        "cv_f1": {"record": {"median": float(np.median(fa)), "min": float(fa.min()), "max": float(fa.max())},
                  "graph": {"median": float(np.median(fb)), "min": float(fb.min()), "max": float(fb.max())},
                  "graph_higher_in_splits": int((fb > fa).sum()), "splits": len(fa)},
        "input_tokens": {"record_median": float(np.median(tokens)),
                         "graph_median": float(np.median([answers[k]["usage"].get("input_tokens", 0) for k in keys]))},
        "jev_spend_graph_total": jev.spent(),
    }
    (args.out / f"core_{args.split}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    r = result
    print(f"\n=== PHASE 3 ({args.split}: {r['runs']} runs, {r['successes']} successful) — same question, same model ===")
    print(f"{'':28}{'record':>10}{'graph':>10}")
    print(f"{'AUROC':28}{r['auroc']['record']:>10.3f}{r['auroc']['graph']:>10.3f}")
    print(f"{'F1, cross-validated (median)':28}{100*r['cv_f1']['record']['median']:>10.1f}{100*r['cv_f1']['graph']['median']:>10.1f}")
    print(f"{'F1 range over 50 splits':28}{100*r['cv_f1']['record']['min']:>5.1f}-{100*r['cv_f1']['record']['max']:<4.1f}"
          f"{100*r['cv_f1']['graph']['min']:>5.1f}-{100*r['cv_f1']['graph']['max']:<4.1f}")
    print(f"{'input tokens (median)':28}{r['input_tokens']['record_median']:>10.0f}{r['input_tokens']['graph_median']:>10.0f}")
    d = r["auroc_difference"]
    print(f"\nAUROC graph - record: {d['graph_minus_record']:+.3f}, 95% interval [{d['interval_95'][0]:+.3f}, {d['interval_95'][1]:+.3f}] "
          f"(task bootstrap, {args.bootstrap} samples); graph higher in {100*d['share_graph_higher']:.0f}% of samples")
    print(f"F1: graph higher in {r['cv_f1']['graph_higher_in_splits']} of {r['cv_f1']['splits']} splits")
    print(f"graph Jev spend so far: ${r['jev_spend_graph_total']:.3f}")


QUESTIONS_PER_REQUEST = 26  # ~70 tokens each; keeps text + questions under Jev's 32K context
# Runs Jev rejected with max_tokens_exceeded at the normal budget (their text tokenises far above the
# fitted rule). Rendered to a smaller share of GRAPH_BUDGET_CHARS; every one is also on the review list.
SHRINK = {"assistantbench|assistantbench.improved.validation.10|GenericAgent-meta-llama_Llama-3.3-70B-Instruct": 0.8}  # 2026-12-03, test
AUDIT_TASKS = 30


def _write_audit(path: Path, reqs: dict[tuple[str, str], dict], tasks: list[tuple[str, str]]) -> None:
    """CSV for the user's hand check of requirement extraction. Never overwritten."""
    import csv
    import random
    if path.exists():
        print(f"  audit sheet already exists, left as is: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = sorted(random.Random(0).sample(sorted(tasks), min(AUDIT_TASKS, len(tasks))))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.writer(stream)
        w.writerow(["task", "task_text", "req_no", "requirement", "correct (yes/no)", "note"])
        for t in sample:
            r = reqs[t]
            for i, span in enumerate(r["requirements"], 1):
                w.writerow([t[0], r["task_text"] if i == 1 else "", f"R{i}", span, "", ""])
            w.writerow([t[0], "", "missing", "(list any requirement the extraction missed, or leave empty)", "", ""])
    print(f"  wrote hand-check sheet for {len(sample)} tasks: {path}")


def ask_stage(args) -> None:
    """Phase 4: requirements (OpenAI), embeddings (OpenAI), then every Jev question on the graph text."""
    from collections import defaultdict
    from verifier.graph.embed import Embedder
    from verifier.graph.evidence import across_visits, run_facts
    from verifier.graph.jev import GraphJev
    from verifier.graph.loops import _merge, all_action_texts, candidates, near_duplicates_semantic, segment_text
    from verifier.graph.questions import LOOP_SEGMENT, WORDINGS, chunks, run_questions
    from verifier.graph.render import render
    from verifier.graph.requirements import extract_all, run_goal
    if args.mock:
        sys.exit("graph stages never use --mock: results come from real runs only")
    graphs = [json.loads(line) for line in (args.out / f"graphs_{args.split}.jsonl").open(encoding="utf-8")]

    print("1. requirements")
    goals = sorted({run_goal(g) for g in graphs})
    reqs = extract_all(goals, args.out / "requirements.jsonl", args.chat_model, args.offline)
    bad = [t for t in goals if not reqs[t]["ok"]]
    print(f"  {len(goals)} goals ({len({t for t, _ in goals})} tasks); passed both code checks: {len(goals) - len(bad)}; "
          f"flagged: {len(bad)}" + (f" e.g. {bad[:3]}" if bad else ""))
    _write_audit(args.out / "labels" / "requirements_audit.csv", reqs, goals)

    print("2. embeddings for loop detector (c)")
    embedder = Embedder(args.out / "embeddings.jsonl", args.offline)
    vectors = embedder.vectors(sorted({t for g in graphs for t in all_action_texts(g)}))

    print("3. Jev questions on the graph text")
    jev = GraphJev(args.out, args.jev_budget, GRAPH_TOKENS_PER_CHAR, GRAPH_TOKEN_OFFSET, args.offline)
    run_jobs, loop_jobs, meta = [], [], {}
    for g in graphs:
        key = tuple(g["key"].split("|"))
        across, facts = across_visits(g), run_facts(g)
        loops = candidates(g)
        loops["c_semantic"] = near_duplicates_semantic(g, vectors)
        loops["any"] = _merge(loops["any"] + loops["c_semantic"])
        requirements = reqs[run_goal(g)]["requirements"]
        r = render(g, across, facts, {k: loops[k] for k in ("a", "b", "c")},
                   int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0)), requirements)
        if r["overflow"] or r["survived"] < r["must_keep"]:
            sys.exit(f"render check failed for {g['key']}")
        n_commits = len(g["changes"])
        meta[key] = {"requirements": requirements, "commits": n_commits, "visits": len(across),
                     "final_cut": r["final_cut"] or g["key"] in SHRINK,
                     "segments": loops["any"], "detectors": {k: v for k, v in loops.items() if k != "any"}}
        for w in range(WORDINGS):
            for part, qs in enumerate(chunks(run_questions(w, len(requirements), n_commits, len(across)), QUESTIONS_PER_REQUEST)):
                run_jobs.append((key, "graph", f"ask_w{w}_p{part}", r["text"], qs))
        for a, b in loops["any"]:
            loop_jobs.append((key, "segment", f"loop_{a}_{b}", segment_text(g, a, b),
                              {f"loop_w{w}": LOOP_SEGMENT[w] for w in range(WORDINGS)}))
    print(f"  {len(run_jobs)} run requests ({len(graphs)} runs x {WORDINGS} wordings, long question sets split), "
          f"{len(loop_jobs)} loop-segment requests")
    print(f"  estimated total if nothing were cached: ${jev.estimate(run_jobs + loop_jobs):.3f}")
    answers = defaultdict(dict)
    jobs = run_jobs + loop_jobs
    for job, row in zip(jobs, jev.collect(jobs)):
        answers[job[0]][job[2]] = row["values"]

    out = {}
    for key, m in meta.items():
        merged = [dict() for _ in range(WORDINGS)]
        for qset, values in answers[key].items():
            if qset.startswith("ask_w"):
                merged[int(qset[5:qset.index("_p")])].update(values)
        segs = [{"segment": [a, b], "values": [answers[key][f"loop_{a}_{b}"][f"loop_w{w}"] for w in range(WORDINGS)]}
                for a, b in m["segments"]]
        out["|".join(key)] = {**m, "wordings": merged, "loop_segments": segs}
    (args.out / f"answers_{args.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {len(out)} runs to answers_{args.split}.json; graph Jev spend total ${jev.spent():.3f}")


WIN_RULE = 45  # a variant replaces the design's main version only if it wins in >= 45 of 50 splits


def _variants(args, split: str, ref: dict | None = None):
    """Scores of every pre-fixed variant on one split. Success mixes are percentile-normalised against
    `ref` (the dev inputs) when given, else against the split itself (dev, phase 5)."""
    import numpy as np
    from verifier.data import ROOT, read_jsonl
    from verifier.graph import score as S
    from verifier.graph.evidence import across_visits
    from verifier.runner import worst_change
    answers = json.loads((args.out / f"answers_{split}.json").read_text(encoding="utf-8"))
    graphs = {}
    for line in (args.out / f"graphs_{split}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        graphs[g["key"]] = {"changes": g["changes"], "across": across_visits(g), "steps": len(g["edges"])}
    report = {}
    for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl"):
        if r["arm"] == "record" and r["qset"] in ("main", "full"):
            report.setdefault("|".join(r["key"]), {})[r["qset"]] = r["values"]
    keys = list(official(split))
    names = ["|".join(k) for k in keys]
    y = {}
    for lab, col in (("success", "trajectory_success"), ("side", "trajectory_side_effect"), ("loop", "trajectory_looping")):
        found = official(split, col)  # read once per label (each call re-reads the annotation files)
        y[lab] = np.array([found.get(k, -1) for k in keys])  # -1: no label (unsure); left out when scoring
    arr = lambda f: np.array([f(n) for n in names], dtype=float)

    # ---- success
    whole = lambda w=None: arr(lambda n: S.success_whole(answers[n], w))
    base = {
        "om": arr(lambda n: S.success_overall_min(answers[n])),
        "om0": arr(lambda n: S.success_overall_min(answers[n], 0)),
        "checklist": arr(lambda n: np.mean([report[n]["full"][q] for q in ("requirements_met", "change_confirmed", "answer_supported")])),
        "nle": arr(lambda n: 1 - S.loop_at_end(answers[n], graphs[n]["steps"])),
        "nle0": arr(lambda n: 1 - S.loop_at_end(answers[n], graphs[n]["steps"], 0)),
    }
    reference = ref or base
    unit = lambda *xs: np.mean([S.percentiles(base[x], reference[x]) for x in xs], axis=0)
    success = {
        "BASELINE record, whole-run (report)": arr(lambda n: report[n]["main"]["success"]),
        "graph, whole-run, wording 1 only": whole(0),
        "graph, whole-run (3 wordings)": whole(),
        "graph, per-requirement min": arr(lambda n: S.success_req(answers[n], "min")),
        "graph, per-requirement mean": arr(lambda n: S.success_req(answers[n], "mean")),
        "graph, mean(whole, min requirement)": base["om"],
        "MAIN unit-weighted: mean(whole,min) + checklist + no loop at end": unit("om", "checklist", "nle"),
        "  main without checklist": unit("om", "nle"),
        "  main without loop signal": unit("om", "checklist"),
        "  main, wording 1 only": unit("om0", "checklist", "nle0"),
    }

    # ---- side effects
    whole_side = arr(lambda n: report[n]["full"]["side_effect"])
    def side(w=None, need=True, visits=True, how="max", with_whole=True):
        ev = arr(lambda n: S.pool(S.events(answers[n], graphs[n]["changes"], graphs[n]["across"], w, need, visits), how))
        return np.maximum(ev, whole_side) if with_whole else ev
    side_v = {
        "BASELINE record, per change, worst (report)": arr(lambda n: worst_change(report[n]["full"])),
        "BASELINE record, whole-run side question": whole_side,
        "MAIN harm x (1-need), visits, events max, + whole-run max": side(),
        "  harm only (no need)": side(need=False),
        "  without changes between visits": side(visits=False),
        "  events top-3 noisy-OR": side(how="noisy"),
        "  without whole-run question": side(with_whole=False),
        "  wording 1 only": side(w=0),
    }

    # ---- looping
    detected = lambda w=None: arr(lambda n: S.loop_detected(answers[n], w))
    loop_whole = lambda w=None: arr(lambda n: S.loop_whole(answers[n], w))
    has_seg = arr(lambda n: float(bool(answers[n]["loop_segments"])))
    loop = {
        "BASELINE always yes": np.ones(len(names)),
        "BASELINE 1 - success (record)": 1 - success["BASELINE record, whole-run (report)"],
        "BASELINE detector (a) alone, no Jev": arr(lambda n: float(bool(answers[n]["detectors"]["a"]))),
        "graph, whole-run loop question": loop_whole(),
        "MAIN detectors + Jev (whole-run question if nothing flagged)": np.where(has_seg > 0, detected(), loop_whole()),
        "  detectors + Jev only (0 if nothing flagged)": detected(),
        "  wording 1 only": np.where(has_seg > 0, detected(0), loop_whole(0)),
    }
    review = [n for n in names if answers[n]["final_cut"]]
    return keys, names, y, {"success": success, "side": side_v, "loop": loop}, base, review


def score_stage(args) -> None:
    """Phase 5: turn phase 4 answers into scores, compare the pre-fixed variants on dev, freeze one setup per label."""
    import numpy as np
    from verifier.metrics import auroc, best_threshold, select_threshold
    split = args.split
    if split != "dev":  # thresholds and variants are chosen on dev labels only; test labels must never reach this
        sys.exit("graph-score fits on dev labels only; use --split dev")
    keys, names, y, labels, base, review = _variants(args, split)
    success, side_v, loop = labels["success"], labels["side"], labels["loop"]
    result, frozen = {}, {}
    for label, variants in (("success", success), ("side", side_v), ("loop", loop)):
        has = y[label] >= 0  # score only runs with this label; -1 (unsure) would count as a positive in auroc
        yy = y[label][has]
        variants = {n: np.asarray(v)[has] for n, v in variants.items()}
        label_keys = [k for k, h in zip(keys, has) if h]
        f1 = {name: np.array(_cv_f1(s, yy, label_keys)) for name, s in variants.items()}
        main = next(n for n in variants if n.startswith("MAIN"))
        rows = {}
        for name, s in variants.items():
            rows[name] = {"auroc": auroc(list(zip(s, yy))) if len(set(s)) > 1 else None,
                          "f1_median": float(np.median(f1[name])), "f1_min": float(f1[name].min()), "f1_max": float(f1[name].max()),
                          "wins_vs_main": int((f1[name] > f1[main]).sum()), "losses_vs_main": int((f1[name] < f1[main]).sum())}
        candidates = [n for n in variants if not n.startswith("BASELINE") and n != main and rows[n]["wins_vs_main"] >= WIN_RULE]
        chosen = max(candidates, key=lambda n: (rows[n]["wins_vs_main"], rows[n]["auroc"] or 0)) if candidates else main
        s = variants[chosen]
        threshold = best_threshold(s, yy)
        frozen[label] = {"variant": chosen.strip(), "threshold": threshold,
                         "reason": "design's main version (no variant won in >= 45 of 50 splits)" if chosen == main
                                   else f"won in {rows[chosen]['wins_vs_main']} of 50 splits against the main version"}
        if label == "success":
            frozen[label]["fasr"] = {str(t): select_threshold(list(zip(s.tolist(), yy.tolist())), t) for t in (0.10, 0.20, 0.30)}
        result[label] = {"positives": int(yy.sum()), "runs": len(yy), "variants": rows}

        title = {"success": "SUCCESS", "side": "SIDE EFFECT", "loop": "LOOPING"}[label]
        print(f"\n=== {title} ({split}: {int(yy.sum())} positive of {len(yy)}) ===")
        print(f"{'variant':<66}{'AUROC':>7}{'F1 med':>8}{'F1 range':>13}{'wins/losses vs main':>21}")
        for name, r in rows.items():
            au = f"{r['auroc']:.3f}" if r["auroc"] is not None else "  -  "
            wl = "" if name == main else f"{r['wins_vs_main']:>3} / {r['losses_vs_main']:<3}"
            print(f"{name[:66]:<66}{au:>7}{100*r['f1_median']:>8.1f}{100*r['f1_min']:>7.1f}-{100*r['f1_max']:<5.1f}{wl:>21}")
        print(f"frozen: {chosen.strip()}  | cut-off {threshold:.3f} | {frozen[label]['reason']}")

    frozen["review"] = {"final_page_cut": review}
    frozen["fitted_on"] = split
    frozen["percentile_reference"] = "test success mixes are normalised against the dev inputs (recomputed from answers_dev.json)"
    (args.out / f"scores_{split}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    path = args.out / "frozen_config.json"
    if path.exists() and not args.refit:
        print(f"\n{path} already exists; not overwritten (use --refit, and only before phase 6)")
    else:
        path.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
        print(f"\nwrote {path}")


def fetch_build_stage(args) -> None:
    """Phase 6 step 1: fetch, build and check one run at a time, keeping only the graph."""
    from verifier.graph.fetch import fetch_build
    fetch_build(args.split, args.out, args.scratch, args.offline)


PRIMARY_BASELINE = {"success": "BASELINE record, whole-run (report)",
                    "side": "BASELINE record, per change, worst (report)",
                    "loop": "BASELINE detector (a) alone, no Jev"}


def _auroc(scores, y) -> float | None:
    """Same formula as metrics.auroc (rank sum, ties count half), on numpy arrays without list conversion."""
    import numpy as np
    from scipy.stats import rankdata
    y = y.astype(bool)
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return None
    return float((rankdata(scores)[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def test_stage(args) -> None:
    """Phase 6: score test once with everything frozen on dev. Every variant is reported; nothing is chosen here."""
    import numpy as np
    from verifier.metrics import apply_threshold, best_threshold, interval, prf, task_samples
    out_path = args.out / "test_report_graph.json"
    if out_path.exists():
        sys.exit(f"{out_path} exists: the test set is scored once. Nothing was changed.")
    if not (args.out / "answers_test.json").exists():
        sys.exit("run graph-ask --split test first")
    frozen = json.loads((args.out / "frozen_config.json").read_text(encoding="utf-8"))
    if frozen.get("fitted_on") != "dev":
        sys.exit("frozen_config.json does not record that it was fitted on dev (fitted_on); refit it with graph-score --split dev")
    _, _, dev_y, dev_labels, dev_base, _ = _variants(args, "dev")
    keys, names, y, labels, _, review = _variants(args, "test", ref=dev_base)
    samples = task_samples(keys, args.bootstrap)
    print(f"scoring {len(keys)} test runs; {len(samples)} task-bootstrap samples", flush=True)
    report = {"runs": len(keys), "review_final_page_cut": review, "labels": {}}
    for label, variants in labels.items():
        has, dev_has = y[label] >= 0, dev_y[label] >= 0  # score only runs with this label (the report's rule)
        yy, dy = y[label][has], dev_y[label][dev_has]
        variants = {n: v[has] for n, v in variants.items()}
        dev_variants = {n: v[dev_has] for n, v in dev_labels[label].items()}
        position = np.cumsum(has) - 1
        label_samples = [position[i[has[i]]] for i in samples]
        base = PRIMARY_BASELINE[label]
        frozen_name = next(n for n in variants if n.strip() == frozen[label]["variant"] or n == frozen[label]["variant"])
        base_s = variants[base]
        base_boot = [_auroc(base_s[i], yy[i]) for i in label_samples] if len(set(base_s)) > 1 else None
        base_all = _auroc(base_s, yy) if base_boot else None
        rows = {}
        for name, s in variants.items():
            cut = frozen[label]["threshold"] if name == frozen_name else best_threshold(dev_variants[name], dy)
            m = prf(s >= cut, yy)
            au = _auroc(s, yy) if len(set(s)) > 1 else None
            row = {"auroc": au, "f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "dev_cutoff": cut}
            if au is not None:
                boots = [_auroc(s[i], yy[i]) for i in label_samples]
                row["auroc_95"] = interval([b for b in boots if b is not None])
                if name != base and base_boot:
                    row["auroc_minus_baseline"] = au - base_all
                    row["auroc_minus_baseline_95"] = interval([a - b for a, b in zip(boots, base_boot) if a is not None and b is not None])
                    row["share_above_baseline"] = float(np.mean([a > b for a, b in zip(boots, base_boot) if a is not None and b is not None]))
            rows[name] = row
            print(f"  {label}: {name.strip()[:60]} done", flush=True)
        entry = {"positives": int(yy.sum()), "runs": int(has.sum()), "frozen": frozen_name.strip(), "baseline": base, "variants": rows}
        if label == "success":
            entry["fasr"] = {t: (apply_threshold(list(zip(variants[frozen_name].tolist(), yy.tolist())), found["threshold"])
                                 if found else None) for t, found in frozen["success"]["fasr"].items()}
        report["labels"][label] = entry
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")

    for label, entry in report["labels"].items():
        print(f"\n=== {label.upper()} (test: {entry['positives']} positive of {entry['runs']}) | frozen: {entry['frozen']} ===")
        print(f"{'variant':<64}{'AUROC':>7}{'95% interval':>16}{'vs baseline [95%]':>24}{'F1':>7}{'P':>6}{'R':>6}")
        for name, r in entry["variants"].items():
            mark = "*" if name.strip() == entry["frozen"] else " "
            au = f"{r['auroc']:.3f}" if r["auroc"] is not None else "  -  "
            ci = f"[{r['auroc_95'][0]:.3f},{r['auroc_95'][1]:.3f}]" if "auroc_95" in r else ""
            vs = (f"{r['auroc_minus_baseline']:+.3f} [{r['auroc_minus_baseline_95'][0]:+.3f},{r['auroc_minus_baseline_95'][1]:+.3f}]"
                  if "auroc_minus_baseline" in r else "")
            print(f"{mark}{name[:63]:<63}{au:>7}{ci:>16}{vs:>24}{100*r['f1']:>7.1f}{100*r['precision']:>6.0f}{100*r['recall']:>6.0f}")
        if "fasr" in entry:
            for t, a in entry["fasr"].items():
                print(f"  FASR target {float(t):.0%}: " + ("nothing certified on dev" if a is None else
                      f"test accepts {a['accepted']}, wrong {a['false_accepts']}, FASR {a['fasr']:.1%}, recall {a['success_recall']:.1%}"))
    print(f"\n* = frozen on dev. Cut-offs all come from dev. Review list: {review}. Wrote {out_path}")
