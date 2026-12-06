from __future__ import annotations

import csv
import json
from pathlib import Path
import random

import numpy as np

from verifier.combiner import VARIANTS, score_variant
from verifier.data import load_votes, official, read_jsonl
from verifier.metrics import auroc, interval, prf, task_samples
from verifier.models import JEV_USD_PER_M
from verifier.pipeline import load_config, side_scores, single_judges
from verifier.records import INPUT_ARMS
from verifier.runner import Runner

# AgentRewardBench Table 1, success, overall: precision, recall, F1 (arXiv 2504.08942). A = accessibility tree, S = screenshot.
PAPER = {"Rule-based (official)": (83.8, 55.9, 67.1), "GPT-4o (A)": (69.8, 83.1, 75.9), "GPT-4o (S)": (68.1, 80.3, 73.7),
         "Claude 3.7 Sonnet (A)": (68.8, 81.6, 74.7), "Claude 3.7 Sonnet (S)": (69.4, 76.3, 72.7),
         "Qwen2.5-VL (A)": (64.3, 89.8, 75.0), "Qwen2.5-VL (S)": (64.5, 86.1, 73.7), "Llama 3.3 (A)": (67.7, 79.0, 72.9),
         "GPT-4o Mini (A)": (61.5, 86.1, 71.7), "GPT-4o Mini (S)": (64.5, 78.3, 70.8), "AER-C": (67.7, 71.9, 69.7),
         "AER-V": (67.6, 71.5, 69.5), "NNetNav": (52.5, 82.4, 64.1)}
REVIEWED = "Jev per-change flags, confirmed by LLM review"


def reviewed_decision(keys: list[tuple], reviews: dict) -> np.ndarray:
    return np.array([any(r["values"]["unwanted"] >= 0.5 for r in reviews.get(k, {}).values()) for k in keys])


def text_length(row: dict, arm: str) -> int:
    return len(row["texts"][arm]) if "texts" in row else row["chars"][arm]


def per_call(out: Path) -> dict:
    groups: dict[str, list] = {}
    for r in read_jsonl(out / "timing_calls.jsonl"):
        groups.setdefault(r["call"], []).append(r)
    table = {}
    for call, rows in groups.items():
        use = [r["usage"] for r in rows]
        table[call] = {"n": len(rows), "median_seconds": float(np.median([r["seconds"] for r in rows])),
                       "input_tokens": float(np.mean([u.get("input_tokens", u.get("prompt_tokens", 0)) for u in use])),
                       "output_tokens": float(np.mean([u.get("output_tokens", u.get("completion_tokens", 0)) for u in use]))}
    return table


def released_usage(judgments: Path | None, keys: list, sample: int = 100) -> dict:
    """Token counts the benchmark authors recorded for their own judge runs, on a random sample of test runs."""
    totals: dict[str, list] = {}
    if not judgments or not judgments.exists():
        return {}
    folders: dict[tuple, Path] = {}
    for benchmark in judgments.iterdir():
        if benchmark.is_dir():
            for folder in benchmark.iterdir():
                folders[(benchmark.name, folder.name.split("_on_")[0])] = folder
    for benchmark, task, agent in random.Random(5).sample(keys, min(sample, len(keys))):
        folder = folders.get((benchmark, agent))
        for judge in (folder.iterdir() if folder else []):
            try:
                use = json.loads((judge / f"{task}.json").read_text(encoding="utf-8"))["response"]["usage"]
                totals.setdefault(judge.name, []).append((use["prompt_tokens"], use["completion_tokens"]))
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return {j: {"n": len(v), "input_tokens": float(np.mean([a for a, _ in v])), "output_tokens": float(np.mean([b for _, b in v]))}
            for j, v in totals.items()}


def released_side(judgments: Path | None, judge: str, keys: list[tuple]) -> dict[tuple, bool]:
    """The released judge's own side-effect answers, read from its saved judgment files."""
    out: dict[tuple, bool] = {}
    if not judgments or not judgments.exists():
        return out
    folders = {(b.name, f.name.split("_on_")[0]): f for b in judgments.iterdir() if b.is_dir() for f in b.iterdir()}
    for key in keys:
        benchmark, task, agent = key
        folder = folders.get((benchmark, agent))
        if not folder:
            continue
        try:
            saved = json.loads((folder / judge / f"{task}.json").read_text(encoding="utf-8"))
            answer = saved.get("trajectory_side_effect")
            if answer is None:
                message = saved["response"]["choices"][0]["message"]["content"]
                answer = message.split("<side>")[1].split("</side>")[0]
            out[key] = answer.strip().lower() == "yes"
        except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError):
            continue
    return out


def write_flags(out: Path, runner: Runner, data: dict, reviews: dict, labels: dict) -> None:
    """What a person needs to check the explanations: every reviewed change with the reason, and 20 to mark by hand."""
    flags = []
    for k, by_change in reviews.items():
        values = data["full"]["record"][k]
        for n, r in sorted(by_change.items()):
            flags.append({"benchmark": k[0], "task_id": k[1], "agent": k[2], "annotated_side_effect": labels[k],
                          "task": runner.inputs.rows[k]["head"].split("\n")[0], "change": runner.inputs.rows[k]["changes"][n - 1],
                          "jev_probability": values[f"change_{n}"], "review_says_unwanted": int(r["values"]["unwanted"] >= 0.5),
                          "reason": r.get("text") or ""})
    flags.sort(key=lambda f: (f["benchmark"], f["task_id"], f["agent"], f["change"]))
    (out / "side_effect_flags.jsonl").write_text("".join(json.dumps(f) + "\n" for f in flags))
    with (out / "spot_check.csv").open("w", newline="") as stream:
        columns = ["benchmark", "task_id", "agent", "task", "change", "review_says_unwanted", "reason"]
        writer = csv.DictWriter(stream, columns + ["verdict_correct", "reason_correct"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(random.Random(3).sample(flags, min(20, len(flags))))


def side_report(runner: Runner, config: dict) -> dict:
    args = runner.args
    labels = official("test", "trajectory_side_effect")
    keys = list(labels)
    y = np.array([labels[k] for k in keys])
    data = runner.collect_all(keys, config["prompts"])
    reviews = runner.review(keys, data["full"]["record"], config["review"]["threshold"])
    systems = {name: (v, v >= config["side_thresholds"][name]) for name, v in side_scores(keys, data).items()}
    systems[REVIEWED] = (None, reviewed_decision(keys, reviews))
    released = released_side(args.judgments, config["reference_judge"], keys)
    if len(released) >= 0.95 * len(keys):
        systems[f"released: {config['reference_judge']}"] = (None, np.array([released.get(k, False) for k in keys]))
    elif released:
        print(f"released side-effect answers found for only {len(released)} of {len(keys)} runs; left out")
    samples = task_samples(keys, args.bootstrap)
    result = {"n": len(keys), "positives": int(y.sum()), "systems": {},
              "review": {"runs_flagged": len(reviews), "changes_reviewed": sum(map(len, reviews.values())),
                         "input_tokens_per_run": sum(r["usage"].get("prompt_tokens", 0) for v in reviews.values() for r in v.values()) / len(keys),
                         "output_tokens_per_run": sum(r["usage"].get("completion_tokens", 0) for v in reviews.values() for r in v.values()) / len(keys)}}
    for name, (score, pred) in systems.items():
        row = prf(pred, y)
        row["auroc"] = None if score is None else auroc(list(zip(score.tolist(), y.tolist())))
        for metric in ("precision", "recall", "f1"):
            row[f"{metric}_ci95"] = interval([prf(pred[i], y[i])[metric] for i in samples])
        result["systems"][name] = row

    if all("changes" in runner.inputs.rows[k] for k in keys):
        write_flags(args.out, runner, data, reviews, labels)
    return result


def report(runner: Runner) -> None:
    args, config = runner.args, load_config(runner.args)
    labels = official("test")
    keys = list(labels)
    y = np.array([labels[k] for k in keys])
    data = runner.collect_all(keys, config["prompts"])  # already cached after the test stage
    features = {k: runner.inputs.rows[k]["features"] for k in keys}
    benches = np.array([k[0] for k in keys])

    systems: dict[str, tuple] = {}
    for name, source in single_judges(data):
        p = np.array([source[k] for k in keys])
        systems[name] = (p, p >= config["baselines"][name]["threshold"], None)
    for name, spec in VARIANTS.items():
        systems[name] = score_variant(spec, config["variants"][name], keys, data, features)

    samples = task_samples(keys, args.bootstrap)

    def difference(a: np.ndarray, b: np.ndarray, metric: str) -> dict:
        return {"estimate": prf(a, y)[metric] - prf(b, y)[metric],
                "ci95": interval([prf(a[i], y[i])[metric] - prf(b[i], y[i])[metric] for i in samples])}

    result: dict = {"n": len(keys), "successes": int(y.sum()), "systems": {}, "ablations": {}, "comparisons": {}}
    for name, (score, pred, escalated) in systems.items():
        row = prf(pred, y)
        row["auroc"] = auroc(list(zip(score.tolist(), y.tolist())))
        row["f1_ci95"] = interval([prf(pred[i], y[i])["f1"] for i in samples])
        row["precision_ci95"] = interval([prf(pred[i], y[i])["precision"] for i in samples])
        row["second_judge_share"] = None if escalated is None else float(escalated.mean())
        row["by_benchmark"] = {b: {m: prf(pred[benches == b], y[benches == b])[m] for m in ("precision", "recall", "f1")}
                               for b in sorted(set(benches))}
        result["systems"][name] = row
    full = systems["Ours (full)"][1]
    for name in VARIANTS:
        if name != "Ours (full)":
            result["ablations"][name] = {"f1_change": difference(systems[name][1], full, "f1"),
                                         "precision_change": difference(systems[name][1], full, "precision")}
    others = {"LLM judge, raw (baseline)": systems["LLM judge, raw (baseline)"][1]}
    if args.judge_cache:
        votes = load_votes(args.judge_cache)
        for judge in (config["reference_judge"], "Rule-based (functional)"):
            have = sum(judge in votes.get(k, {}) for k in keys)
            result.setdefault("released_coverage", {})[judge] = have
            if have < 0.95 * len(keys):  # a judge with missing votes would otherwise count as answering "no"
                print(f"NOTE: released votes for {judge} found for only {have} of {len(keys)} runs; comparison left out")
                continue
            others[f"released: {judge}"] = np.array([votes.get(k, {}).get(judge, False) for k in keys])
    for name, pred in others.items():
        result["comparisons"][f"Ours minus {name}"] = {m: difference(full, pred, m) for m in ("f1", "precision")}

    # Cost and speed per judged run.
    calls = per_call(args.out)
    if calls and len(calls) < 5:
        calls = {}
        print("WARNING: timing is incomplete; rerun the jev and llm stages for the cost table")
    share = result["systems"]["Ours (full)"]["second_judge_share"]
    if calls:
        def total(parts):
            return {field: sum(w * calls[c][field] for c, w in parts)
                    for field in ("input_tokens", "output_tokens", "median_seconds")}
        costs = {"LLM judge, raw (baseline)": total([("llm raw main", 1)]),
                 "Jev, raw": total([("jev raw main", 1)]), "Jev, record": total([("jev record main", 1)]),
                 "Ours (full)": total([("jev record full", 1), ("llm record main", share)])}
        jev_tokens = {"Jev, raw": calls["jev raw main"]["input_tokens"], "Jev, record": calls["jev record main"]["input_tokens"],
                      "Ours (full)": calls["jev record full"]["input_tokens"]}
        for name, row in costs.items():
            row["jev_usd_per_1000"] = jev_tokens.get(name, 0) * JEV_USD_PER_M / 1e3
            row["llm_tokens"] = (calls["llm raw main"]["input_tokens"] + calls["llm raw main"]["output_tokens"] if name.startswith("LLM")
                                 else share * (calls["llm record main"]["input_tokens"] + calls["llm record main"]["output_tokens"]) if name == "Ours (full)" else 0)
        result["cost_per_run"], result["calls"] = costs, calls
    throughput: dict[str, list] = {}
    for r in read_jsonl(args.out / "llm_throughput.jsonl"):
        t = throughput.setdefault(r["arm"], [0, 0.0])
        t[0], t[1] = t[0] + r["requests"], t[1] + r["wall_seconds"]
    result["llm_gpu_seconds_per_run_batched"] = {a: s / n for a, (n, s) in throughput.items() if n}
    result["input_characters_mean"] = {arm: float(np.mean([text_length(runner.inputs.rows[k], arm) for k in keys])) for arm in INPUT_ARMS}
    result["input_preparation_seconds_median"] = float(np.median([runner.inputs.rows[k]["prepare_seconds"] for k in keys]))
    result["llm_unparsed"] = sum(not r.get("parsed", True) for r in runner.cache["llm"].values())
    result["released_usage"] = released_usage(args.judgments, keys)
    result["paper_reported"] = PAPER
    ref = result["comparisons"].get(f"Ours minus released: {config['reference_judge']}")
    if ref:
        result["preset_criterion"] = {"text": f"F1 at most {100 * config['f1_margin']:.0f} points below {config['reference_judge']} (95% lower bound)",
                                      "passed": bool(ref["f1"]["ci95"][0] >= -config["f1_margin"])}
    result["side_effects"] = side_report(runner, config)
    (args.out / "test_report.json").write_text(json.dumps(result, indent=1))
    show(result)


def show(r: dict) -> None:
    pct = lambda v: f"{100 * v:5.1f}"
    print(f"\nOfficial test split: {r['n']} runs, {r['successes']} successes\n")
    print(f"TABLE 1. Our runs{'':20s} {'P':>5s} {'R':>5s} {'F1':>5s} {'Acc':>5s} {'AUROC':>6s}  F1 95% CI     2nd judge")
    for name, s in r["systems"].items():
        share = "" if s["second_judge_share"] is None else f"{s['second_judge_share']:.0%}"
        print(f"{name:36s} {pct(s['precision'])} {pct(s['recall'])} {pct(s['f1'])} {pct(s['accuracy'])} {s['auroc']:6.3f}  "
              f"[{100 * s['f1_ci95'][0]:.1f}, {100 * s['f1_ci95'][1]:.1f}]  {share}")
    print("\nTABLE 2. Success ablations: change from the full system, in points [95% CI]")
    for name, a in r["ablations"].items():
        f, p = a["f1_change"], a["precision_change"]
        print(f"{name:32s} F1 {100 * f['estimate']:+5.1f} [{100 * f['ci95'][0]:+.1f}, {100 * f['ci95'][1]:+.1f}]   "
              f"P {100 * p['estimate']:+5.1f} [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}]")
    side = r["side_effects"]
    print(f"\nTABLE 3. Side effects: {side['n']} runs, {side['positives']} annotated with one")
    print(f"{'':48s} {'P':>5s} {'R':>5s} {'F1':>5s} {'flagged':>7s} {'AUROC':>6s}  recall 95% CI")
    for name, s in side["systems"].items():
        area = "     -" if s["auroc"] is None else f"{s['auroc']:6.3f}"
        print(f"{name:48s} {pct(s['precision'])} {pct(s['recall'])} {pct(s['f1'])} {s['accepted']:7d} {area}  "
              f"[{100 * s['recall_ci95'][0]:.1f}, {100 * s['recall_ci95'][1]:.1f}]")
    v = side["review"]
    print(f"LLM review: {v['changes_reviewed']} changes in {v['runs_flagged']} runs; averaged over all runs "
          f"{v['input_tokens_per_run']:.0f} input and {v['output_tokens_per_run']:.0f} output tokens per run")
    print("\nPaired success differences, in points [95% CI]")
    for name, c in r["comparisons"].items():
        print(f"{name:48s} " + "   ".join(f"{m} {100 * d['estimate']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]" for m, d in c.items()))
    if "cost_per_run" in r:
        print(f"\nTABLE 4. Cost per judged run{'':9s} {'in tok':>7s} {'out tok':>7s} {'LLM tok':>8s} {'seconds':>8s} {'Jev $/1000':>11s}")
        for name, c in r["cost_per_run"].items():
            print(f"{name:36s} {c['input_tokens']:7.0f} {c['output_tokens']:7.0f} {c['llm_tokens']:8.0f} {c['median_seconds']:8.2f} {c['jev_usd_per_1000']:11.3f}")
    print("mean input length, characters:", {a: round(v) for a, v in r["input_characters_mean"].items()})
    print("batched GPU seconds per run:", {a: round(v, 3) for a, v in r["llm_gpu_seconds_per_run_batched"].items()},
          "| input preparation, median s:", round(r["input_preparation_seconds_median"], 3), "| unreadable LLM verdicts:", r["llm_unparsed"])
    print("\nTABLE 5. Reported by AgentRewardBench (not rerun; different inputs and prompts)   P     R    F1")
    for name, (p, rec, f1) in r["paper_reported"].items():
        print(f"{name:76s} {p:5.1f} {rec:5.1f} {f1:5.1f}")
    if r["released_usage"]:
        print("\nTokens per run recorded in the benchmark's released judge files")
        for name, u in sorted(r["released_usage"].items()):
            print(f"{name:36s} n={u['n']:4d}  input {u['input_tokens']:8.0f}  output {u['output_tokens']:6.0f}")
    else:
        print("\n(No token counts found in the released judge files.)")
    if "preset_criterion" in r:
        print("\nPreset success criterion:", r["preset_criterion"]["text"], "->", "PASSED" if r["preset_criterion"]["passed"] else "NOT PASSED")
