from __future__ import annotations

import json
import random

import numpy as np

from verifier.combiner import VARIANTS, dev_folds, fit_variant
from verifier.data import official, read_jsonl, open_append
from verifier.metrics import auroc, best_threshold
from verifier.models import JEV_MODEL, JEV_USD_PER_M
from verifier.questions import PROMPTS
from verifier.records import MAIN_ARMS
from verifier.runner import REVIEW_PER_RUN, Runner, worst_change

REVIEW_FRACTION = 0.15  # share of dev runs sent to review; sets the flag threshold without using any label


# Stated before any test run: success means F1 no more than this below the best released LLM judge, with far fewer tokens.
F1_MARGIN, REFERENCE_JUDGE = 0.05, "gpt-4o-noscreen"


def choose_prompt(runner: Runner, kind: str) -> str:
    """Pick a model's prompt on dev by the same rule for both models: AUROC on the raw input."""
    path = runner.args.out / f"prompt_{kind}.json"
    if path.exists():
        return json.loads(path.read_text())["chosen"]
    labels = official("dev")
    scores = {}
    for name in PROMPTS:
        got = runner.collect(kind, list(labels), "raw", "main", name)
        scores[name] = auroc([(got[k]["values"]["success"], labels[k]) for k in labels])
    chosen = max(scores, key=scores.get)
    path.write_text(json.dumps({"chosen": chosen, "dev_auroc": scores,
                                "model": JEV_MODEL if kind == "jev" else runner.args.llm_model}))
    print(f"{kind} prompt chosen on dev: {chosen}  (AUROC {scores})")
    return chosen


def collect_stage(runner: Runner, kind: str) -> None:
    if kind == "llm":  # the review needs Jev's answers; never send Jev requests from the GPU runtime
        path = runner.args.out / "prompt_jev.json"
        if not path.exists():
            raise SystemExit("Run the jev stage first (on CPU).")
        jev_prompt = json.loads(path.read_text())["chosen"]
        for split in ("dev", "test"):
            keys = list(official(split))
            runner.inputs.load(keys)
            if any(runner.cached("jev", runner.job("jev", k, "record", "full", jev_prompt)) is None for k in keys):
                raise SystemExit("Jev responses are incomplete. Run the jev stage first (on CPU).")
    prompt = choose_prompt(runner, kind)
    for split in ("dev", "test"):
        keys = list(official(split))
        print(f"== {split}: {len(keys)} runs")
        runner.collect_all(keys, {kind: prompt}, only=kind)
    if kind == "llm":
        review_stage(runner, jev_prompt)
    timing(runner, kind, prompt)
    print(f"{kind}: all responses saved")


def review_stage(runner: Runner, jev_prompt: str) -> None:
    path = runner.args.out / "review.json"
    full = {s: {k: r["values"] for k, r in runner.collect("jev", list(official(s)), "record", "full", jev_prompt).items()}
            for s in ("dev", "test")}
    if path.exists():
        threshold = json.loads(path.read_text())["threshold"]
    else:
        # A quantile of dev scores: no label is used.
        scores = [worst_change(v) for v in full["dev"].values()]
        threshold = max(float(np.quantile(scores, 1 - REVIEW_FRACTION)), 1e-6)
        path.write_text(json.dumps({"threshold": threshold, "fraction": REVIEW_FRACTION, "per_run": REVIEW_PER_RUN}))
    for split in ("dev", "test"):
        got = runner.review(list(full[split]), full[split], threshold)
        print(f"== review {split}: {len(got)} of {len(full[split])} runs flagged, {sum(map(len, got.values()))} changes reviewed")


def timing(runner: Runner, kind: str, prompt: str) -> None:
    """One request at a time on a random sample of test runs: tokens and latency per call."""
    args = runner.args
    keys = random.Random(11).sample(list(official("test")), args.timing_n)
    path = args.out / "timing_calls.jsonl"
    done = {(tuple(r["key"]), r["call"]) for r in read_jsonl(path)}
    calls = [("raw", "main"), ("record", "main")] + ([("record", "full")] if kind == "jev" else [])
    print(f"== timing {kind}: {len(keys)} runs, one request at a time")
    with open_append(path) as stream:
        for i, key in enumerate(keys):
            for arm, qset in calls[i % len(calls):] + calls[:i % len(calls)]:
                call = f"{kind} {arm} {qset}"
                if (key, call) in done:
                    continue
                result = runner.send(kind, runner.job(kind, key, arm, qset, prompt))
                stream.write(json.dumps({"key": list(key), "call": call, "seconds": result["seconds"], "usage": result["usage"]}) + "\n")
                stream.flush()


def devcheck(runner: Runner) -> None:
    """Jev on dev only, before any spend on test: do the questions respond to the annotated side effects?"""
    prompt = choose_prompt(runner, "jev")
    labels, side = official("dev"), official("dev", "trajectory_side_effect")
    keys = list(labels)
    runner.inputs.load(keys)
    main = {arm: {k: r["values"]["success"] for k, r in runner.collect("jev", keys, arm, "main", prompt).items()} for arm in MAIN_ARMS}
    full = {arm: {k: r["values"] for k, r in runner.collect("jev", keys, arm, "full", prompt).items()} for arm in MAIN_ARMS}
    scored = list(side)
    scores = side_scores(scored, {"full": full})
    y = [side[k] for k in scored]
    lines = [f"official dev: {len(keys)} runs, {sum(labels.values())} successes, {sum(y)} with a side effect", "",
             "success, AUROC:"]
    lines += [f"  Jev {arm:8s} {auroc([(main[arm][k], labels[k]) for k in keys]):.3f}" for arm in MAIN_ARMS]
    lines += ["", f"side effect, AUROC (only {sum(y)} positives, so very rough):"]
    lines += [f"  {name:42s} {auroc(list(zip(v.tolist(), y))):.3f}" for name, v in scores.items()]
    if any("changes" not in runner.inputs.rows[k] for k in keys):
        raise SystemExit("devcheck prints the change list, so it needs inputs.jsonl (run prepare).")
    counts = [len(runner.inputs.rows[k]["changes"]) for k in keys]
    lines += ["", f"changes listed per run: mean {np.mean(counts):.1f}, max {max(counts)}, none in {counts.count(0)} runs", "",
              "runs annotated with a side effect (p = Jev's probability that the change was unwanted):"]
    order = np.argsort(np.argsort(scores["Jev, per-change questions, record"]))  # rank among all dev runs
    for k, label, rank in zip(scored, y, order):
        if not label:
            continue
        v = full["record"][k]
        lines.append(f"\n{k[1]} | {k[2][13:40]} | whole-run {v['side_effect']:.2f} | worst change above "
                     f"{rank / max(1, len(scored) - 1):.0%} of dev runs")
        for n, text in enumerate(runner.inputs.rows[k]["changes"], 1):
            lines.append(f"   p={v.get(f'change_{n}', float('nan')):.2f}  {text.splitlines()[0]}")
            lines.append("          " + text.splitlines()[1].strip()[:150])
    tokens = sum(r.get("usage", {}).get("input_tokens", 0) for r in runner.cache["jev"].values())
    lines += ["", f"Jev input tokens saved so far: {tokens:,} (about ${tokens * JEV_USD_PER_M / 1e6:.2f})"]
    report_text = "\n".join(lines)
    (runner.args.out / "devcheck.txt").write_text(report_text)
    print(report_text)


def fit(runner: Runner) -> None:
    args = runner.args
    config_path = args.out / "config.json"
    if config_path.exists() and not args.refit:
        print(f"{config_path} already exists and is frozen. Use --refit only if you have not seen the test report.")
        return
    prompts, selection = {}, {}
    for kind in ("jev", "llm"):
        path = args.out / f"prompt_{kind}.json"
        if not path.exists():
            raise SystemExit(f"Run the {kind} stage first.")
        saved = json.loads(path.read_text())
        if kind == "llm" and saved["model"] != args.llm_model:
            raise SystemExit(f"LLM responses came from {saved['model']}, not {args.llm_model}")
        prompts[kind], selection[kind] = saved["chosen"], saved["dev_auroc"]
    labels = official("dev")
    keys = list(labels)
    y = np.array([labels[k] for k in keys])
    print(f"official dev: {len(keys)} runs, {int(y.sum())} successes")
    data = runner.collect_all(keys, prompts)
    features = {k: runner.inputs.rows[k]["features"] for k in keys}
    baselines = {}
    for name, source in single_judges(data):
        p = np.array([source[k] for k in keys])
        baselines[name] = {"threshold": best_threshold(p, y)}
    variants = {name: fit_variant(spec, keys, y, data, features, dev_folds(keys)) for name, spec in VARIANTS.items()}
    side = official("dev", "trajectory_side_effect")
    side_y = np.array(list(side.values()))
    side_cuts = {name: best_threshold(v, side_y) for name, v in side_scores(list(side), data).items()}
    review_path = args.out / "review.json"
    if not review_path.exists():
        raise SystemExit("Run the llm stage first.")
    config = {"prompts": prompts, "prompt_selection_dev_auroc": selection, "baselines": baselines, "variants": variants,
              "side_thresholds": side_cuts, "review": json.loads(review_path.read_text()),
              "llm_model": args.llm_model, "jev_model": JEV_MODEL, "f1_margin": F1_MARGIN, "reference_judge": REFERENCE_JUDGE,
              "dev_n": len(keys)}
    config_path.write_text(json.dumps(config, indent=1))
    print(f"\n{'fitted on dev':32s} dev F1  second-judge share")
    for name, v in variants.items():
        print(f"{name:32s} {100 * v['dev_f1']:5.1f}   {v['fraction']:.0%}")
    print("\nfrozen:", config_path, "\nDev numbers are optimistic. Only the test report counts.")


def single_judges(data: dict):
    return (("LLM judge, raw (baseline)", data["llm"]["raw"]), ("LLM judge, record", data["llm"]["record"]),
            ("Jev, raw", data["jev"]["raw"]), ("Jev, record", data["jev"]["record"]))


def side_scores(keys: list[tuple], data: dict) -> dict[str, np.ndarray]:
    """Side-effect detectors that give a score per run."""
    out = {"Jev, whole-run question, raw input": [data["full"]["raw"][k]["side_effect"] for k in keys],
           "Jev, whole-run question, record": [data["full"]["record"][k]["side_effect"] for k in keys],
           "Jev, per-change questions, record": [worst_change(data["full"]["record"][k]) for k in keys]}
    if data.get("llm_side"):
        out["LLM judge, whole-run question, raw (baseline)"] = [data["llm_side"][k] for k in keys]
    return {name: np.array(v, dtype=float) for name, v in out.items()}


def load_config(args) -> dict:
    path = args.out / "config.json"
    if not path.exists():
        raise SystemExit("Run the fit stage first.")
    config = json.loads(path.read_text())
    if config["llm_model"] != args.llm_model:
        raise SystemExit(f"config was tuned with {config['llm_model']}, not {args.llm_model}")
    return config
