from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from verifier.data import official
from verifier.metrics import auroc, best_threshold, interval, prf, task_samples
from verifier.pipeline import load_config
from verifier.runner import Runner, worst_change


def run(args) -> None:
    config = load_config(args)
    out_dir: Path = args.per_change_out
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.jsonl", "runs.jsonl"):
        if (args.out / name).exists() and not (out_dir / name).exists():
            shutil.copy(args.out / name, out_dir / name)
    base = Runner(args)
    llm = Runner(argparse.Namespace(**{**vars(args), "out": out_dir}))
    labels = {split: official(split, "trajectory_side_effect") for split in ("dev", "test")}
    for split in labels:
        base.inputs.load(list(labels[split]))
        llm.inputs.load(list(labels[split]))
    count = lambda k: len(llm.inputs.rows[k]["changes"]) if "changes" in llm.inputs.rows[k] else llm.inputs.rows[k]["n_changes"]
    prompt = config["prompts"]["llm"]

    # One request per listed change, and one whole-run question on the record.
    for split, lab in labels.items():
        for n in range(1, max((count(k) for k in lab), default=0) + 1):
            llm.collect("llm", [k for k in lab if count(k) >= n], "record", f"change{n}", prompt)
        llm.collect("llm", list(lab), "record", "side", prompt)

    def saved(runner, kind, k, arm, qset):
        row = runner.cached(kind, runner.job(kind, k, arm, qset, config["prompts"][kind]))
        if row is None:
            raise SystemExit(f"missing saved {kind} {arm} {qset} answer; nothing was requested")
        return row

    def detectors(split):
        keys = list(labels[split])
        out, usage, bad = {}, {}, {}
        # Jev: one request per run carries the success, checklist, whole-run and per-change questions
        full = {arm: [saved(base, "jev", k, arm, "full") for k in keys] for arm in ("raw", "record")}
        out["Jev per change, record"] = [worst_change(r["values"]) for r in full["record"]]
        out["Jev whole run, record"] = [r["values"]["side_effect"] for r in full["record"]]
        out["Jev whole run, raw"] = [r["values"]["side_effect"] for r in full["raw"]]
        for name, arm in (("Jev per change, record", "record"), ("Jev whole run, record", "record"), ("Jev whole run, raw", "raw")):
            usage[name] = [(r.get("usage") or {}).get("input_tokens", 0) for r in full[arm]]
        groups = {
            "Qwen per change, record": [[saved(llm, "llm", k, "record", f"change{n}") for n in range(1, count(k) + 1)] for k in keys],
            "Qwen whole run, raw": [[saved(base, "llm", k, "raw", "side")] for k in keys],
            "Qwen whole run, record": [[saved(llm, "llm", k, "record", "side")] for k in keys],
        }
        for name, rows in groups.items():
            out[name] = [max((next(iter(r["values"].values())) for r in rs), default=0.0) for rs in rows]
            usage[name] = [sum((r.get("usage") or {}).get("prompt_tokens", 0) + (r.get("usage") or {}).get("completion_tokens", 0)
                               for r in rs) for rs in rows]
            bad[name] = sum(not r.get("parsed", True) for rs in rows for r in rs)
        y = np.array([labels[split][k] for k in keys])
        return keys, y, {n: np.array(v, dtype=float) for n, v in out.items()}, usage, bad

    _, dev_y, dev_scores, _, _ = detectors("dev")
    cuts = {name: best_threshold(v, dev_y) for name, v in dev_scores.items()}
    keys, y, scores, usage, bad = detectors("test")
    pred = {name: v >= cuts[name] for name, v in scores.items()}
    samples = task_samples(keys, args.bootstrap)
    area = lambda s, i: auroc(list(zip(s[i], y[i])))

    lines, result = [], {"detectors": {}, "paired": {}}

    def say(text=""):
        print(text)
        lines.append(text)

    every = np.arange(len(y))
    say(f"\nSide effects, official test: {len(y)} runs, {int(y.sum())} positives. Thresholds from dev ({int(dev_y.sum())} positives).")
    say(f'{"":28s}     P     R    F1  flagged  AUROC  tokens/run  unreadable')
    for name in scores:
        row = prf(pred[name], y)
        row.update(auroc=area(scores[name], every), tokens=float(np.mean(usage[name])), unreadable=bad.get(name, 0))
        result["detectors"][name] = row
        say(f'{name:28s} {100 * row["precision"]:5.1f} {100 * row["recall"]:5.1f} {100 * row["f1"]:5.1f} {row["accepted"]:7d} '
            f'{row["auroc"]:6.3f} {row["tokens"]:11.0f} {row["unreadable"]:10d}')
    say("Jev tokens are input tokens of its one combined request, which also carries the success and checklist questions.")
    say("Qwen tokens are input plus output, summed over its requests.")

    say("\nPaired differences, first minus second [95% CI, task-clustered]")
    for a, b in (("Jev per change, record", "Qwen per change, record"), ("Qwen per change, record", "Qwen whole run, raw"),
                 ("Qwen per change, record", "Qwen whole run, record"), ("Jev per change, record", "Jev whole run, record")):
        row = {}
        for metric in ("f1", "recall", "precision"):
            row[metric] = (prf(pred[a], y)[metric] - prf(pred[b], y)[metric],
                           interval([prf(pred[a][i], y[i])[metric] - prf(pred[b][i], y[i])[metric] for i in samples]))
        row["auroc"] = (area(scores[a], every) - area(scores[b], every),
                        interval([area(scores[a], i) - area(scores[b], i) for i in samples]))
        result["paired"][f"{a} - {b}"] = row
        say(f"  {a}  -  {b}")
        say("      " + "   ".join(f"{m} {100 * row[m][0]:+.1f} [{100 * row[m][1][0]:+.1f}, {100 * row[m][1][1]:+.1f}]"
                                  for m in ("f1", "recall", "precision")))
        say(f'      AUROC {row["auroc"][0]:+.3f} [{row["auroc"][1][0]:+.3f}, {row["auroc"][1][1]:+.3f}]')

    with_changes = np.array([count(k) > 0 for k in keys])
    say(f"\nRuns with no listed change: {int((~with_changes).sum())} of {len(y)}, including {int(y[~with_changes].sum())} "
        "annotated side effects that neither per-change detector can score.")
    asked = sum(count(k) for k in keys)
    say(f"Changes asked about on test: {asked} ({asked / len(keys):.2f} per run)")

    (out_dir / "qwen_per_change.txt").write_text("\n".join(lines))
    (out_dir / "qwen_per_change.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"\nSaved qwen_per_change.txt and .json in {out_dir}")
