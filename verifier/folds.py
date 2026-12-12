from __future__ import annotations

import json

import numpy as np

from verifier.combiner import VARIANTS, dev_folds, fit_variant, score_variant
from verifier.data import official
from verifier.followup import load
from verifier.metrics import prf
from verifier.pipeline import load_config
from verifier.runner import Runner

SEEDS = 50


def run(args) -> None:
    runner, config = Runner(args), load_config(args)
    dev_labels, test_labels = official("dev"), official("test")
    dev_keys, keys = list(dev_labels), list(test_labels)
    dev_y = np.array([dev_labels[k] for k in dev_keys])
    y = np.array([test_labels[k] for k in keys])
    dev, test = load(runner, config, dev_keys), load(runner, config, keys)
    features = {k: runner.inputs.rows[k]["features"] for k in dev_keys + keys}
    jev = np.array([test["jev"]["record"][k] for k in keys])
    alone = prf(jev >= config["baselines"]["Jev, record"]["threshold"], y)

    table: dict[str, list] = {name: [] for name in VARIANTS}
    for seed in range(SEEDS):
        folds = dev_folds(dev_keys, seed)
        for name, spec in VARIANTS.items():
            fitted = fit_variant(spec, dev_keys, dev_y, dev, features, folds)
            _, pred, escalated = score_variant(spec, fitted, keys, test, features)
            table[name].append({**prf(pred, y), "second_judge_test_share": float(escalated.mean())})
        if (seed + 1) % 10 == 0:
            print(f"  {seed + 1}/{SEEDS} splits")

    full_f1 = np.array([r["f1"] for r in table["Ours (full)"]])
    full_precision = np.array([r["precision"] for r in table["Ours (full)"]])
    result = {"seeds": SEEDS, "jev_record_alone": {m: alone[m] for m in ("precision", "recall", "f1")}, "variants": {}}
    lines = [f"Test results over {SEEDS} random dev splits. Jev on the record alone: F1 {100 * alone['f1']:.1f}, "
             f"precision {100 * alone['precision']:.1f}.", "",
             f"{'variant':30s} {'reported':>8s} {'median':>7s} {'min':>6s} {'max':>6s}   change vs full, median [min, max]"]
    reported = json.loads((args.out / "test_report.json").read_text())["systems"]
    for name, rows in table.items():
        f1 = np.array([r["f1"] for r in rows])
        precision = np.array([r["precision"] for r in rows])
        entry = {"reported_f1": reported[name]["f1"], "f1_median": float(np.median(f1)),
                 "f1_min": float(f1.min()), "f1_max": float(f1.max()), "precision_median": float(np.median(precision)),
                 "f1_by_split": [float(v) for v in f1],
                 "second_judge_test_share_by_split": [r["second_judge_test_share"] for r in rows]}
        extra = ""
        if name != "Ours (full)":
            for metric, values, base in (("f1", f1, full_f1), ("precision", precision, full_precision)):
                change = values - base
                entry[f"{metric}_change"] = {"median": float(np.median(change)), "min": float(change.min()),
                                             "max": float(change.max()), "share_above_zero": float((change > 0).mean())}
            d = entry["f1_change"]
            extra = f"   F1 {100 * d['median']:+.1f} [{100 * d['min']:+.1f}, {100 * d['max']:+.1f}]"
        result["variants"][name] = entry
        lines.append(f"{name:30s} {100 * entry['reported_f1']:8.1f} {100 * entry['f1_median']:7.1f} "
                     f"{100 * entry['f1_min']:6.1f} {100 * entry['f1_max']:6.1f}{extra}")
    result["full_beats_jev_alone_share"] = float((full_f1 > alone["f1"]).mean())
    lines += ["", f"Full system F1 above Jev alone in {result['full_beats_jev_alone_share']:.0%} of splits."]
    shares = result["variants"]["Ours (full)"]["second_judge_test_share_by_split"]
    lines.append(f"Full system sends test runs to the second judge in {sum(s > 0 for s in shares)} of {SEEDS} splits, "
                 f"at most {max(shares):.0%} of the runs.")
    for name, entry in result["variants"].items():
        if name != "Ours (full)":
            lines.append(f"{name:30s} F1 above full in {entry['f1_change']['share_above_zero']:4.0%} of splits, "
                         f"precision above full in {entry['precision_change']['share_above_zero']:4.0%}")
    print("\n".join(lines))
    (args.out / "folds.txt").write_text("\n".join(lines))
    (args.out / "folds.json").write_text(json.dumps(result, indent=1))
    print(f"\nSaved folds.txt and folds.json in {args.out}")
