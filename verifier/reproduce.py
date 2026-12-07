from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from verifier import followup, folds, per_change
from verifier.pipeline import fit
from verifier.report import report
from verifier.runner import Runner

# Copied into the work folder. config.json, test_report.json and the other results are computed again.
SAVED = ("runs.jsonl", "jev_responses.jsonl", "llm_responses.jsonl", "llm_throughput.jsonl", "timing_calls.jsonl",
         "prompt_jev.json", "prompt_llm.json", "review.json")


def differences(published, rebuilt, tolerance: float, path: str = "") -> tuple[int, list[str], list[str]]:
    """(numbers compared, mismatches, published entries that were not rebuilt)."""
    if isinstance(published, dict) and isinstance(rebuilt, dict):
        count, wrong, absent = 0, [], []
        for key, value in published.items():
            if key not in rebuilt:
                absent.append(f"{path}/{key}")
                continue
            c, w, a = differences(value, rebuilt[key], tolerance, f"{path}/{key}")
            count, wrong, absent = count + c, wrong + w, absent + a
        return count, wrong, absent
    if isinstance(published, list) and isinstance(rebuilt, list) and len(published) == len(rebuilt):
        results = [differences(p, r, tolerance, f"{path}[{i}]") for i, (p, r) in enumerate(zip(published, rebuilt))]
        return sum(r[0] for r in results), [x for r in results for x in r[1]], [x for r in results for x in r[2]]
    if isinstance(published, (int, float)) and isinstance(rebuilt, (int, float)):
        return 1, [] if abs(published - rebuilt) <= tolerance else [f"{path}: published {published}, rebuilt {rebuilt}"], []
    return 1, [] if published == rebuilt else [f"{path}: published {published!r}, rebuilt {rebuilt!r}"], []


# Published entries that only the released judge files can rebuild. They may be missing from a rebuild
# when no --judge-cache is given; every other published entry must be rebuilt.
RELEASED_ONLY = ("released", "/preset_criterion")


def compare(published: Path, rebuilt: Path, tolerance: float, released_available: bool) -> bool:
    count, wrong, absent = differences(json.loads(published.read_text()), json.loads(rebuilt.read_text()), tolerance)
    allowed = [] if released_available else [a for a in absent if any(word in a for word in RELEASED_ONLY)]
    missing = [a for a in absent if a not in allowed]
    print(f"{published.name:24s} {count:5d} values compared, {len(wrong):3d} differ, {len(missing):3d} missing, "
          f"{len(allowed):3d} skipped (need the released judge files)")
    for line in wrong[:8]:
        print("    differs:", line)
    for line in missing[:8]:
        print("    missing from the rebuild:", line)
    if count == 0:
        print("    nothing was compared")
    return count > 0 and not wrong and not missing


def run(args) -> None:
    main_results, change_results = args.results / "main", args.results / "per_change"
    work, change_work = args.out / "main", args.out / "per_change"
    if work.exists():
        raise SystemExit(f"{work} already exists. Choose a new --out folder.")
    work.mkdir(parents=True)
    change_work.mkdir(parents=True)
    for name in SAVED:
        shutil.copy(main_results / name, work / name)
    shutil.copy(work / "runs.jsonl", change_work / "runs.jsonl")
    shutil.copy(change_results / "llm_responses.jsonl", change_work / "llm_responses.jsonl")

    if args.judge_cache is None and (args.results / "released" / "judge_predictions_v1.jsonl").exists():
        args.judge_cache = args.results / "released"  # adds the released-judge comparisons
    options = argparse.Namespace(**{**vars(args), "out": work, "per_change_out": change_work, "offline": True,
                                    "cleaned": None, "refit": True})
    for title, step in (("1. thresholds and combiner, from dev labels", lambda: fit(Runner(options))),
                        ("2. test report: success, ablations, cost, side effects", lambda: report(Runner(options))),
                        ("3. follow-up analyses", lambda: followup.run(options)),
                        ("4. per-change questions, Jev and LLM", lambda: per_change.run(options)),
                        ("5. full system over 50 random dev splits", lambda: folds.run(options))):
        print(f"\n===== {title} =====")
        step()

    print("\n===== comparison with the published results =====")
    # The logistic fit can differ in the last digits between scikit-learn versions.
    released = args.judge_cache is not None
    ok = [compare(main_results / "config.json", work / "config.json", 1e-3, released),
          compare(main_results / "test_report.json", work / "test_report.json", 1e-3, released),
          compare(main_results / "followup.json", work / "followup.json", 2e-3, released),
          compare(change_results / "qwen_per_change.json", change_work / "qwen_per_change.json", 1e-6, released),
          compare(main_results / "folds.json", work / "folds.json", 2e-3, released)]
    print("\nRESULT:", "every rebuilt value matches." if all(ok) else "FAILED: some values differ or are missing, see above.")
    print("Rebuilt files are in", args.out)
    if not all(ok):
        raise SystemExit(1)
