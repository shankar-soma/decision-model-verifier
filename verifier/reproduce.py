"""Reproduce the results by running the same commands we ran, in the same order."""
from __future__ import annotations

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import urlopen

from verifier import followup, folds, per_change
from verifier.data import ROOT, find_files, long_path, official, read_jsonl
from verifier.pipeline import fit
from verifier.report import report
from verifier.runner import Runner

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


STEPS = {"n": 0, "total": 0, "start": time.time()}
WHAT = {"released": "load the released judges' answers",
        "prepare": "build the model inputs from the benchmark (the slowest step; one run at a time)",
        "jev": "ask Jev (the paid step)",
        "llm": "Qwen answers, and which changes to review",
        "fit": "fit thresholds on development data",
        "per-change": "per-change side-effect questions",
        "report": "score the test split",
        "followup": "follow-up analyses",
        "folds": "50 random development splits",
        "graph-build": "build the dev graphs", "graph-fetch-build": "build graphs from fetched trajectories",
        "graph-ask": "ask Jev the graph questions", "graph-score": "freeze the graph verifier on dev",
        "graph-test": "score the graph verifier on test"}


def command(*words) -> None:
    """Run one stage exactly as if it were typed after `python -m verifier`."""
    from verifier.__main__ import main
    words = [str(w) for w in words]
    STEPS["n"] += 1
    minutes = (time.time() - STEPS["start"]) / 60
    print()
    print(f"=== step {STEPS['n']} of {STEPS['total']} ({minutes:.0f} min so far): {WHAT.get(words[0], words[0])} ===", flush=True)
    print(f"$ python -m verifier {' '.join(words)}", flush=True)
    main(words)


def check_requirements(args) -> None:
    """Fail before anything is downloaded or paid for."""
    if not os.environ.get("JEV_API"):
        raise SystemExit(f"JEV_API is not set. Put the line JEV_API=<your key> in {ROOT / '.env'}")
    if not args.saved_llm:
        try:
            urlopen(args.llm_url.rstrip("/") + "/models", timeout=10).close()
        except OSError:
            raise SystemExit(f"No Qwen server at {args.llm_url}. Start it with the vllm command in the README (needs a GPU), "
                             "or add --saved-llm to reuse our saved Qwen answers.") from None


def judgments_folder(data: Path) -> Path:
    """The released judges' answers (19,530 files, 3.7 GB). Files already there are not downloaded again."""
    from huggingface_hub import snapshot_download
    print(f"fetching the benchmark's judgment files into {data} (see DATA_TERMS.md)", flush=True)
    snapshot_download("McGill-NLP/agent-reward-bench", repo_type="dataset", local_dir=str(long_path(data)),
                      allow_patterns=["judgments/*"])
    return data / "judgments"


def seed_saved_llm(results: Path, out: Path, change_out: Path) -> None:
    """Our Qwen answers, matched to the rebuilt requests by an id of the exact text sent."""
    change_out.mkdir(parents=True, exist_ok=True)
    for source, target in [(results / "main" / n, out / n) for n in
                           ("llm_responses.jsonl", "prompt_llm.json", "llm_throughput.jsonl")] + [
                          (results / "per_change" / "llm_responses.jsonl", change_out / "llm_responses.jsonl")]:
        if not target.exists():
            shutil.copy(source, target)
    timing = out / "timing_calls.jsonl"
    if not timing.exists():
        rows = [r for r in read_jsonl(results / "main" / "timing_calls.jsonl") if r["call"].startswith("llm")]
        timing.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def main_pipeline(args) -> None:
    out, change_out = args.out, args.out / "per_change"
    out.mkdir(parents=True, exist_ok=True)
    if args.saved_llm:
        seed_saved_llm(args.results, out, change_out)
    local = ["--cleaned", args.data / "cleaned"] if (args.data / "cleaned").exists() else []
    model = ["--llm-model", args.llm_model, "--llm-url", args.llm_url, "--llm-workers", args.llm_workers,
             "--bootstrap", args.bootstrap, "--timing-n", args.timing_n] + (["--saved-llm"] if args.saved_llm else [])
    released = []
    if args.judges:
        judgments = judgments_folder(args.data)
        command("released", "--judgments", judgments, "--out", out / "released")
        released = ["--judge-cache", out / "released", "--judgments", judgments]
    command("prepare", *local, "--stream", "--scratch", args.scratch, "--out", out, *model)
    command("jev", "--out", out, "--jev-budget", args.jev_budget, *model)
    command("llm", "--out", out, *model)
    command("fit", "--out", out, *model)
    command("per-change", "--out", out, "--per-change-out", change_out, *model)
    command("report", "--out", out, *released, *model)
    command("followup", "--out", out, *released, *model)
    command("folds", "--out", out, *model)


def graph_pipeline(args) -> None:
    from verifier.graph import check_hashes
    out = args.out / "graph"
    out.mkdir(parents=True, exist_ok=True)
    committed = ROOT / "outputs" / "graph"
    if not (out / "requirements.jsonl").exists():
        shutil.copy(committed / "requirements.jsonl", out / "requirements.jsonl")
    if not (out / "embeddings.jsonl").exists():
        with gzip.open(committed / "embeddings.jsonl.gz", "rb") as source, (out / "embeddings.jsonl").open("wb") as target:
            shutil.copyfileobj(source, target)
    check_hashes.OUT = out
    STEPS["total"] += 4 + sum(not (out / f"graphs_{split}.jsonl").exists() for split in ("dev", "test"))
    expected = json.loads((committed / "graph_hashes.json").read_text(encoding="utf-8"))
    for split in ("dev", "test"):
        if not (out / f"graphs_{split}.jsonl").exists() or not check_hashes.check(split, expected[split]):
            cleaned = args.data / "cleaned"
            if cleaned.exists() and set(official(split)) <= set(find_files(cleaned)):
                command("graph-build", "--split", split, "--cleaned", cleaned, "--out", out)
            else:
                command("graph-fetch-build", "--split", split, "--out", out, "--scratch", args.scratch)
            if not check_hashes.check(split, expected[split]):
                raise SystemExit(f"the rebuilt {split} graphs differ from the ones our results used")
    for split in ("dev", "test"):
        command("graph-ask", "--split", split, "--out", out, "--jev-budget", args.graph_budget)
    command("graph-score", "--split", "dev", "--out", out)
    if not (out / "test_report_graph.json").exists():
        command("graph-test", "--out", out, "--bootstrap", args.bootstrap)


def side_by_side(results: Path, out: Path, change_out: Path, graph_out: Path | None = None) -> None:
    """Headline test numbers: ours (committed) next to this run's. No verdict: the reader compares."""
    def table(title, ours, yours):
        print(f"\n{title:48s}   ours F1  AUROC     this run F1  AUROC")
        for name, row in ours.items():
            if name in yours:
                a, b = row, yours[name]
                cell = lambda r: f"{100 * r['f1']:6.1f}  {r['auroc']:.3f}" if r.get("auroc") is not None else f"{100 * r['f1']:6.1f}    -  "
                print(f"{name.strip()[:48]:48s}   {cell(a)}        {cell(b)}")

    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    table("success, official test", load(results / "main" / "test_report.json")["systems"],
          load(out / "test_report.json")["systems"])
    table("side effects, official test", load(results / "per_change" / "qwen_per_change.json")["detectors"],
          load(change_out / "qwen_per_change.json")["detectors"])
    graph = graph_out / "test_report_graph.json" if graph_out else None
    if graph and graph.exists():
        ours, yours = load(ROOT / "outputs" / "graph" / "test_report_graph.json"), load(graph)
        for label, entry in ours["labels"].items():
            table(f"graph verifier, {label}", entry["variants"], yours["labels"][label]["variants"])


def run(args) -> None:
    if args.replay:
        return replay(args)
    check_requirements(args)
    STEPS.update(n=0, total=8 + int(args.judges), start=time.time())
    print(f"This run has {STEPS['total']} steps. Every answer is saved as it arrives, so if it stops (Ctrl-C, a lost connection),")
    print("run the same command again and it continues where it left off without paying for an answer twice.")
    print("The slowest step is the first: the benchmark is read one run at a time (about 10 runs a minute), so")
    print("expect more than an hour there. A bar shows the rate and the time left when you run it in a terminal.")
    main_pipeline(args)
    if args.graph:
        graph_pipeline(args)
    side_by_side(args.results, args.out, args.out / "per_change", args.out / "graph")
    print(f"\nDone in {(time.time() - STEPS['start']) / 60:.0f} min. Every request, answer and report of this run is in {args.out}")


def replay(args) -> None:
    """Recompute thresholds and reports from our saved answers and print them next to ours (--check: require equality)."""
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
        args.judge_cache = args.results / "released"
    options = argparse.Namespace(**{**vars(args), "out": work, "per_change_out": change_work, "offline": True,
                                    "cleaned": None, "refit": True})
    for title, step in (("1. thresholds and combiner, from dev labels", lambda: fit(Runner(options))),
                        ("2. test report: success, ablations, cost, side effects", lambda: report(Runner(options))),
                        ("3. follow-up analyses", lambda: followup.run(options)),
                        ("4. per-change questions, Jev and LLM", lambda: per_change.run(options)),
                        ("5. full system over 50 random dev splits", lambda: folds.run(options))):
        print(f"\n===== {title} =====")
        step()

    print("\n===== test results: ours (saved) next to the rebuild =====")
    side_by_side(args.results, work, change_work)
    if args.check:
        print("\n===== strict comparison with the published results =====")
        released = args.judge_cache is not None
        ok = [compare(main_results / "config.json", work / "config.json", 1e-3, released),
              compare(main_results / "test_report.json", work / "test_report.json", 1e-3, released),
              compare(main_results / "followup.json", work / "followup.json", 2e-3, released),
              compare(change_results / "qwen_per_change.json", change_work / "qwen_per_change.json", 1e-6, released),
              compare(main_results / "folds.json", work / "folds.json", 2e-3, released)]
        print("\nRESULT:", "every rebuilt value matches." if all(ok) else "FAILED: some values differ or are missing, see above.")
        if not all(ok):
            print("Rebuilt files are in", args.out)
            raise SystemExit(1)
    print("Rebuilt files are in", args.out)
