"""Run every analysis that can be rebuilt from the files in this repository, in a copy under outputs/."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COPY = ["verifier", "scripts", "code", "data", "results", "outputs/graph"]


def module(name: str, *args: str) -> list[str]:
    return ["-m", name, *args]


def graph(name: str) -> list[str]:
    return module(f"verifier.graph.{name}")


def out(*names: str) -> list[str]:
    return [f"outputs/graph/{n}" for n in names]


PART_A = [
    ("main report, ablations, folds", module("verifier", "reproduce", "--replay"), []),
    ("independent re-implementation", ["code/replication/replicate_headline.py"], []),
    ("calibration", ["scripts/calibration.py"], ["results/calibration.json", "results/calibration.txt"]),
    ("review band", ["scripts/review_band.py"], ["results/review_band.json", "results/review_band.txt"]),
    ("record controls", ["scripts/record_controls.py", "report"],
     ["results/controls/report.json", "results/controls/report.txt"]),
    ("Universal Verifier table", ["scripts/uv_rescore.py"], []),
    ("success sources", ["scripts/success_sources.py"], ["results/success_sources.json", "results/success_sources.txt"]),
    ("paper number macros", module("verifier.paper_numbers"), []),
]
PART_B = [
    ("graph hashes", module("verifier.graph.check_hashes"), []),
    ("graph v1: replay requests", ["scripts/graph/verify_graph.py", "replay"], []),
    ("graph v1: dev scores", module("verifier", "graph-score", "--split", "dev", "--out", "outputs/graph"), out("scores_dev.json")),
    ("graph v1: test report", module("verifier", "graph-test", "--out", "outputs/graph"), out("test_report_graph.json")),
    ("graph v2: dev scoring", ["scripts/graph/v2_eval.py", "dev"], out("dev_eval_v2.json")),
    ("graph v2: test report", ["scripts/graph/v2_eval.py", "test"], out("test_report_v2.json")),
    ("threshold gap", ["scripts/threshold_gap.py"], ["results/threshold_gap.json", "results/threshold_gap.txt"]),
    ("graph v2 render", graph("render_eval"), out("render_eval_v1.json")),
    ("side effects", graph("side_eval"), out("side_eval_c1.json")),
    ("looping", graph("loop_eval"), out("loop_eval_c1.json")),
    ("checklist", graph("checklist_eval"), out("checklist_eval_v7.json")),
    ("contracts", graph("contract_eval"), out("contract_eval.json")),
    ("free-text answers", graph("free_eval"), out("free_eval.json")),
    ("by domain", graph("domain_eval"), out("domain_eval.json")),
    ("by domain, all methods", graph("domain_all"), out("domain_all.json")),
    ("embeddings", graph("embed_eval"), out("embed_eval.json")),
    ("revisits", graph("revisits_eval"), out("revisits_eval.json")),
    ("false-accept reachability", graph("fasr_eval"), out("fasr_eval.json")),
    ("cost vs F1", graph("pareto"), out("pareto.json")),
]


def run_step(work: Path, env: dict, label: str, command: list[str], outputs: list[str], logs: Path) -> bool:
    for name in outputs:
        if name != "results/calibration.json":
            (work / name).unlink(missing_ok=True)
    print(f"\n===== {label} =====", flush=True)
    start = time.time()
    log = logs / (re.sub(r"\W+", "_", label) + ".log")
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen([sys.executable, *command], cwd=work, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
        code = proc.wait()
    for name in outputs:
        if (ROOT / name).exists():
            shutil.copyfile(ROOT / name, work / name)
    if code:
        print(f"({label} exited with code {code})", flush=True)
    print(f"({time.time() - start:.0f}s)", flush=True)
    return not code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="skip `verifier reproduce` (several minutes)")
    args = parser.parse_args()

    base = ROOT / "outputs" / f"reproduce_all_{time.strftime('%Y%m%d_%H%M%S')}"
    work, logs = base / "work", base / "logs"
    logs.mkdir(parents=True)
    for name in COPY:
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__", "prefix_backup", ".env"))
    secret = ("JEV_API", "OPENAI_API_KEY", "HF_TOKEN")
    env = {k: v for k, v in os.environ.items() if k not in secret} | {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

    print("Part A: from saved model answers (repository only)")
    results = [run_step(work, env, *step, logs) for step in PART_A[1 if args.quick else 0:]]

    print("Part B: graph verifier (needs the rebuilt graphs)")
    graphs = work / "outputs" / "graph"
    have = all((graphs / f"graphs_{s}.jsonl").exists() or (graphs / f"graphs_{s}.jsonl.gz").exists() for s in ("dev", "test"))
    if have:
        subprocess.run([sys.executable, "-m", "verifier.graph.unpack"], cwd=work, env=env, check=True, capture_output=True)
        results += [run_step(work, env, *step, logs) for step in PART_B]
    else:
        print("  SKIPPED: outputs/graph/graphs_dev.jsonl and graphs_test.jsonl are not built (see README)")

    print(f"\n{len(results)} steps run" + ("" if have else "; Part B not run") + f". Logs and rebuilt files: {base}")
    sys.exit(1 if results.count(False) else 0)


if __name__ == "__main__":
    main()
