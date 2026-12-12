from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
import time

from verifier import followup, folds, per_change, released, reproduce
from verifier.data import ROOT, long_path, official
from verifier.graph import stage as graph_stage
from verifier.models import JEV_USD_PER_M, LLM_MODEL, load_env
from verifier.pipeline import collect_stage, devcheck, fit
from verifier.questions import CHANGE_QUESTION
from verifier.records import CHANGE_ARMS, INPUT_ARMS, MAIN_ARMS
from verifier.report import report
from verifier.runner import Runner

STAGES = ["reproduce", "prepare", "devcheck", "jev", "llm", "fit", "report", "followup", "per-change", "folds", "released", "graph-build", "graph-diag", "graph-core", "graph-ask", "graph-score", "graph-fetch-build", "graph-test"]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m verifier", description="Judge recorded web agent runs for success and side effects.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--out", type=Path, help="output folder of the run")
    parser.add_argument("--cleaned", type=Path, help="cleaned AgentRewardBench trajectories (prepare)")
    parser.add_argument("--per-change-out", type=Path, help="folder for the LLM per-change answers")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="published results (reproduce)")
    parser.add_argument("--judge-cache", type=Path, help="folder written by the released stage; adds released-judge comparisons")
    parser.add_argument("--judgments", type=Path, help="released judgment files")
    parser.add_argument("--llm-model", default=LLM_MODEL)
    parser.add_argument("--llm-url", default="http://localhost:8000/v1")
    parser.add_argument("--llm-workers", type=int, default=32)
    parser.add_argument("--jev-budget", type=float, default=2.5, help="stop before Jev spend exceeds this many dollars")
    parser.add_argument("--timing-n", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--refit", action="store_true", help="overwrite config.json (only before the test report is seen)")
    parser.add_argument("--offline", action="store_true", help="never send a request; stop if a saved answer is missing")
    parser.add_argument("--mock", action="store_true", help="fake model answers, for testing the pipeline")
    parser.add_argument("--data", type=Path, default=ROOT / "trajectories", help="reproduce: local AgentRewardBench folder, if you have one")
    parser.add_argument("--stream", action="store_true", help="prepare: fetch runs with no local file from Hugging Face, one at a time")
    parser.add_argument("--saved-llm", action="store_true", help="reproduce without a GPU: reuse our saved Qwen answers")
    parser.add_argument("--graph", action="store_true", help="reproduce: also run the graph verifier (streams the test set, 26.7 GB)")
    parser.add_argument("--graph-budget", type=float, default=6.0, help="reproduce --graph: Jev cap in dollars for the graph questions")
    parser.add_argument("--judges", action="store_true", help="reproduce: compare with the released judges (downloads 3.7 GB)")
    parser.add_argument("--check", action="store_true", help="reproduce --replay: also compare every rebuilt number with ours; exit 1 on a difference")
    parser.add_argument("--replay", action="store_true", help="reproduce: only recompute from our saved answers (no data, key or GPU)")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="graph stages: which split to run on")
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()) / "arb_tmp", help="where each fetched raw file sits briefly")
    parser.add_argument("--chat-model", default="gpt-6-luna", help="OpenAI model for requirement extraction (graph-ask)")
    args = parser.parse_args(argv)
    if args.judgments:
        args.judgments = long_path(args.judgments)
    if args.stage == "reproduce":
        args.out = args.out or ROOT / "outputs" / (f"reproduce_{time.strftime('%Y%m%d_%H%M%S')}" if args.replay else "fresh_run")
    elif args.out is None:
        parser.error("--out is required")
    if args.stage == "per-change" and args.per_change_out is None:
        parser.error("--per-change-out is required")
    if args.stage == "released" and args.judgments is None:
        parser.error("--judgments is required")
    return args


def prepare_stage(runner: Runner) -> None:
    keys = list(official("dev")) + list(official("test"))
    rows = runner.inputs.load(keys)
    print(f"prepared {len(keys)} runs")
    if not all("texts" in rows[k] for k in keys):
        return
    chars = sum(sum(len(rows[k]["texts"][a]) for a in INPUT_ARMS) + sum(len(rows[k]["texts"][a]) for a in MAIN_ARMS)
                + len(CHANGE_QUESTION) * len(rows[k]["changes"]) * len(CHANGE_ARMS) + 4000 for k in keys)
    print(f"jev stage, rough upper estimate: ${chars / 3 * JEV_USD_PER_M / 1e6:.2f}")


def main(argv: list[str] | None = None) -> None:
    load_env()
    args = parse(argv)
    if args.stage == "graph-build":
        graph_stage.build_stage(args)
    elif args.stage == "graph-diag":
        graph_stage.diag_stage(args)
    elif args.stage == "graph-core":
        graph_stage.core_stage(args)
    elif args.stage == "graph-ask":
        graph_stage.ask_stage(args)
    elif args.stage == "graph-score":
        graph_stage.score_stage(args)
    elif args.stage == "graph-fetch-build":
        graph_stage.fetch_build_stage(args)
    elif args.stage == "graph-test":
        graph_stage.test_stage(args)
    elif args.stage == "released":
        released.build(args.judgments, args.out)
    elif args.stage == "reproduce":
        reproduce.run(args)
    elif args.stage == "followup":
        args.offline = True
        followup.run(args)
    elif args.stage == "folds":
        args.offline = True
        folds.run(args)
    elif args.stage == "per-change":
        per_change.run(args)
    else:
        runner = Runner(args)
        if args.stage == "prepare":
            prepare_stage(runner)
        elif args.stage == "devcheck":
            devcheck(runner)
        elif args.stage in ("jev", "llm"):
            collect_stage(runner, args.stage)
        elif args.stage == "fit":
            fit(runner)
        else:
            report(runner)


if __name__ == "__main__":
    main()
